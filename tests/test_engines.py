import runpy
import sys

import numpy as np
import pytest

import spatialmllab as sm
from spatialmllab import models as M
from spatialmllab.progress import Step


@pytest.fixture(scope="module")
def small(table):
    return table.subset(np.arange(0, table.n, 3))


class Feedback:
    def __init__(self, cancel_after=None):
        self.progress = []
        self.messages = []
        self.cancel_after = cancel_after

    def setProgress(self, pct):
        self.progress.append(pct)

    def isCanceled(self):
        return self.cancel_after is not None and len(self.progress) >= self.cancel_after

    def pushInfo(self, message):
        self.messages.append(message)


def test_progress_is_monotonic_and_cancels(small):
    fb = Feedback()
    fs = sm.make_folds(small.xy, "cluster", 4)
    sm.cross_validate("ols", small, fs, feedback=fb)
    assert (
        fb.progress
        and fb.progress == sorted(fb.progress)
        and fb.progress[-1] == pytest.approx(100.0)
    )
    Step(fb).info("hello")
    assert fb.messages == ["hello"]
    with pytest.raises(sm.Cancelled):
        sm.cross_validate("ols", small, fs, feedback=Feedback(cancel_after=1))


def test_model_registry_errors(small):
    with pytest.raises(sm.SpatialMLError):
        sm.make("nope", "regression")
    with pytest.raises(sm.SpatialMLError):
        sm.make("gwr", "classification")
    with pytest.raises(sm.SpatialMLError):
        sm.make("ols", "regression").fit(small.X, small.y[:-1])
    with pytest.raises(sm.SpatialMLError):
        sm.make("gwr", "regression").fit(small.X, small.y)
    m = sm.make("ols", "regression").fit(small.X, small.y, small.xy, small.schema())
    with pytest.raises(sm.SpatialMLError):
        m.predict_proba(small.X)
    assert M.supports("rf", "classification") and not M.supports("ols", "classification")


@pytest.mark.parametrize("key", ["gwr", "mgwr"])
def test_local_models_through_registry(small, key):
    names = small.names
    cols = [names.index("c1"), names.index("c2")]
    sch = {"cat": {}, "names": ["c1", "c2"]}
    m = sm.make(key, "regression").fit(small.X[:, cols], small.y, small.xy, sch)
    pred = m.predict(small.X[:5, cols], small.xy[:5])
    phi, _base = m.linear_shap(small.X[:5, cols], small.xy[:5])
    assert np.isfinite(pred).all() and phi.shape == (5, 2)
    with pytest.raises(sm.SpatialMLError):
        m.predict(small.X[:5, cols])
    m.set_conformal(np.linspace(-1, 1, 50))
    lo, hi = m.predict_interval(small.X[:5, cols], small.xy[:5], 0.9)
    assert np.all(hi - lo > 0)


def test_gwr_bandwidth_search_and_criteria(small):
    names = small.names
    X = small.X[:, [names.index("c1"), names.index("c2")]]
    a = sm.GWR(criterion="AICc").fit(X, small.y, small.xy)
    b = sm.GWR(kernel="gaussian", criterion="CV").fit(X, small.y, small.xy)
    assert a.bw >= 2 and b.bw > 0
    assert a.coefficients_at(small.xy[:3]).shape == (3, 3)


def test_rf_classification_and_oob(small):
    y = (small.y > np.median(small.y)).astype(float)
    m = sm.make("rf", "classification", {"n_trees": 25}, seed=1)
    m.fit(small.X, y, small.xy, dict(small.schema(), n_classes=2))
    P = m.predict_proba(small.X)
    assert np.allclose(P.sum(axis=1), 1.0)
    shap = sm.tree_shap(m, small.X[:10], max_trees=10)
    assert shap.shape == (10, small.p, 2)
    assert m.engine_obj.impurity_importance().shape == (small.p,)


def test_sklearn_engine(small):
    pytest.importorskip("sklearn")
    m = sm.make("rf", "regression", {"n_trees": 20}, engine="sklearn", seed=3)
    m.fit(small.X, small.y, small.xy, small.schema())
    phi = sm.tree_shap(m, small.X[:15])
    assert np.allclose(phi.sum(axis=1) + sm.tree_shap_base(m), m.predict(small.X[:15]), atol=1e-8)


def test_nnd_functions(table, pxy):
    gj = sm.sample_nnd(table.xy)
    gij = sm.prediction_nnd(table.xy, pxy)
    assert gj.shape == (table.n,) and gij.shape == (pxy.shape[0],)
    assert sm.prediction_nnd(table.xy, None).size == 0
    fs = sm.make_folds(table.xy, "bloo", radius=400.0)
    d = sm.cv_nnd(table.xy, fs)
    assert np.nanmin(d) > 400.0
    e = sm.ecdf(gj, [0.0, np.nanmax(gj)])
    assert e[0] == 0.0 and e[-1] == 1.0
    assert np.isnan(sm.ecdf([np.nan], [1.0])).all()
    g = sm.g_functions(table.xy, None, fs)
    assert g["W"]["bloo"] is None and g["W_sample"] is None


def test_aoa_variants(table):
    sub = table.subset(np.arange(0, table.n, 4))
    a = sm.train_di(sub, None)
    b = sm.train_di(sub, dict.fromkeys(sub.names, 1.0), sm.make_folds(sub.xy, "bloo", radius=300.0))
    assert np.isfinite(a.train_di).all() and np.isfinite(b.threshold)
    assert a.to_dict()["names"] == sub.names
    assert np.isnan(a.di(np.full((2, sub.p), np.nan))).all()
    with pytest.raises(sm.SpatialMLError):
        sm.train_di(sub, np.zeros(sub.p))
    with pytest.raises(sm.SpatialMLError):
        sm.train_di(sub, np.ones(2))


def test_optional_numpy_tree_matches_scipy(table):
    pytest.importorskip("scipy")
    q = table.xy[:50] + 13.0
    sm.optional.force_numpy(True)
    d1, i1 = sm.optional.kdtree(table.xy).query(q, 3)
    assert not sm.optional.has("scipy")
    sm.optional.force_numpy(False)
    d2, i2 = sm.optional.kdtree(table.xy).query(q, 3)
    assert np.array_equal(i1, i2) and np.allclose(d1, d2)
    names = [p for p, _v in sm.optional.status()]
    assert names == ["scipy", "sklearn", "shap", "mgwr"]


def test_formulas_and_references():
    assert set(sm.MODELS) == {"ols", "rf", "gbm", "gwr", "mgwr"}
    for _title, tex, refs in sm.formulas.FORMULAS.values():
        assert tex and all(r in sm.formulas.REFERENCES for r in refs)


def test_module_entry_point(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["spatialmllab", "--version"])
    with pytest.raises(SystemExit) as exc:
        runpy.run_module("spatialmllab", run_name="__main__")
    assert exc.value.code == 0
    assert sm.__version__ in capsys.readouterr().out


def test_gwr_flags_locally_singular_dummies(table, pxy):
    fs = sm.make_folds(table.xy, "knndm", 5, pred_xy=pxy, seed=42)
    tr = fs.fold != 4
    with pytest.raises(sm.SpatialMLError, match="singular"):
        sm.GWR(names=table.names).fit(table.X[tr], table.y[tr], table.xy[tr], table.cat_map)
    M = np.array([[[1.0, 1.0], [1.0, 1.0 + 1e-15]], [[2.0, 0.0], [0.0, 1.0]]])
    assert sm.gwr._well_conditioned(M).tolist() == [False, True]


def test_study_skips_a_failing_model(table, pxy):
    res = sm.run_study(
        table,
        cv="knndm",
        pred_xy=pxy,
        models=("ols", "gwr"),
        tune=False,
        compare_random=False,
        explain=False,
        aoa=False,
    )
    assert list(res.models) == ["ols"]
    assert any(line.startswith("GWR skipped") for line in res.log)
