import math

import numpy as np
import pytest

import spatialmllab as sm
from spatialmllab import explain as E
from spatialmllab import models as M


@pytest.fixture(scope="module")
def small(table):
    return table.subset(np.arange(0, table.n, 2))


# -- folds -------------------------------------------------------------------
@pytest.mark.parametrize("scheme", ["random", "blocks", "hex", "cluster"])
def test_kfold_designs_cover_every_sample_once(table, scheme):
    fs = sm.make_folds(table.xy, scheme, 5, size=2000.0, seed=1)
    assert fs.fold.shape == (table.n,)
    assert set(fs.test_ids()) == set(range(5))
    for f in fs.test_ids():
        assert not fs.train_mask(f)[fs.fold == f].any()


def test_folds_are_translation_invariant(table):
    a = sm.make_folds(table.xy, "blocks", 5, size=1500.0, seed=3)
    b = sm.make_folds(table.xy + [1e5, -2e5], "blocks", 5, size=1500.0, seed=3)
    assert np.array_equal(a.fold, b.fold)


def test_buffered_loo_excludes_the_buffer(table):
    fs = sm.make_folds(table.xy, "bloo", radius=500.0)
    m = fs.train_mask(7)
    d = np.sqrt(((table.xy - table.xy[7]) ** 2).sum(axis=1))
    assert np.array_equal(m, d > 500.0)
    rt = sm.FoldSet.from_dict(fs.to_dict(), table.xy)
    assert np.array_equal(rt.train_mask(7), m)


def test_fold_errors(table):
    with pytest.raises(sm.SpatialMLError):
        sm.make_folds(table.xy, "blocks", 5)
    with pytest.raises(sm.SpatialMLError):
        sm.make_folds(table.xy, "knndm", 5)
    with pytest.raises(sm.SpatialMLError):
        sm.make_folds(table.xy, "nope", 5)
    with pytest.raises(sm.SpatialMLError):
        sm.make_folds(table.xy[:2], "random", 2)


def test_ward_fallback_equals_scipy(table):
    pytest.importorskip("scipy")
    xy = table.xy[:120] - table.xy[:120].min(axis=0)
    a = sm.folds.ward_merges(xy)
    b = sm.folds._ward_nnchain(xy)
    assert np.allclose(a, b, rtol=1e-9, atol=1e-6)


def test_fold_polygons_and_hull(table):
    fs = sm.make_folds(table.xy, "hex", 5, size=2000.0)
    polys = sm.fold_polygons(fs)
    assert polys and all(len(r) == 7 and r[0] == r[-1] for _f, r in polys)
    cl = sm.fold_polygons(sm.make_folds(table.xy, "cluster", 5))
    assert len(cl) == 5
    assert sm.fold_polygons(sm.make_folds(table.xy, "random", 5)) == []
    hull = sm.convex_hull([[0, 0], [1, 0], [1, 1], [0, 1], [0.5, 0.5]])
    assert hull == [(0, 0), (1, 0), (1, 1), (0, 1)]


def test_inner_design(table):
    outer = sm.make_folds(table.xy, "blocks", 5, size=2000.0)
    inner = sm.inner_design(outer, table.xy[:200], k=3)
    assert inner.k == 3


# -- metrics -----------------------------------------------------------------
def test_regression_metrics_by_hand():
    y = np.array([1.0, 2.0, 3.0, 4.0])
    yh = np.array([1.5, 2.0, 2.5, 5.0])
    m = sm.metrics(y, yh, "regression")
    e = yh - y
    assert math.isclose(m["rmse"], math.sqrt((e**2).mean()))
    assert math.isclose(m["mae"], np.abs(e).mean())
    assert math.isclose(m["r2"], 1 - (e**2).sum() / ((y - y.mean()) ** 2).sum())
    assert math.isclose(m["bias"], e.mean())
    sxy = ((yh - yh.mean()) * (y - y.mean())).mean()
    assert math.isclose(m["ccc"], 2 * sxy / (yh.var() + y.var() + (yh.mean() - y.mean()) ** 2))


def test_classification_metrics_by_hand():
    y = np.array([0, 0, 1, 1, 2, 2])
    p = np.array([0, 1, 1, 1, 2, 0])
    m = sm.metrics(y, p, "classification")
    assert math.isclose(m["accuracy"], 4 / 6)
    assert math.isclose(m["balanced_accuracy"], (0.5 + 1 + 0.5) / 3)
    P = np.full((6, 3), 0.1)
    P[np.arange(6), p] = 0.8
    m2 = sm.metrics(y, p, "classification", proba=P)
    assert m2["log_loss"] > 0 and m2["brier"] > 0


def test_conformal_quantile():
    r = np.arange(1, 10, dtype=float)
    assert M.conformal_quantile(r, 0.9) == 9.0
    assert math.isnan(M.conformal_quantile(r[:5], 0.9))
    assert M.conformal_quantile(np.arange(1, 20, dtype=float), 0.9) == 18.0


def test_moran_detects_trend(table):
    i_trend, p_trend = sm.moran_i(table.xy[:, 0], table.xy)
    rng = np.random.default_rng(0)
    i_noise, p_noise = sm.moran_i(rng.normal(size=table.n), table.xy)
    assert i_trend > 0.8 and p_trend <= 0.01
    assert abs(i_noise) < 0.1 and p_noise > 0.01


# -- models and explanations ---------------------------------------------------
def test_ols_interval_and_linear_shap(small):
    m = sm.make("ols", "regression").fit(small.X, small.y, small.xy, small.schema())
    lo, hi = m.predict_interval(small.X, small.xy, 0.9)
    assert np.all(hi > lo)
    phi, base = m.linear_shap(small.X)
    assert np.allclose(phi.sum(axis=1) + base, m.predict(small.X))


@pytest.mark.parametrize("key", ["rf", "gbm"])
def test_tree_shap_local_accuracy(small, key):
    params = {"n_trees": 30} if key == "rf" else {"n_estimators": 40}
    m = sm.make(key, "regression", params, seed=5).fit(small.X, small.y, small.xy, small.schema())
    X = small.X[:40]
    phi = sm.tree_shap(m, X)
    base = sm.tree_shap_base(m)
    assert np.allclose(phi.sum(axis=1) + base, E.truncated_prediction(m, X), atol=1e-8)


def test_rf_quantile_interval(small):
    m = sm.make("rf", "regression", {"n_trees": 40}, seed=2).fit(
        small.X, small.y, small.xy, small.schema()
    )
    lo, hi = m.predict_interval(small.X[:30], None, 0.9)
    assert np.all(lo <= hi)


def test_mgwr_fits(small):
    names = small.names
    X = small.X[:, [names.index("c1"), names.index("c2")]]
    g = sm.MGWR(names=["c1", "c2"]).fit(X, small.y, small.xy)
    assert len(g.bws) == 3
    assert np.isfinite(g.predict(X[:10], small.xy[:10])).all()


def test_cv_tuning_and_importance(small):
    fs = sm.make_folds(small.xy, "blocks", 4, size=1500.0, seed=4)
    res = sm.cross_validate(
        "gbm",
        small,
        fs,
        params={"n_estimators": 40},
        tune_grid=True,
        grid={"max_depth": [2, 3]},
        seed=4,
    )
    assert np.isfinite(res.yhat).all()
    assert res.score.coverage is not None and res.score.params["max_depth"] in (2, 3)
    imp = sm.permutation_importance(res, small, repeats=3, seed=4)
    assert imp.mean.shape == (small.p,)
    assert imp.names[int(np.argmax(imp.mean))] in ("c1", "c2")


def test_bloo_importance_from_cache(table):
    sub = table.subset(np.arange(0, table.n, 8))
    fs = sm.make_folds(sub.xy, "bloo", radius=300.0)
    res = sm.cross_validate("ols", sub, fs, perm_repeats=2, seed=1)
    imp = sm.permutation_importance(res, sub, repeats=2)
    assert imp.mean.shape == (sub.p,)


def test_effect_curves(small):
    m = sm.make("ols", "regression").fit(small.X, small.y, small.xy, small.schema())
    pdp = sm.pdp_ice(m, small.X, "c1", grid=10, ice_rows=20)
    assert pdp.ice.shape[0] == 20
    j = 1 + small.names.index("c1")
    slope = np.polyfit(pdp.grid, pdp.value, 1)[0]
    assert math.isclose(slope, m.engine_obj.beta[j], rel_tol=1e-9)
    a = sm.ale(m, small.X, "c1", bins=10)
    assert np.allclose(np.diff(a.value) / np.diff(a.grid), m.engine_obj.beta[j])


def test_variogram_recovers_structure():
    rng = np.random.default_rng(1)
    xy = rng.uniform(0, 10000, size=(500, 2))
    z = np.sin(xy[:, 0] / 1500.0) + 0.05 * rng.normal(size=500)
    vg = sm.fit_variogram(xy, z)
    assert vg.model in ("spherical", "exponential") and vg.range > 1000
    assert np.all(np.diff(vg.predict([0, 100, 1000, 5000])) >= 0)


# -- AOA and prediction --------------------------------------------------------
def test_aoa_flags_planted_extrapolation(demo, table):
    fs = sm.make_folds(table.xy, "blocks", 5, size=2000.0)
    model = sm.train_di(table, np.ones(table.p), fs)
    stack = demo.stack()
    east = demo.truth.east_col
    inside_w = model.inside(table.encode(stack[:, :east].reshape(-1, 5))).mean()
    inside_e = model.inside(table.encode(stack[:, east:].reshape(-1, 5))).mean()
    assert inside_e == 0.0 and inside_w > 0.5
    assert model.threshold <= np.nanmax(model.train_di)


def test_predict_grid_tiles_do_not_matter(demo, table):
    m = sm.make("ols", "regression").fit(table.X, table.y, table.xy, table.schema())
    stack = demo.stack()[:40, :50].copy()
    stack[0, 0, 2] = np.nan
    a = sm.predict_grid(m, table, stack, demo.x_min, demo.y_max, demo.cell, tile=16)
    b = sm.predict_grid(m, table, stack, demo.x_min, demo.y_max, demo.cell, tile=512)
    assert np.isnan(a["mean"][0, 0])
    assert np.allclose(a["mean"], b["mean"], equal_nan=True)
    with pytest.raises(sm.SpatialMLError):
        sm.predict_grid(m, table, stack[:, :, :3], 0, 0, 1)


def test_unseen_category_is_nodata(table):
    raw = np.array([[1.0, 0.0, 0.0, 9.0, 0.0]])
    assert table.encode(raw)[0, 3] == -1


# -- tables --------------------------------------------------------------------
def test_from_arrays_drops_and_encodes():
    X = {"a": [1.0, 2.0, np.nan, 4.0, 5.0], "land": ["b", "a", "a", "c", "b"]}
    y = [1.0, None, 3.0, 4.0, 5.5]
    xy = np.arange(10, dtype=float).reshape(5, 2)
    t = sm.from_arrays(X, y, xy)
    assert t.n == 3 and t.dropped == {"null target": 1, "null covariate": 1}
    assert t.categorical == ["land"] and t.cat_levels["land"] == ["b", "c"]
    assert t.X[:, 1].tolist() == [0.0, 1.0, 0.0]
    assert t.task == "regression"


def test_from_arrays_classification():
    rng = np.random.default_rng(0)
    y = rng.integers(1, 4, 50)
    t = sm.from_arrays(rng.normal(size=(50, 2)), y, rng.normal(size=(50, 2)))
    assert t.task == "classification" and t.classes == ["1", "2", "3"]
    assert t.decode_classes([0, 2]) == ["1", "3"]
    with pytest.raises(sm.SpatialMLError):
        sm.from_arrays(rng.normal(size=(5, 2)), np.ones(5), rng.normal(size=(4, 2)))


def test_detect_task():
    assert sm.detect_task(["a", "b"]) == "classification"
    assert sm.detect_task([1, 2, 3, 2]) == "classification"
    assert sm.detect_task([0.5, 1.2, 3.3]) == "regression"


# -- studies -------------------------------------------------------------------
def test_classification_study():
    rng = np.random.default_rng(3)
    xy = rng.uniform(0, 5000, size=(160, 2))
    X = np.column_stack([xy[:, 0] / 5000 + 0.1 * rng.normal(size=160), rng.normal(size=160)])
    y = np.where(X[:, 0] > 0.5, "high", "low")
    t = sm.from_arrays(X, y, xy, names=["east", "noise"])
    r = sm.run_study(
        t,
        cv="cluster",
        k=4,
        models=("rf", "gbm", "ols"),
        model_params={"rf": {"n_trees": 40}, "gbm": {"n_estimators": 40}},
        tune=False,
        importance_repeats=2,
        shap_max_rows=40,
        shap_max_trees=10,
    )
    assert any("OLS" in line for line in r.log)
    assert r.best in ("rf", "gbm")
    assert r.leaderboard[0].balanced_accuracy > 0.8
    out = r.predict(X[:5])
    assert set(out) >= {"class", "prob_max", "entropy", "di", "aoa"}
    assert sm.entropy(np.array([[0.5, 0.5]]))[0] == pytest.approx(1.0)


def test_regression_study(demo, table, pxy):
    sub = table.subset(np.arange(0, table.n, 2))
    r = sm.run_study(
        sub,
        cv="knndm",
        pred_xy=pxy[::10],
        models=("ols", "rf"),
        model_params={"rf": {"n_trees": 40}},
        tune=False,
        importance_repeats=2,
        shap_max_rows=50,
        shap_max_trees=10,
        pdp_features=("c1", "c4"),
    )
    assert r.best == "rf"
    assert set(r.optimism_gap()) == {"ols", "rf"}
    assert "pdp:c4" in r.effects and "ale:c4" not in r.effects
    g = r.predict_grid(demo.stack()[:30, :30], demo.x_min, demo.y_max, demo.cell)
    assert g["mean_aoa"].shape == (30, 30)
    assert 0 <= sm.aoa_share(g["aoa"]) <= 1
    assert len(r.leaderboard_rows()) == 4


def test_study_with_variogram_block_size(table):
    sub = table.subset(np.arange(0, table.n, 4))
    r = sm.run_study(
        sub, cv="blocks", models=("ols",), importance_repeats=2, aoa=False, explain=False
    )
    assert r.foldsets["blocks"].size == pytest.approx(r.variogram.range)
    assert r.aoa is None and not r.importance
