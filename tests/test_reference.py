"""Reference values of the QGIS plugin 02SpatialML (tests/fixtures/reference_v1 of the plugin).

The fixtures were written by the plugin's tools/make_reference.py and tools/make_parity.py from its
demo landscape; this package rebuilds the same sample table without QGIS and must reproduce them.
"""

import numpy as np
import pytest
from conftest import close, read_csv, read_json

import spatialmllab as sm

DESIGNS = {
    "random": dict(scheme="random"),
    "blocks_2000": dict(scheme="blocks", size=2000.0),
    "cluster": dict(scheme="cluster"),
    "knndm": dict(scheme="knndm"),
}


def _folds(table, pxy):
    return {
        name: sm.make_folds(table.xy, d["scheme"], 5, size=d.get("size"), pred_xy=pxy, seed=42)
        for name, d in DESIGNS.items()
    }


def test_sample_table_equals_plugin(table):
    head, ref = read_csv("samples")
    assert head == ["fid", "x", "y", "target", *table.names]
    cur = np.column_stack([table.fids, table.xy, table.y, table.X])
    assert cur.shape == ref.shape
    # covariates (float32 rasters), coordinates and ids are bit-identical on every NumPy version;
    # the float64 target can differ in the last bit where the FFT of another NumPy release rounds
    # differently, so it is held to the plugin's own 1e-9 relative tolerance.
    assert np.array_equal(cur[:, [0, 1, 2, 4, 5, 6, 7, 8]], ref[:, [0, 1, 2, 4, 5, 6, 7, 8]])
    assert np.max(np.abs(cur[:, 3] - ref[:, 3]) / np.maximum(1.0, np.abs(ref[:, 3]))) <= 1e-9
    if np.array_equal(cur, ref):
        assert table.sha256 == read_json("metrics")["table_sha256"]


def test_prediction_locations(pxy):
    assert pxy.shape == (read_json("metrics")["n_prediction_points"], 2)


@pytest.mark.parametrize("numpy_only", [False, True])
def test_fold_vectors_equal_plugin(table, pxy, numpy_only):
    sm.optional.force_numpy(numpy_only)
    head, ref = read_csv("folds")
    assert head == ["fid", *DESIGNS]
    assert np.array_equal(ref[:, 0], table.fids)
    sets = _folds(table, pxy)
    for j, name in enumerate(DESIGNS):
        assert np.array_equal(sets[name].fold, ref[:, j + 1].astype(int)), name


def test_gwr_coefficients_and_diagnostics(table):
    _h, ref = read_csv("gwr_coefficients")
    names = table.names
    Xg = table.X[:, [names.index("c1"), names.index("c2")]]
    g = sm.GWR(bandwidth=80).fit(Xg, table.y, table.xy)
    rel = np.abs(g.params - ref[:, 1:]) / np.maximum(1.0, np.abs(ref[:, 1:]))
    assert rel.max() <= 1e-9
    m = read_json("metrics")["gwr"]
    assert close(g.aicc, m["aicc"]) and close(g.tr_S, m["tr_S"]) and close(g.sigma2, m["sigma2"])


def test_ols_spatial_cv_metrics(table):
    fs = sm.make_folds(table.xy, "blocks", 5, size=2000.0, seed=42)
    cv = sm.cross_validate("ols", table, fs, seed=42)
    ref = read_json("metrics")["ols_blocks_2000"]
    for k, v in ref.items():
        assert close(getattr(cv.score, k), v), k


def test_variogram_of_target(table):
    vg = sm.fit_variogram(table.xy, table.y)
    ref = read_json("metrics")["variogram_target"]
    assert vg.model == ref["model"]
    for k in ("nugget", "sill", "range"):
        assert close(getattr(vg, k), ref[k]), k


@pytest.mark.parametrize("numpy_only", [False, True])
def test_wasserstein_per_design(table, pxy, numpy_only):
    sm.optional.force_numpy(numpy_only)
    nd = sm.g_functions(table.xy, pxy, _folds(table, pxy))
    for k, v in read_json("metrics")["W"].items():
        assert close(nd["W"][k], v), k


def test_gwr_gaussian_parity_with_geostats_lab(table):
    names = table.names
    Xg = table.X[:, [names.index("c1"), names.index("c2")]]
    g = sm.GWR(kernel="gaussian", bandwidth=1000.0).fit(Xg, table.y, table.xy)
    _h, ref = read_csv("parity_geostats_gwr_gaussian")
    assert np.array_equal(ref[:, 0], table.fids.astype(float))
    rel = np.abs(g.params - ref[:, 1:]) / np.maximum(1.0, np.abs(ref[:, 1:]))
    assert rel.max() <= 1e-8
    par = read_json("parity")["geostats_gwr_gaussian"]
    assert close(g.aicc, par["aicc"]) and close(g.tr_S, par["tr_S"])


def test_gwr_adaptive_bisquare_near_geostats_lab(table):
    names = table.names
    Xg = table.X[:, [names.index("c1"), names.index("c2")]]
    g = sm.GWR(bandwidth=80).fit(Xg, table.y, table.xy)
    _h, ref = read_csv("parity_geostats_gwr")
    rel = np.abs(g.params - ref[:, 1:]) / np.maximum(1.0, np.abs(ref[:, 1:]))
    assert 0 < rel.max() <= 1e-4


def test_empirical_variogram_parity_with_spatialcv(table):
    sv = read_json("parity")["spatialcv_variogram"]
    lags, gamma, npairs, md = sm.variogram.empirical(table.xy, table.y, n_lags=15)
    assert close(md, sv["max_lag"])
    assert len(lags) == len(sv["lags"])
    assert all(close(a, b) for a, b in zip(lags, sv["lags"]))
    assert all(close(a, b) for a, b in zip(gamma, sv["gamma"]))
    assert [int(v) for v in npairs] == sv["counts"]


def test_cv_distances_parity_with_spatialcv(table, pxy):
    par = read_json("parity")
    fhead, frows = read_csv("folds")
    sets = {
        name: sm.FoldSet(
            name.split("_")[0],
            5,
            frows[:, j + 1].astype(int),
            sm.folds.KFoldMask(frows[:, j + 1].astype(int)),
            None,
            None,
            None,
            42,
            "",
        )
        for j, name in enumerate(fhead[1:])
    }
    nd = sm.g_functions(table.xy, pxy, sets)
    worst = max(
        float(np.max(np.abs(nd["cv"][k] - np.array(v)))) for k, v in par["spatialcv_cv_nnd"].items()
    )
    assert worst <= 1e-9
    for k, v in par["spatialcv_W_sample_vs_cv"].items():
        assert close(sm.wasserstein(nd["sample"], nd["cv"][k]), v), k
    _h, kf = read_csv("parity_geostats_knndm")
    kfold = kf[:, 1].astype(int)
    theirs = sm.FoldSet("knndm", 5, kfold, sm.folds.KFoldMask(kfold), None, None, None, 42, "")
    assert nd["W"]["knndm"] < sm.g_functions(table.xy, pxy, theirs)["W"]["knndm"]
