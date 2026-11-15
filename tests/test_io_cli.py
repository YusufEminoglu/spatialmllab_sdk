import csv
import json

import numpy as np
import pytest
from conftest import read_csv, read_json

import spatialmllab as sm
from spatialmllab.cli import main, table_from_csv


@pytest.fixture(scope="module")
def demo_csv(tmp_path_factory):
    d = tmp_path_factory.mktemp("demo")
    samples, pred = d / "samples.csv", d / "pred.csv"
    assert main(["demo", str(samples), "--pred", str(pred)]) == 0
    return samples, pred


def test_demo_csv_round_trip(demo_csv, table):
    samples, _pred = demo_csv
    t = table_from_csv(
        str(samples), "target", [], categorical=("c4",), task="regression", id_column="fid"
    )
    assert t.names == table.names
    assert np.array_equal(t.X, table.X) and np.array_equal(t.xy, table.xy)
    assert np.array_equal(t.y, table.y) and t.sha256 == table.sha256


def test_cli_folds_match_plugin(demo_csv, tmp_path, capsys):
    samples, pred = demo_csv
    out = tmp_path / "folds.csv"
    assert (
        main(["folds", str(samples), "--scheme", "knndm", "--pred", str(pred), "-o", str(out)]) == 0
    )
    with open(out, encoding="utf-8") as fh:
        rows = list(csv.reader(fh))[1:]
    head, ref = read_csv("folds")
    assert [int(r[1]) for r in rows] == ref[:, head.index("knndm")].astype(int).tolist()
    assert "kNNDM" in capsys.readouterr().err


def test_cli_nnd_and_variogram(demo_csv, capsys):
    samples, pred = demo_csv
    assert (
        main(["nnd", str(samples), "--scheme", "blocks", "--size", "2000", "--pred", str(pred)])
        == 0
    )
    w = json.loads(capsys.readouterr().out)["W"]["blocks"]
    assert abs(w - read_json("metrics")["W"]["blocks_2000"]) < 1e-6
    assert (
        main(
            ["variogram", str(samples), "--target", "target", "--categorical", "c4", "--id", "fid"]
        )
        == 0
    )
    vg = json.loads(capsys.readouterr().out)
    assert vg["model"] == "spherical"


def test_cli_cv_and_study(demo_csv, tmp_path, capsys):
    samples, _pred = demo_csv
    assert (
        main(
            [
                "cv",
                str(samples),
                "--target",
                "target",
                "--categorical",
                "c4",
                "--id",
                "fid",
                "--size",
                "2000",
            ]
        )
        == 0
    )
    score = json.loads(capsys.readouterr().out)["score"]
    assert abs(score["rmse"] - read_json("metrics")["ols_blocks_2000"]["rmse"]) < 1e-9
    out = tmp_path / "study.json"
    args = [
        "study",
        str(samples),
        "--target",
        "target",
        "--categorical",
        "c4",
        "--id",
        "fid",
        "--scheme",
        "cluster",
        "--models",
        "ols",
        "--repeats",
        "2",
        "-o",
        str(out),
    ]
    assert main(args) == 0
    with open(out, encoding="utf-8") as fh:
        res = json.load(fh)
    assert res["best"] == "ols" and "ols" in res["optimism_gap"]


def test_cli_reports_errors(demo_csv, capsys):
    samples, _pred = demo_csv
    assert main(["cv", str(samples), "--target", "missing"]) == 2
    assert "missing" in capsys.readouterr().err


def test_geopandas_adapters(table):
    gpd = pytest.importorskip("geopandas")
    shapely = pytest.importorskip("shapely")
    from spatialmllab import adapters

    pts = [shapely.geometry.Point(x, y) for x, y in table.xy]
    data = {"y": table.y, **{nm: table.X[:, j] for j, nm in enumerate(table.names)}}
    gdf = gpd.GeoDataFrame(data, geometry=pts, crs="EPSG:32635")
    t = adapters.table_from_geodataframe(
        gdf, "y", table.names, categorical=("c4",), task="regression"
    )
    assert np.array_equal(t.X, table.X) and np.array_equal(t.xy, table.xy)
    fs = sm.make_folds(t.xy, "blocks", 5, size=2000.0)
    folds = adapters.folds_to_geodataframe(fs, crs="EPSG:32635")
    assert len(folds) == len(fs.blocks) and folds.geometry.area.round(6).eq(4e6).all()
    hulls = adapters.fold_shapes(sm.make_folds(t.xy, "cluster", 5))
    assert len(hulls) == 5
    pts_gdf = adapters.samples_to_geodataframe(t, {"fold": fs.fold}, crs="EPSG:32635")
    assert list(pts_gdf["fold"]) == fs.fold.tolist()
    with pytest.raises(sm.SpatialMLError):
        adapters.table_from_geodataframe(gdf.to_crs("EPSG:4326"), "y", table.names)
