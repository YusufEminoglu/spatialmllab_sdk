# SPDX-License-Identifier: GPL-2.0-or-later
# Copyright (C) 2026 Yusuf Eminoğlu (Geophilo)
"""Command line: ``spatialmllab {demo,variogram,folds,nnd,cv,study}`` on CSV sample tables.

The CSV holds one row per sample with coordinate columns (``--x``, ``--y``, projected metres),
a target column and covariate columns. Results are JSON on stdout unless ``-o`` is given.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from typing import Any

import numpy as np

from . import folds as F
from . import nnd as N
from . import validate as V
from . import variogram as VG
from ._version import __version__
from .errors import SpatialMLError
from .table import from_arrays


def _num(v: str):
    try:
        f = float(v)
    except ValueError:
        return v if v != "" else None
    return f if math.isfinite(f) else None


def read_csv(path: str) -> tuple:
    with open(path, encoding="utf-8-sig", newline="") as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        raise SpatialMLError(f"{path} holds no rows.")
    return list(rows[0].keys()), rows


def _xy(rows, xcol, ycol) -> np.ndarray:
    try:
        return np.array([[float(r[xcol]), float(r[ycol])] for r in rows])
    except KeyError as exc:
        raise SpatialMLError(f"Column {exc} not found.") from exc


def table_from_csv(
    path, target, covariates, xcol="x", ycol="y", categorical=(), task="auto", id_column=None
):
    header, rows = read_csv(path)
    if not covariates:
        skip = {target, xcol, ycol, id_column}
        covariates = [c for c in header if c not in skip]
    missing = [c for c in [target, *covariates] if c not in header]
    if missing:
        raise SpatialMLError(f"Column(s) not found: {', '.join(missing)}.")
    X = {c: [_num(r[c]) for r in rows] for c in covariates}
    y = [_num(r[target]) for r in rows]
    fids = [int(float(r[id_column])) for r in rows] if id_column else None
    return from_arrays(
        X, y, _xy(rows, xcol, ycol), categorical=categorical, task=task, fids=fids, target=target
    )


def _split(s):
    return [p.strip() for p in s.split(",") if p.strip()] if s else []


def _clean(v):
    if isinstance(v, dict):
        return {str(k): _clean(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_clean(x) for x in v]
    if isinstance(v, np.ndarray):
        return _clean(v.tolist())
    if isinstance(v, (np.floating, float)):
        return float(v) if math.isfinite(float(v)) else None
    if isinstance(v, np.integer):
        return int(v)
    return v


def _emit(obj, out):
    text = json.dumps(_clean(obj), indent=1)
    if out:
        with open(out, "w", encoding="utf-8") as fh:
            fh.write(text + "\n")
    else:
        print(text)


def _pred_xy(path, xcol, ycol):
    if not path:
        return None
    _h, rows = read_csv(path)
    return _xy(rows, xcol, ycol)


def _add_table_args(p, target=True):
    p.add_argument("csv", help="sample table (CSV)")
    p.add_argument("--x", default="x", help="x column (default x)")
    p.add_argument("--y", default="y", help="y column (default y)")
    if target:
        p.add_argument("--target", required=True, help="target column")
        p.add_argument(
            "--covariates",
            default="",
            help="comma-separated covariates (default: all other columns)",
        )
        p.add_argument("--categorical", default="", help="comma-separated categorical covariates")
        p.add_argument("--task", default="auto", choices=("auto", "regression", "classification"))
        p.add_argument("--id", default=None, help="sample id column")
    p.add_argument("-o", "--output", default=None, help="write JSON here instead of stdout")


def _add_design_args(p):
    p.add_argument("--scheme", default="blocks", choices=F.SCHEMES)
    p.add_argument("-k", type=int, default=5)
    p.add_argument("--size", type=float, default=None, help="block size in metres")
    p.add_argument("--radius", type=float, default=None, help="bLOO buffer radius in metres")
    p.add_argument(
        "--pred", default=None, help="CSV of prediction locations (kNNDM, distance diagnostics)"
    )
    p.add_argument("--seed", type=int, default=42)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="spatialmllab", description=__doc__.splitlines()[0])
    ap.add_argument("--version", action="version", version=f"spatialmllab {__version__}")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("demo", help="write the demo samples (and prediction locations) as CSV")
    p.add_argument("samples", help="output CSV of the 400 samples")
    p.add_argument("--pred", default=None, help="output CSV of the 20 000 prediction locations")

    p = sub.add_parser("variogram", help="empirical variogram and spherical / exponential fit")
    _add_table_args(p)
    p.add_argument("--lags", type=int, default=15)

    p = sub.add_parser("folds", help="fold ids of a validation design (CSV: id,fold)")
    p.add_argument("csv")
    p.add_argument("--x", default="x")
    p.add_argument("--y", default="y")
    p.add_argument("-o", "--output", default=None, help="CSV output (default stdout)")
    _add_design_args(p)

    p = sub.add_parser("nnd", help="nearest-neighbour distance diagnostics and W of a design")
    p.add_argument("csv")
    p.add_argument("--x", default="x")
    p.add_argument("--y", default="y")
    p.add_argument("-o", "--output", default=None)
    _add_design_args(p)

    p = sub.add_parser("cv", help="cross-validated metrics of one model on a design")
    _add_table_args(p)
    _add_design_args(p)
    p.add_argument("--model", default="ols", help="ols, rf, gbm, gwr or mgwr")
    p.add_argument("--tune", action="store_true", help="nested tuning on the model grid")

    p = sub.add_parser("study", help="explore, design, validate, explain and AOA in one run")
    _add_table_args(p)
    _add_design_args(p)
    p.add_argument("--models", default="ols,rf,gbm,gwr")
    p.add_argument("--no-tune", action="store_true")
    p.add_argument("--repeats", type=int, default=10, help="permutation importance repeats")
    return ap


def _table(a):
    return table_from_csv(
        a.csv, a.target, _split(a.covariates), a.x, a.y, _split(a.categorical), a.task, a.id
    )


def main(argv=None) -> int:
    a = build_parser().parse_args(argv)
    try:
        return _run(a)
    except SpatialMLError as exc:
        print(f"spatialmllab: {exc}", file=sys.stderr)
        return 2


def _run(a) -> int:
    if a.cmd == "demo":
        from .demo import demo_landscape

        d = demo_landscape()
        t = d.table
        lv = {nm: t.cat_levels[nm] for nm in t.categorical}
        with open(a.samples, "w", encoding="utf-8", newline="") as out:
            w = csv.writer(out)
            w.writerow(["fid", "x", "y", "target", *t.names])
            for i in range(t.n):
                raw = [lv[nm][int(v)] if nm in lv else v for nm, v in zip(t.names, t.X[i])]
                vals = [t.xy[i, 0], t.xy[i, 1], t.y[i], *raw]
                w.writerow([int(t.fids[i])] + [repr(float(v)) for v in vals])
        if a.pred:
            with open(a.pred, "w", encoding="utf-8", newline="") as out:
                w = csv.writer(out)
                w.writerow(["x", "y"])
                w.writerows([[repr(float(x)), repr(float(y))] for x, y in d.prediction_xy()])
        return 0
    if a.cmd == "variogram":
        t = _table(a)
        _emit(VG.fit(t.xy, t.y.astype(float), n_lags=a.lags).to_dict(), a.output)
        return 0
    if a.cmd in ("folds", "nnd"):
        header, rows = read_csv(a.csv)
        xy = _xy(rows, a.x, a.y)
        pxy = _pred_xy(a.pred, a.x, a.y)
        fs = F.make_folds(xy, a.scheme, a.k, size=a.size, radius=a.radius, pred_xy=pxy, seed=a.seed)
        if a.cmd == "folds":
            fh: Any = open(a.output, "w", encoding="utf-8", newline="") if a.output else sys.stdout
            try:
                w = csv.writer(fh)
                w.writerow(["row", "fold"])
                w.writerows([[i, int(f)] for i, f in enumerate(fs.fold)])
            finally:
                if a.output:
                    fh.close()
            print(fs.note, file=sys.stderr)
            return 0
        g = N.g_functions(xy, pxy, fs)
        _emit(
            {
                "note": fs.note,
                "W": g["W"],
                "W_sample": g["W_sample"],
                "median": {
                    "sample": float(np.nanmedian(g["sample"])),
                    "prediction": float(np.nanmedian(g["prediction"]))
                    if g["prediction"].size
                    else None,
                    "cv": float(np.nanmedian(g["cv"][fs.scheme])),
                },
            },
            a.output,
        )
        return 0
    if a.cmd == "cv":
        t = _table(a)
        fs = F.make_folds(
            t.xy,
            a.scheme,
            a.k,
            size=a.size,
            radius=a.radius,
            pred_xy=_pred_xy(a.pred, a.x, a.y),
            seed=a.seed,
        )
        res = V.cross_validate(a.model, t, fs, seed=a.seed, tune_grid=a.tune)
        _emit({"design": fs.note, "score": res.score.to_dict()}, a.output)
        return 0
    from .study import run_study

    t = _table(a)
    r = run_study(
        t,
        cv=a.scheme,
        k=a.k,
        block_size=a.size,
        buffer_radius=a.radius,
        pred_xy=_pred_xy(a.pred, a.x, a.y),
        models=tuple(_split(a.models)),
        tune=not a.no_tune,
        importance_repeats=a.repeats,
        seed=a.seed,
    )
    _emit(
        {
            "design": r.foldsets[a.scheme].note,
            "variogram": None if r.variogram is None else r.variogram.to_dict(),
            "W": r.nnd["W"] if r.nnd else None,
            "leaderboard": r.leaderboard_rows(),
            "best": r.best,
            "optimism_gap": r.optimism_gap(),
            "importance": {k: dict(zip(v.names, v.mean.tolist())) for k, v in r.importance.items()},
            "aoa": None if r.aoa is None else r.aoa.to_dict(),
            "log": r.log,
        },
        a.output,
    )
    return 0
