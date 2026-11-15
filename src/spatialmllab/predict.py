# SPDX-License-Identifier: GPL-2.0-or-later
# Copyright (C) 2026 Yusuf Eminoğlu (Geophilo)
"""Prediction on covariate rows and on a covariate grid held in memory.

Regression gives ``mean``, ``lower``, ``upper`` and ``width``; classification ``class`` (-1 =
nodata), ``prob_max`` and ``entropy`` (normalised Shannon entropy -sum p ln p / ln C). With an
AOA model the outputs also hold ``di`` and ``aoa`` (1 inside, 0 outside, 255 nodata), and
:func:`predict_grid` adds the prediction masked to the area of applicability, ``mean_aoa`` or
``class_aoa`` (the map to publish, as recommended by Meyer & Pebesma 2021). A row with NaN in any
covariate is nodata in every output. Rows are predicted independently, so the result does not
depend on the tile size.
"""

from __future__ import annotations

import math

import numpy as np

from .errors import LabError
from .progress import as_step

GWR_CELL_LIMIT = 250_000


def entropy(P: np.ndarray) -> np.ndarray:
    C = P.shape[1]
    with np.errstate(divide="ignore", invalid="ignore"):
        h = -np.nansum(np.where(P > 0, P * np.log(P), 0.0), axis=1)
    return h / math.log(C) if C > 1 else np.zeros(P.shape[0])


class _Identity:
    @staticmethod
    def encode(a):
        return np.asarray(a, dtype=float)


def predict_rows(
    model, table, Xraw, xy=None, interval: float = 0.9, aoa=None, encoded: bool = False
) -> dict:
    """Outputs for covariate rows; returns ``{name: array}``.

    ``Xraw`` holds raw covariate values (categorical covariates as their original numeric levels)
    and is encoded with ``table.encode``; pass ``encoded=True`` for rows that are already model
    columns (codes). ``xy`` (n, 2) is needed by GWR and MGWR.
    """
    X = (_Identity if encoded else table).encode(Xraw)
    ok = np.all(np.isfinite(X), axis=1)
    n = X.shape[0]
    out: dict = {}
    Xo = X[ok]
    xyo = None if xy is None else np.asarray(xy, dtype=float)[ok]
    if model.task == "regression":
        mean = np.full(n, np.nan)
        lo = np.full(n, np.nan)
        hi = np.full(n, np.nan)
        if ok.any():
            mean[ok] = model.predict(Xo, xyo)
            a, b = model.predict_interval(Xo, xyo, interval)
            if a is not None:
                lo[ok], hi[ok] = a, b
        out.update(mean=mean, lower=lo, upper=hi, width=hi - lo)
    else:
        cls = np.full(n, -1, dtype=np.int64)
        pmax = np.full(n, np.nan)
        ent = np.full(n, np.nan)
        if ok.any():
            P = model.predict_proba(Xo, xyo)
            cls[ok] = P.argmax(axis=1)
            pmax[ok] = P.max(axis=1)
            ent[ok] = entropy(P)
        out.update({"class": cls, "prob_max": pmax, "entropy": ent})
    if aoa is not None:
        di = np.full(n, np.nan)
        if ok.any():
            di[ok] = aoa.di(Xo)
        a = np.full(n, 255, dtype=np.uint8)
        a[ok] = (di[ok] <= aoa.threshold).astype(np.uint8)
        out.update(di=di, aoa=a)
    return out


def predict_grid(
    model,
    table,
    stack,
    x_min: float = 0.0,
    y_max: float = 0.0,
    cell: float = 1.0,
    interval: float = 0.9,
    aoa=None,
    tile: int = 512,
    feedback=None,
) -> dict:
    """Predict every cell of a covariate grid; returns ``{name: (rows, cols) array}``.

    ``stack`` is a (rows, cols, p) array with the covariates in ``table.names`` order (NaN =
    nodata). ``x_min``, ``y_max`` and ``cell`` place the grid (north-up, square cells); the
    cell centres are the coordinates passed to GWR / MGWR, which are limited to 250 000 valid
    cells (aggregate the covariates first for larger grids).
    """
    S = np.asarray(stack, dtype=float)
    if S.ndim == 2 and table.p == 1:
        S = S[:, :, None]
    if S.ndim != 3 or S.shape[2] != table.p:
        raise LabError(
            f"The covariate stack must be (rows, cols, {table.p}) in the order {table.names}."
        )
    R, C = S.shape[:2]
    if getattr(model, "is_local", False):
        valid = int(np.all(np.isfinite(S), axis=2).sum())
        if valid > GWR_CELL_LIMIT:
            raise LabError(
                "GWR/MGWR prediction is limited to 250 000 valid cells; aggregate the covariates first."
            )
    step = as_step(feedback)
    reg = model.task == "regression"
    names = ["mean", "lower", "upper", "width"] if reg else ["class", "prob_max", "entropy"]
    if aoa is not None:
        names += ["di", "aoa"]
    dtypes = dict.fromkeys(names, "float64")
    dtypes.update({"class": "int64", "aoa": "uint8"})
    nodata: dict = {n: float("nan") for n in names}
    nodata.update({"class": -1, "aoa": 255})
    bufs = {n: np.full((R, C), nodata[n], dtype=dtypes[n]) for n in names}
    tile = max(16, int(tile))
    tiles = [(r0, c0) for r0 in range(0, R, tile) for c0 in range(0, C, tile)]
    for ti, (r0, c0) in enumerate(tiles):
        step.check()
        nr, nc = min(tile, R - r0), min(tile, C - c0)
        raw = S[r0 : r0 + nr, c0 : c0 + nc].reshape(nr * nc, -1)
        rows_i, cols_i = np.meshgrid(np.arange(r0, r0 + nr), np.arange(c0, c0 + nc), indexing="ij")
        x = x_min + (cols_i.ravel() + 0.5) * cell
        y = y_max - (rows_i.ravel() + 0.5) * cell
        res = predict_rows(model, table, raw, np.column_stack([x, y]), interval, aoa)
        for n in names:
            bufs[n][r0 : r0 + nr, c0 : c0 + nc] = res[n].reshape(nr, nc).astype(dtypes[n])
        step.set(100.0 * (ti + 1) / len(tiles))
    if aoa is not None:
        key = "mean" if reg else "class"
        bufs[f"{key}_aoa"] = np.where(bufs["aoa"] == 1, bufs[key], nodata[key]).astype(dtypes[key])
    for n in ("lower", "upper", "width"):
        if n in bufs and not np.isfinite(bufs[n]).any():
            del bufs[n]
    return bufs


def aoa_share(aoa_grid) -> float | None:
    """Share of the valid cells inside the area of applicability (255 = nodata)."""
    a = np.asarray(aoa_grid)
    valid = a != 255
    return float((a[valid] == 1).mean()) if valid.any() else None
