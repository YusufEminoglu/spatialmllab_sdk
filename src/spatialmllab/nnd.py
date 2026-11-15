# SPDX-License-Identifier: GPL-2.0-or-later
# Copyright (C) 2026 Yusuf Eminoğlu (Geophilo)
"""Nearest-neighbour distance diagnostics of a validation design (Milà et al. 2022).

Three empirical distributions of nearest-neighbour distances (metres):

* G_j    - sample to nearest other sample;
* G_ij   - prediction location to nearest sample (the prediction task);
* G*_j   - CV test sample to nearest training sample of its fold (one per design).

A design mimics the prediction task when G*_j is close to G_ij; the distance used is the
Wasserstein-1 distance W = integral |G_ij(d) - G*_j(d)| dd (Linnenbrink et al. 2024), in metres.
"""

from __future__ import annotations

import numpy as np

from . import optional
from .folds import FoldSet, wasserstein


def sample_nnd(xy) -> np.ndarray:
    xy = np.asarray(xy, dtype=float)
    c = xy - xy.min(axis=0)
    if c.shape[0] < 2:
        return np.full(c.shape[0], np.nan)
    d, _ = optional.kdtree(c).query(c, 2)
    return d[:, 1]


def prediction_nnd(sample_xy, pred_xy) -> np.ndarray:
    if pred_xy is None or len(pred_xy) == 0:
        return np.empty(0)
    s = np.asarray(sample_xy, dtype=float)
    origin = s.min(axis=0)
    return optional.nearest_distance(s - origin, np.asarray(pred_xy, dtype=float) - origin)


def cv_nnd(sample_xy, foldset: FoldSet, chunk: int = 512) -> np.ndarray:
    """Distance from every tested sample to the nearest sample in its training set (NaN if untested)."""
    s = np.asarray(sample_xy, dtype=float)
    c = s - s.min(axis=0)
    n = c.shape[0]
    out = np.full(n, np.nan)
    if foldset.scheme == "bloo":
        r = float(foldset.radius or 0.0)
        for a in range(0, n, chunk):
            blk = c[a : a + chunk]
            d = np.sqrt(((blk[:, None, :] - c[None, :, :]) ** 2).sum(axis=2))
            d[d <= r] = np.inf
            m = d.min(axis=1)
            out[a : a + chunk] = np.where(np.isfinite(m), m, np.nan)
        return out
    for f in foldset.test_ids():
        test = foldset.fold == f
        train = foldset.train_mask(f) & ~test
        if train.any():
            out[test] = optional.nearest_distance(c[train], c[test])
    return out


def g_functions(sample_xy, pred_xy, foldset) -> dict:
    """{"sample", "prediction", "cv": {scheme: d}, "W": {scheme: W}, "W_sample": W(G_j, G_ij)}.

    ``foldset`` may be one FoldSet or a dict {scheme: FoldSet}.
    """
    sets = foldset if isinstance(foldset, dict) else {foldset.scheme: foldset}
    gj = sample_nnd(sample_xy)
    gij = prediction_nnd(sample_xy, pred_xy)
    cv, W = {}, {}
    for name, fs in sets.items():
        d = cv_nnd(sample_xy, fs)
        cv[name] = d
        W[name] = wasserstein(d[np.isfinite(d)], gij) if gij.size else None
    return {
        "sample": gj,
        "prediction": gij,
        "cv": cv,
        "W": W,
        "W_sample": wasserstein(gj, gij) if gij.size else None,
    }


def ecdf(values, grid) -> np.ndarray:
    v = np.sort(np.asarray(values, dtype=float)[np.isfinite(values)])
    if v.size == 0:
        return np.full(len(grid), np.nan)
    return np.searchsorted(v, np.asarray(grid, dtype=float), side="right") / v.size
