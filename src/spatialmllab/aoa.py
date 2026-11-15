# SPDX-License-Identifier: GPL-2.0-or-later
# Copyright (C) 2026 Yusuf Eminoğlu (Geophilo)
"""Dissimilarity index and area of applicability (Meyer & Pebesma 2021; CAST::trainDI / aoa).

Covariates are centred and scaled by the training mean and standard deviation (n - 1, as R
``scale``) and multiplied by their weights (permutation importance; negative weights set to 0,
as CAST ``.check_weights``); categorical covariates enter as one dummy column per level carrying
the covariate's weight. With d(.,.) the Euclidean distance in that space:

    d_bar = mean over training rows of the mean distance to every other training row
    DI(x) = min_i d(x, x_i) / d_bar
    training DI_i = min over the rows in i's CV training set (other folds; bLOO: outside the buffer)
    threshold = min(Q3 + 1.5 IQR, max training DI)   (R type-7 quantiles; CAST .di_threshold)
    AOA = DI <= threshold

With more than 4 000 training rows d_bar is estimated on a seeded subsample of 4 000 rows.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import optional
from .errors import LabError


@dataclass
class AOAModel:
    names: list
    mean: np.ndarray
    sd: np.ndarray
    weights: np.ndarray  # per expanded column
    cat: dict  # column -> number of levels
    train: np.ndarray  # scaled, weighted training matrix
    d_bar: float
    train_di: np.ndarray
    threshold: float
    covariate_weights: dict

    def transform(self, X) -> np.ndarray:
        E = expand(np.asarray(X, dtype=float), self.cat)
        return (E - self.mean) / self.sd * self.weights

    def di(self, X, chunk: int = 100_000) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        out = np.full(X.shape[0], np.nan)
        ok = np.all(np.isfinite(X), axis=1)
        if not ok.any():
            return out
        tree = optional.kdtree(self.train)
        idx = np.nonzero(ok)[0]
        for s in range(0, idx.size, chunk):
            sel = idx[s : s + chunk]
            out[sel] = tree.query(self.transform(X[sel]), 1)[0][:, 0] / self.d_bar
        return out

    def inside(self, X) -> np.ndarray:
        d = self.di(X)
        return np.isfinite(d) & (d <= self.threshold)

    def to_dict(self) -> dict:
        return {
            "names": self.names,
            "threshold": self.threshold,
            "d_bar": self.d_bar,
            "weights": self.covariate_weights,
        }


def expand(X: np.ndarray, cat: dict) -> np.ndarray:
    cols = []
    for j in range(X.shape[1]):
        if j in cat:
            for lev in range(int(cat[j])):
                cols.append((X[:, j] == lev).astype(float))
        else:
            cols.append(X[:, j])
    return np.column_stack(cols)


def _expanded_weights(w: np.ndarray, cat: dict) -> np.ndarray:
    out = []
    for j, wj in enumerate(w):
        out.extend([wj] * (int(cat[j]) if j in cat else 1))
    return np.asarray(out, dtype=float)


def threshold(train_di) -> float:
    t = np.asarray(train_di, dtype=float)
    t = t[np.isfinite(t)]
    q1, q3 = np.quantile(t, [0.25, 0.75])
    return float(min(q3 + 1.5 * (q3 - q1), t.max()))


def mean_pairwise(E: np.ndarray, max_rows: int = 4000, seed: int = 0) -> float:
    n = E.shape[0]
    if n > max_rows:
        E = E[np.sort(np.random.default_rng(seed).choice(n, max_rows, replace=False))]
        n = max_rows
    total = 0.0
    for s in range(0, n, 512):
        blk = E[s : s + 512]
        d = np.sqrt(np.maximum(((blk[:, None, :] - E[None, :, :]) ** 2).sum(axis=2), 0.0))
        total += d.sum()
    return total / (n * (n - 1))


def train_di(table, weights, foldset=None) -> AOAModel:
    """AOA model from the sample table, covariate weights ({name: w} or array) and the CV design."""
    names = list(table.names)
    p = len(names)
    if isinstance(weights, dict):
        w = np.array([float(weights.get(nm, 0.0)) for nm in names])
    elif weights is None:
        w = np.ones(p)
    else:
        w = np.asarray(weights, dtype=float).copy()
    if w.size != p:
        raise LabError("The AOA weights do not match the covariates.")
    w[~np.isfinite(w)] = 0.0
    w[w < 0] = 0.0
    if w.sum() == 0:
        raise LabError("All covariate weights are zero; the AOA cannot weight the covariates.")
    cat = table.cat_map
    E = expand(table.X, cat)
    mean = E.mean(axis=0)
    sd = E.std(axis=0, ddof=1)
    we = _expanded_weights(w, cat)
    keep_sd = np.where(sd > 0, sd, 1.0)
    we = np.where(sd > 0, we, 0.0)
    T = (E - mean) / keep_sd * we
    d_bar = mean_pairwise(T)
    if not d_bar > 0:
        raise LabError("All training samples are identical in covariate space.")
    n = table.n
    tdi = np.full(n, np.nan)
    if foldset is None:
        d, _ = optional.kdtree(T).query(T, 2)
        tdi = d[:, 1] / d_bar
    elif foldset.scheme == "bloo":
        for i in range(n):
            m = foldset.train_mask(i)
            m[i] = False
            if m.any():
                tdi[i] = np.sqrt(((T[m] - T[i]) ** 2).sum(axis=1)).min() / d_bar
    else:
        for f in foldset.test_ids():
            test = foldset.fold == f
            train = foldset.train_mask(f) & ~test
            if train.any():
                tdi[test] = optional.nearest_distance(T[train], T[test]) / d_bar
        untested = ~np.isfinite(tdi)
        if untested.any():
            d, _ = optional.kdtree(T).query(T[untested], 2)
            tdi[untested] = d[:, 1] / d_bar
    return AOAModel(
        names,
        mean,
        keep_sd,
        we,
        cat,
        T,
        float(d_bar),
        tdi,
        threshold(tdi),
        {nm: float(v) for nm, v in zip(names, w)},
    )
