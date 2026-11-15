# SPDX-License-Identifier: GPL-2.0-or-later
# Copyright (C) 2026 Yusuf Eminoğlu (Geophilo)
"""Empirical semivariogram and model fit, used to advise the block size and the bLOO radius.

Matheron (1963) estimator gamma(h) = 1 / (2 N(h)) sum_{|s_i - s_j| in bin h} (z_i - z_j)^2 on
``n_lags`` equal-width distance bins up to half the largest pairwise distance (the lag reported
is the mean pair distance in the bin). Spherical and exponential models with nugget are fitted
by the weighted least squares of Cressie (1985), minimising sum_k N_k (gamma_k / gamma(h_k; theta) - 1)^2,
i.e. weights N_k / gamma(h_k; theta)^2 updated from the model: for each trial range the nugget
and partial sill solve a non-negative weighted linear problem (five reweighting passes); the
range is searched on a log grid and refined by golden section. The model with the smaller
weighted residual is kept. The practical range is a (spherical) or 3a (exponential, 95 % of the
sill); it is the default block size and bLOO radius (Roberts et al. 2017; Valavi et al. 2019).
``sill`` is the total sill (nugget + partial sill).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from .errors import LabError


@dataclass
class VariogramFit:
    lags: np.ndarray
    gamma: np.ndarray
    npairs: np.ndarray
    model: str
    nugget: float
    sill: float
    range: float  # practical range (m)
    on: str = "target"
    a: float = float("nan")  # model parameter (range for spherical, scale for exponential)
    wss: float = float("nan")

    def predict(self, h) -> np.ndarray:
        return model_gamma(
            self.model, np.asarray(h, dtype=float), self.nugget, self.sill - self.nugget, self.a
        )

    def to_dict(self) -> dict:
        return {
            "lags": self.lags.tolist(),
            "gamma": self.gamma.tolist(),
            "npairs": self.npairs.tolist(),
            "model": self.model,
            "nugget": self.nugget,
            "sill": self.sill,
            "range": self.range,
            "on": self.on,
            "a": self.a,
        }


def model_gamma(model: str, h, c0: float, c: float, a: float) -> np.ndarray:
    h = np.asarray(h, dtype=float)
    if model == "spherical":
        r = np.minimum(h / a, 1.0)
        return c0 + c * (1.5 * r - 0.5 * r**3)
    if model == "exponential":
        return c0 + c * (1.0 - np.exp(-h / a))
    raise LabError(f"Unknown variogram model '{model}'.")


def empirical(
    xy, z, n_lags: int = 15, max_dist: float | None = None, max_points: int = 3000, seed: int = 0
):
    xy = np.asarray(xy, dtype=float)
    z = np.asarray(z, dtype=float)
    ok = np.isfinite(z)
    xy, z = xy[ok] - xy[ok].min(axis=0), z[ok]
    if z.size > max_points:
        keep = np.sort(np.random.default_rng(seed).choice(z.size, max_points, replace=False))
        xy, z = xy[keep], z[keep]
    n = z.size
    if n < 10:
        raise LabError("The variogram needs at least ten samples.")
    iu = np.triu_indices(n, 1)
    d = np.sqrt(((xy[iu[0]] - xy[iu[1]]) ** 2).sum(axis=1))
    sq = (z[iu[0]] - z[iu[1]]) ** 2
    if max_dist is None:
        max_dist = d.max() / 2.0
    if not max_dist > 0:
        raise LabError("All samples share one location; no variogram can be computed.")
    width = max_dist / n_lags
    b = np.floor(d / width).astype(np.int64)
    keep = b < n_lags
    b, d, sq = b[keep], d[keep], sq[keep]
    npairs = np.bincount(b, minlength=n_lags).astype(float)
    sumd = np.bincount(b, weights=d, minlength=n_lags)
    sums = np.bincount(b, weights=sq, minlength=n_lags)
    m = npairs > 0
    lags = np.where(m, sumd / np.where(m, npairs, 1), np.nan)
    gamma = np.where(m, sums / (2.0 * np.where(m, npairs, 1)), np.nan)
    return lags[m], gamma[m], npairs[m], float(max_dist)


def _fit_given_a(model, h, g, N, a):
    basis = model_gamma(model, h, 0.0, 1.0, a)
    w = N / np.maximum(g, 1e-300) ** 2
    c0 = c = 0.0
    for _ in range(5):
        A = np.column_stack([np.ones_like(h), basis])
        sw = np.sqrt(w)
        sol, *_ = np.linalg.lstsq(A * sw[:, None], g * sw, rcond=None)
        c0, c = float(sol[0]), float(sol[1])
        if c0 < 0:
            c0 = 0.0
            c = float(np.sum(w * basis * g) / max(np.sum(w * basis * basis), 1e-300))
        if c < 0:
            c = 0.0
            c0 = float(np.sum(w * g) / np.sum(w))
        fit = c0 + c * basis
        w = N / np.maximum(fit, 1e-12 * max(g.max(), 1e-300)) ** 2
    fit = c0 + c * basis
    wss = float(np.sum(N * (g / np.maximum(fit, 1e-300) - 1.0) ** 2))
    return wss, c0, c


def _fit_model(model, h, g, N, max_dist):
    lo, hi = max(h.min() * 0.25, max_dist * 1e-3), max_dist * (2.0 if model == "spherical" else 1.5)
    grid = np.exp(np.linspace(math.log(lo), math.log(hi), 60))
    scores = [(_fit_given_a(model, h, g, N, a)[0], a) for a in grid]
    i = int(np.argmin([s for s, _ in scores]))
    a_lo = grid[max(i - 1, 0)]
    a_hi = grid[min(i + 1, grid.size - 1)]
    phi = (math.sqrt(5) - 1) / 2
    x1 = a_hi - phi * (a_hi - a_lo)
    x2 = a_lo + phi * (a_hi - a_lo)
    f1 = _fit_given_a(model, h, g, N, x1)[0]
    f2 = _fit_given_a(model, h, g, N, x2)[0]
    for _ in range(60):
        if f1 <= f2:
            a_hi, x2, f2 = x2, x1, f1
            x1 = a_hi - phi * (a_hi - a_lo)
            f1 = _fit_given_a(model, h, g, N, x1)[0]
        else:
            a_lo, x1, f1 = x1, x2, f2
            x2 = a_lo + phi * (a_hi - a_lo)
            f2 = _fit_given_a(model, h, g, N, x2)[0]
        if a_hi - a_lo < 1e-6 * max(a_hi, 1.0):
            break
    a = (a_lo + a_hi) / 2.0
    cand = [(scores[i][0], grid[i]), (_fit_given_a(model, h, g, N, a)[0], a)]
    wss, a = min(cand)
    _, c0, c = _fit_given_a(model, h, g, N, a)
    return wss, c0, c, a


def fit(
    xy,
    values,
    n_lags: int = 15,
    max_dist: float | None = None,
    models=("spherical", "exponential"),
    on: str = "target",
) -> VariogramFit:
    h, g, N, md = empirical(xy, values, n_lags, max_dist)
    if h.size < 3:
        raise LabError("Too few distance classes hold sample pairs to fit a variogram.")
    best: Any = None
    for model in models:
        wss, c0, c, a = _fit_model(model, h, g, N, md)
        if best is None or wss < best[0]:
            best = (wss, model, c0, c, a)
    wss, model, c0, c, a = best
    practical = a if model == "spherical" else 3.0 * a
    return VariogramFit(
        lags=h,
        gamma=g,
        npairs=N,
        model=model,
        nugget=float(c0),
        sill=float(c0 + c),
        range=float(practical),
        on=on,
        a=float(a),
        wss=float(wss),
    )
