# SPDX-License-Identifier: GPL-2.0-or-later
# Copyright (C) 2026 Yusuf Eminoğlu (Geophilo)
"""Deterministic synthetic landscape with a planted truth (the reference data set of 02SpatialML).

Grid 240 x 240 cells of 50 m (12 km), far from the projection origin. Covariates:

* c1 - smooth west-to-east trend u/L plus a weak north-south bend (so the eastern third holds c1
  values above anything sampled);
* c2, c3 - Gaussian random fields (FFT filtering of white noise with a Gaussian covariance of
  practical range 1.5 km and 4 km), standardised; c3 is shifted by +8 sd in the eastern third, beyond every sampled value
  (planted extrapolation zone);
* c4 - categorical, 4 classes from the quartiles of a 3 km field (codes 1..4);
* c5 - pure white noise.

Truth: y = 2 + 3 sin(pi c2) + beta1(u, v) c1 + 1.5 1[c4 = 2] + eps_s + eps with beta1 = 1 + 2u/L,
eps_s a 3 km random field (sd 0.5) and eps ~ N(0, 0.3^2) at the samples only. Samples: 400 points
in 8 clusters (radius ~0.7 km) whose centres stagger along x across the western two thirds.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class DemoTruth:
    formula: str
    beta1_samples: np.ndarray
    signal_samples: np.ndarray
    names: list
    categorical: list
    east_col: int  # first column of the eastern third


def grf(shape, cell, practical_range, rng):
    """Standardised Gaussian random field (Gaussian covariance, practical range ~ sqrt(3) a)."""
    rows, cols = shape
    pr, pc = rows * 2, cols * 2
    noise = rng.standard_normal((pr, pc))
    a = practical_range / np.sqrt(3.0)
    ky = np.fft.fftfreq(pr, d=cell)
    kx = np.fft.fftfreq(pc, d=cell)
    k2 = ky[:, None] ** 2 + kx[None, :] ** 2
    spec = np.exp(-(np.pi**2) * (a**2) * k2 / 2.0)
    f = np.real(np.fft.ifft2(np.fft.fft2(noise) * spec))[:rows, :cols]
    return (f - f.mean()) / f.std()


def make_arrays(shape=(240, 240), cell=50.0, n_samples=400, seed=7):
    rng = np.random.default_rng(seed)
    rows, cols = shape
    L = cols * cell
    u = (np.arange(cols) + 0.5) * cell
    v = (np.arange(rows) + 0.5) * cell
    U, V = np.meshgrid(u, v)  # V grows southwards (row index)
    c1 = 3.0 * U / L + 0.2 * np.sin(np.pi * V / (rows * cell))
    c2 = grf(shape, cell, 1500.0, rng)
    c3 = grf(shape, cell, 4000.0, rng)
    east = int(cols * 2 / 3)
    c3[:, east:] += 8.0
    f4 = grf(shape, cell, 3000.0, rng)
    q = np.quantile(f4, [0.25, 0.5, 0.75])
    c4 = (1 + np.searchsorted(q, f4.ravel())).reshape(shape).astype(float)
    c5 = rng.standard_normal(shape)
    eps_s = 0.5 * grf(shape, cell, 3000.0, rng)
    beta1 = 1.0 + 2.0 * U / L
    signal = 2.0 + 3.0 * np.sin(np.pi * c2) + beta1 * c1 + 1.5 * (c4 == 2) + eps_s
    # samples: 8 clusters staggered along x in the western two thirds
    centres_x = np.linspace(0.06, 0.55, 8) * L
    centres_y = (0.2 + 0.6 * rng.random(8)) * rows * cell
    per = np.full(8, n_samples // 8)
    per[: n_samples - per.sum()] += 1
    pts = []
    for cx, cy, m in zip(centres_x, centres_y, per):
        r = 700.0 * np.sqrt(rng.random(m))
        t = 2 * np.pi * rng.random(m)
        pts.append(np.column_stack([cx + r * np.cos(t), cy + r * np.sin(t)]))
    pts = np.clip(np.vstack(pts), cell, L - cell)
    col = np.clip((pts[:, 0] / cell).astype(int), 0, cols - 1)
    row = np.clip((pts[:, 1] / cell).astype(int), 0, rows - 1)
    y = signal[row, col] + rng.normal(0.0, 0.3, pts.shape[0])
    return {
        "c1": c1,
        "c2": c2,
        "c3": c3,
        "c4": c4,
        "c5": c5,
        "signal": signal,
        "beta1": beta1,
        "pts": pts,
        "row": row,
        "col": col,
        "y": y,
        "east": east,
    }


ORIGIN = (500000.0, 4250000.0)
CELL = 50.0
SHAPE = (240, 240)
NAMES = ("c1", "c2", "c3", "c4", "c5")


class DemoLandscape:
    """The demo landscape on a georeferenced grid (top-left corner ``x_min``, ``y_max``).

    ``rasters`` holds the five covariates as float32 (rows, cols) arrays, as the plugin writes them to
    GeoTIFF; ``table`` is the sample table the plugin builds from the 400 sample points
    (covariates from the cell holding each point, ``c4`` categorical); ``prediction_xy`` are the
    prediction locations the plugin uses for kNNDM and the distance diagnostics.
    """

    def __init__(self, origin=ORIGIN, cell=CELL, shape=SHAPE, n_samples=400, seed=7):
        a = make_arrays(shape, cell, n_samples, seed)
        rows, cols = shape
        self.arrays = a
        self.cell = float(cell)
        self.shape = (int(rows), int(cols))
        self.x_min = float(origin[0])
        self.y_max = float(origin[1]) + rows * cell
        self.rasters = {nm: np.asarray(a[nm]).astype("float32") for nm in NAMES}
        self.truth_signal = np.asarray(a["signal"]).astype("float32")
        px = self.x_min + a["pts"][:, 0]
        py = self.y_max - a["pts"][:, 1]
        self.sample_xy = np.column_stack([px, py])
        self.sample_y = np.asarray(a["y"], dtype=float)
        self.truth = DemoTruth(
            "y = 2 + 3 sin(pi c2) + (1 + 2u/L) c1 + 1.5 [c4 = 2] + eps_s + eps",
            a["beta1"][a["row"], a["col"]],
            a["signal"][a["row"], a["col"]],
            list(NAMES),
            ["c4"],
            a["east"],
        )

    def cell_of(self, x, y):
        col = np.floor((np.asarray(x, dtype=float) - self.x_min) / self.cell).astype(np.int64)
        row = np.floor((self.y_max - np.asarray(y, dtype=float)) / self.cell).astype(np.int64)
        return row, col

    def cell_centres(self, rows, cols):
        x = self.x_min + (np.asarray(cols) + 0.5) * self.cell
        y = self.y_max - (np.asarray(rows) + 0.5) * self.cell
        return x, y

    def values_at(self, rows, cols) -> np.ndarray:
        """Covariate values (float64 of the float32 rasters) at (row, col) cells."""
        return np.column_stack([self.rasters[nm][rows, cols].astype(float) for nm in NAMES])

    def stack(self) -> np.ndarray:
        """The covariates as one (rows, cols, 5) float64 array."""
        return np.stack([self.rasters[nm].astype(float) for nm in NAMES], axis=-1)

    @property
    def table(self):
        from .table import from_arrays

        r, c = self.cell_of(self.sample_xy[:, 0], self.sample_xy[:, 1])
        X = self.values_at(r, c)
        return from_arrays(
            X,
            self.sample_y,
            self.sample_xy,
            names=list(NAMES),
            categorical=("c4",),
            task="regression",
            fids=np.arange(1, X.shape[0] + 1),
            target="y",
        )

    def valid_cells(self, max_points: int = 20000):
        """(row, col) of a regular subsample of the grid cells (the plugin's prediction locations)."""
        R, C = self.shape
        stride = 1
        while (R // stride) * (C // stride) > max_points * 4:
            stride += 1
        rg, cg = np.meshgrid(
            np.arange(stride // 2, R, stride), np.arange(stride // 2, C, stride), indexing="ij"
        )
        rr, cc = rg.ravel(), cg.ravel()
        if rr.size > max_points:
            pick = np.linspace(0, rr.size - 1, max_points).astype(np.int64)
            rr, cc = rr[pick], cc[pick]
        return rr, cc

    def prediction_xy(self, max_points: int = 20000) -> np.ndarray:
        rr, cc = self.valid_cells(max_points)
        x, y = self.cell_centres(rr, cc)
        return np.column_stack([x, y])


def demo_landscape(seed: int = 7, n_samples: int = 400) -> DemoLandscape:
    """The synthetic landscape used by the plugin's reference tests (seed 7, 400 samples)."""
    return DemoLandscape(n_samples=n_samples, seed=seed)
