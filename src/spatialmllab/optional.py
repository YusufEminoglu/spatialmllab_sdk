# SPDX-License-Identifier: GPL-2.0-or-later
# Copyright (C) 2026 Yusuf Eminoğlu (Geophilo)
"""Optional packages and the neighbour search with a numpy fallback.

``has(pkg)`` imports on every call, so a test can mask a package by putting ``None`` into
``sys.modules`` and the core switches to its numpy path at once. ``kdtree(points)`` returns an
object with ``query(x, k)`` that uses ``scipy.spatial.cKDTree`` when importable and an exact
chunked brute-force search otherwise; both return Euclidean distances and indices sorted by
distance (ties broken by the lower index in the numpy path).
"""

from __future__ import annotations

import contextlib
import importlib

import numpy as np

_FORCE_NUMPY = {"value": False}


def force_numpy(flag: bool) -> None:
    """Use the numpy fallbacks even when scipy is importable (tests compare both paths)."""
    _FORCE_NUMPY["value"] = bool(flag)


def has(pkg: str) -> bool:
    if pkg == "scipy" and _FORCE_NUMPY["value"]:
        return False
    with contextlib.suppress(Exception):
        importlib.import_module(pkg)
        return True
    return False


def version(pkg: str) -> str | None:
    if not has(pkg):
        return None
    mod = importlib.import_module(pkg)
    return str(getattr(mod, "__version__", "unknown"))


def status() -> list[tuple[str, str | None]]:
    """(package, version or None) for every optional package the library uses."""
    return [(p, version(p)) for p in ("scipy", "sklearn", "shap", "mgwr")]


class _BruteTree:
    def __init__(self, points):
        self.points = np.ascontiguousarray(points, dtype=float)
        self.sq = np.einsum("ij,ij->i", self.points, self.points)

    def query(self, x, k: int = 1):
        x = np.ascontiguousarray(np.atleast_2d(x), dtype=float)
        n = self.points.shape[0]
        k = int(min(k, n))
        dist = np.empty((x.shape[0], k))
        idx = np.empty((x.shape[0], k), dtype=np.int64)
        chunk = max(1, int(4_000_000 // max(n, 1)))
        for s in range(0, x.shape[0], chunk):
            xs = x[s : s + chunk]
            d2 = np.zeros((xs.shape[0], n))
            for j in range(xs.shape[1]):
                diff = xs[:, j : j + 1] - self.points[None, :, j]
                d2 += diff * diff
            if k < n:
                part = np.argpartition(d2, k - 1, axis=1)[:, :k]
            else:
                part = np.broadcast_to(np.arange(n), d2.shape).copy()
            sub = np.take_along_axis(d2, part, axis=1)
            o1 = np.argsort(part, axis=1, kind="stable")
            part = np.take_along_axis(part, o1, axis=1)
            sub = np.take_along_axis(sub, o1, axis=1)
            o2 = np.argsort(sub, axis=1, kind="stable")
            idx[s : s + chunk] = np.take_along_axis(part, o2, axis=1)
            dist[s : s + chunk] = np.sqrt(np.take_along_axis(sub, o2, axis=1))
        return dist, idx


class _ScipyTree:
    def __init__(self, points):
        from scipy.spatial import cKDTree

        self.points = np.ascontiguousarray(points, dtype=float)
        self.tree = cKDTree(self.points)

    def query(self, x, k: int = 1):
        x = np.atleast_2d(np.asarray(x, dtype=float))
        k = int(min(k, self.points.shape[0]))
        d, i = self.tree.query(x, k=k)
        d = np.asarray(d, dtype=float).reshape(x.shape[0], k)
        i = np.asarray(i, dtype=np.int64).reshape(x.shape[0], k)
        # recompute distances exactly as the numpy path does so both agree to the last bits
        diff = x[:, None, :] - self.points[i]
        return np.sqrt(np.einsum("ijk,ijk->ij", diff, diff)), i


def kdtree(points):
    """A neighbour index over ``points`` (n, d): ``query(x, k) -> (dist, idx)`` of shape (m, k)."""
    return _ScipyTree(points) if has("scipy") else _BruteTree(points)


def nearest_distance(points, queries, chunk_mask=None) -> np.ndarray:
    """Distance from each query to its nearest point (no self-exclusion)."""
    if len(points) == 0:
        return np.full(len(queries), np.nan)
    return kdtree(points).query(queries, 1)[0][:, 0]
