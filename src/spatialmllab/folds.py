# SPDX-License-Identifier: GPL-2.0-or-later
# Copyright (C) 2026 Yusuf Eminoğlu (Geophilo)
"""Validation designs for spatial prediction: which samples are held out together.

NumPy only; SciPy is used for the Ward linkage when it is importable (an exact
nearest-neighbour-chain fallback gives the same merges otherwise). Coordinates are metres in a
projected CRS. Every scheme works on coordinates shifted by their minimum, so a translation of the
samples gives the same folds.

Schemes (``make_folds(xy, scheme, ...)``):

* ``random``  - random k-fold: a seeded permutation dealt round-robin into k folds.
* ``blocks``  - square blocks of side ``size`` anchored at the sample extent minimum; blocks are
  shuffled with the seed, sorted by sample count (largest first, stable) and each goes to the fold
  with the fewest samples so far (greedy balance; Roberts et al. 2017; Valavi et al. 2019, blockCV).
* ``hex``     - pointy-top hexagons of the same area as a ``size`` x ``size`` square, same balance.
* ``cluster`` - k-means++ on the coordinates into k clusters, one fold per cluster
  (Brenning 2012, sperrorest).
* ``bloo``    - buffered leave-one-out: sample i is tested alone and every sample within
  ``radius`` of it is removed from its training set (Le Rest et al. 2014; Pohjankukka et al. 2017).
* ``knndm``   - k-fold nearest-neighbour distance matching (Linnenbrink et al. 2024, CAST::knndm):
  Ward clustering of the coordinates is cut at q clusters for q on a 100-point log grid from k to n - 2;
  clusters are ordered along the first principal axis of their centroids, clusters holding at least
  n/k samples get a fold of their own, the rest are dealt round-robin to the remaining folds;
  the cut whose CV nearest-neighbour distance distribution G*_j has the smallest Wasserstein-1
  distance W to the prediction-to-sample distribution G_ij is kept (folds larger than half the
  samples are not allowed). When a one-sided Kolmogorov-Smirnov test does not show that samples are
  closer to each other than prediction locations are to samples (p >= 0.05), the random k-fold is
  returned and the note says so, as CAST does.

Fold ids are 0..k-1 (bLOO: 0..n-1); -1 marks a sample never used for testing (it still trains).
``FoldSet.train_mask(f)`` gives the training rows for test fold f.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from . import optional
from .errors import LabError

SCHEMES = ("random", "blocks", "hex", "cluster", "bloo", "knndm")
LABELS = {
    "random": "Random k-fold",
    "blocks": "Spatial blocks",
    "hex": "Hexagonal blocks",
    "cluster": "Coordinate clusters",
    "bloo": "Buffered leave-one-out",
    "knndm": "kNNDM",
}


class KFoldMask:
    """Training rows of a k-fold design: every row whose fold differs from the test fold."""

    def __init__(self, fold):
        self.fold = np.asarray(fold)

    def __call__(self, f: int) -> np.ndarray:
        return self.fold != f


class BufferMask:
    """Training rows of buffered LOO: rows farther than ``radius`` from test row ``i``."""

    def __init__(self, xy, radius: float):
        self.xy = np.asarray(xy, dtype=float) - np.asarray(xy, dtype=float).min(axis=0)
        self.radius = float(radius)

    def __call__(self, i: int) -> np.ndarray:
        d = np.sqrt(((self.xy - self.xy[i]) ** 2).sum(axis=1))
        return d > self.radius


@dataclass
class FoldSet:
    scheme: str
    k: int
    fold: np.ndarray
    train_mask: Any
    blocks: list | None
    size: float | None
    radius: float | None
    seed: int
    note: str
    W: float | None = None  # kNNDM: Wasserstein distance of the chosen cut
    xy: object = None  # sample coordinates (cluster hulls in fold_polygons)

    def test_ids(self) -> list[int]:
        return [int(f) for f in np.unique(self.fold) if f >= 0]

    def to_dict(self) -> dict:
        return {
            "scheme": self.scheme,
            "k": int(self.k),
            "fold": [int(v) for v in self.fold],
            "blocks": [
                [int(b), [[float(x), float(y)] for x, y in ring]] for b, ring in (self.blocks or [])
            ],
            "size": self.size,
            "radius": self.radius,
            "seed": int(self.seed),
            "note": self.note,
            "W": self.W,
        }

    @classmethod
    def from_dict(cls, d: dict, xy=None) -> "FoldSet":
        fold = np.asarray(d["fold"], dtype=np.int64)
        if d["scheme"] == "bloo":
            if xy is None:
                raise LabError("Buffered LOO folds need the sample coordinates.")
            mask: Any = BufferMask(xy, d["radius"])
        else:
            mask = KFoldMask(fold)
        blocks = [(int(b), [tuple(p) for p in ring]) for b, ring in d.get("blocks") or []] or None
        return cls(
            d["scheme"],
            int(d["k"]),
            fold,
            mask,
            blocks,
            d.get("size"),
            d.get("radius"),
            int(d.get("seed", 42)),
            d.get("note", ""),
            d.get("W"),
            None if xy is None else np.asarray(xy, dtype=float),
        )


# ── helpers ─────────────────────────────────────────────────────────────────
def _balance(block_ids: np.ndarray, k: int, rng) -> np.ndarray:
    """Greedy balance of blocks into k folds: shuffled, largest first, to the emptiest fold."""
    uniq, inv, counts = np.unique(block_ids, return_inverse=True, return_counts=True)
    order = rng.permutation(uniq.size)
    order = order[np.argsort(-counts[order], kind="stable")]
    load = np.zeros(k)
    assign = np.empty(uniq.size, dtype=np.int64)
    for b in order:
        f = int(np.argmin(load))
        assign[b] = f
        load[f] += counts[b]
    return assign[inv]


def _wasserstein(a, b) -> float:
    """W1 = integral |F_a(d) - F_b(d)| dd between two empirical distributions."""
    a = np.sort(np.asarray(a, dtype=float))
    b = np.sort(np.asarray(b, dtype=float))
    if a.size == 0 or b.size == 0:
        return float("nan")
    allv = np.concatenate([a, b])
    allv.sort(kind="stable")
    deltas = np.diff(allv)
    fa = np.searchsorted(a, allv[:-1], side="right") / a.size
    fb = np.searchsorted(b, allv[:-1], side="right") / b.size
    return float(np.sum(np.abs(fa - fb) * deltas))


wasserstein = _wasserstein


def _kmeans(xy: np.ndarray, k: int, rng, max_iter: int = 300) -> np.ndarray:
    """k-means++ seeding (Arthur & Vassilvitskii 2007) then Lloyd iterations."""
    n = xy.shape[0]
    centres = [xy[int(rng.integers(n))]]
    d2 = ((xy - centres[0]) ** 2).sum(axis=1)
    for _ in range(1, k):
        tot = d2.sum()
        i = int(rng.choice(n, p=d2 / tot)) if tot > 0 else int(rng.integers(n))
        centres.append(xy[i])
        d2 = np.minimum(d2, ((xy - xy[i]) ** 2).sum(axis=1))
    c = np.array(centres)
    label = np.full(n, -1)
    for _ in range(max_iter):
        dist = ((xy[:, None, :] - c[None, :, :]) ** 2).sum(axis=2)
        new = np.argmin(dist, axis=1)
        if np.array_equal(new, label):
            break
        label = new
        for j in range(k):
            m = label == j
            if m.any():
                c[j] = xy[m].mean(axis=0)
    # relabel by first appearance so the labels do not depend on the seeding order
    _, first = np.unique(label, return_index=True)
    order = np.argsort(first)
    remap = np.empty(order.size, dtype=np.int64)
    remap[np.unique(label)[order]] = np.arange(order.size)
    return remap[label]


def _hex_ids(c: np.ndarray, size: float):
    s = size / math.sqrt(1.5 * math.sqrt(3.0))  # side of a hexagon with area size^2
    q = (math.sqrt(3.0) / 3.0 * c[:, 0] - c[:, 1] / 3.0) / s
    r = (2.0 / 3.0 * c[:, 1]) / s
    x, z = q, r
    y = -x - z
    rx, ry, rz = np.round(x), np.round(y), np.round(z)
    dx, dy, dz = np.abs(rx - x), np.abs(ry - y), np.abs(rz - z)
    fx = (dx > dy) & (dx > dz)
    fz = ~fx & ~(dy > dz)
    rx = np.where(fx, -ry - rz, rx)
    rz = np.where(fz, -rx - ry, rz)
    return rx.astype(np.int64), rz.astype(np.int64), s


# ── Ward linkage (scipy or an exact nearest-neighbour-chain fallback) ───────
def ward_merges(xy: np.ndarray) -> np.ndarray:
    """(n-1, 3) merges (a, b, height) sorted by height, Ward linkage on Euclidean distances."""
    n = xy.shape[0]
    if n < 2:
        return np.empty((0, 3))
    if optional.has("scipy"):
        from scipy.cluster.hierarchy import linkage

        Z = linkage(xy, method="ward")
        return Z[:, :3]
    return _ward_nnchain(xy)


def _ward_nnchain(xy: np.ndarray) -> np.ndarray:
    n = xy.shape[0]
    D = np.sqrt(((xy[:, None, :] - xy[None, :, :]) ** 2).sum(axis=2))
    np.fill_diagonal(D, np.inf)
    size = np.ones(n)
    active = np.ones(n, dtype=bool)
    label = np.arange(n)  # cluster id (scipy numbering) held at each slot
    merges: list = []
    chain: list[int] = []
    next_id = n
    while len(merges) < n - 1:
        if not chain:
            chain.append(int(np.nonzero(active)[0][0]))
        while True:
            a = chain[-1]
            row = np.where(active, D[a], np.inf)
            row[a] = np.inf
            if len(chain) > 1:
                prev = chain[-2]
                b = int(np.argmin(row))
                if row[prev] <= row[b]:
                    b = prev
            else:
                b = int(np.argmin(row))
            if len(chain) > 1 and b == chain[-2]:
                break
            chain.append(b)
        b = chain.pop()
        a = chain.pop()
        h = D[a, b]
        na, nb = size[a], size[b]
        nk = size
        da, db = D[a], D[b]
        new = np.sqrt(
            np.maximum(((na + nk) * da**2 + (nb + nk) * db**2 - nk * h**2) / (na + nb + nk), 0.0)
        )
        lo, hi = (a, b) if a < b else (b, a)
        merges.append((min(label[a], label[b]), max(label[a], label[b]), h))
        D[lo, :] = new
        D[:, lo] = new
        D[lo, lo] = np.inf
        D[hi, :] = np.inf
        D[:, hi] = np.inf
        active[hi] = False
        size[lo] = na + nb
        label[lo] = next_id
        next_id += 1
    Z = np.array(merges, dtype=float)
    order = np.argsort(Z[:, 2], kind="stable")
    # renumber cluster ids to follow the sorted order (as scipy does)
    old_to_new: dict = {}
    out = np.empty_like(Z)
    for new_pos, i in enumerate(order):
        a, b, h = Z[i]
        a = old_to_new.get(int(a), int(a))
        b = old_to_new.get(int(b), int(b))
        out[new_pos] = (min(a, b), max(a, b), h)
        old_to_new[n + int(i)] = n + new_pos
    return out


def cut_tree(merges: np.ndarray, n: int, q: int) -> np.ndarray:
    """Labels 0..q-1 (numbered by first appearance) after applying the first n - q merges."""
    parent = np.arange(2 * n)

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for t in range(max(0, n - q)):
        a, b = int(merges[t, 0]), int(merges[t, 1])
        ra, rb = find(a), find(b)
        parent[ra] = n + t
        parent[rb] = n + t
    roots = np.array([find(i) for i in range(n)])
    _, first, inv = np.unique(roots, return_index=True, return_inverse=True)
    rank = np.argsort(np.argsort(first))
    return rank[inv]


def _cv_nnd_kfold(c: np.ndarray, fold: np.ndarray) -> np.ndarray:
    out = np.full(c.shape[0], np.nan)
    for f in np.unique(fold):
        if f < 0:
            continue
        test = fold == f
        train = ~test
        if train.any():
            out[test] = optional.nearest_distance(c[train], c[test])
    return out


def _nn_self(c: np.ndarray) -> np.ndarray:
    if c.shape[0] < 2:
        return np.full(c.shape[0], np.nan)
    d, _ = optional.kdtree(c).query(c, 2)
    return d[:, 1]


def _ks_greater_p(x, y) -> float:
    """One-sided two-sample KS test (H1: F_x above F_y), asymptotic p-value."""
    x = np.sort(x)
    y = np.sort(y)
    allv = np.concatenate([x, y])
    fx = np.searchsorted(x, allv, side="right") / x.size
    fy = np.searchsorted(y, allv, side="right") / y.size
    dplus = float(np.max(fx - fy))
    m, n = x.size, y.size
    return float(min(1.0, math.exp(-2.0 * m * n / (m + n) * dplus * dplus)))


def _knndm(c: np.ndarray, pred: np.ndarray, k: int, rng, maxp: float = 0.5):
    n = c.shape[0]
    gj = _nn_self(c)
    gij = optional.nearest_distance(c, pred)
    if _ks_greater_p(gj, gij) >= 0.05:
        fold = np.empty(n, dtype=np.int64)
        fold[rng.permutation(n)] = np.arange(n) % k
        return (
            fold,
            _wasserstein(_cv_nnd_kfold(c, fold), gij),
            "random k-fold returned: G_ij is not larger than G_j",
        )
    merges = ward_merges(c)
    grid = np.unique(
        np.round(np.exp(np.linspace(math.log(k), math.log(max(k, n - 2)), 100))).astype(int)
    )
    centred = c - c.mean(axis=0)
    _, _, vt = np.linalg.svd(centred, full_matrices=False)
    pc = vt[0]
    if pc[np.argmax(np.abs(pc))] < 0:
        pc = -pc
    best: Any = (np.inf, None, None)
    for q in grid:
        lab = cut_tree(merges, n, int(q))
        counts = np.bincount(lab, minlength=int(q))
        cent = np.array([c[lab == j].mean(axis=0) for j in range(int(q))])
        score = (cent - c.mean(axis=0)) @ pc
        order = np.argsort(score, kind="stable")
        clust_k = np.full(int(q), -1, dtype=np.int64)
        nxt = 0
        for j in order:
            if counts[j] >= n / k and nxt < k:
                clust_k[j] = nxt
                nxt += 1
        rest = [f for f in range(k) if f not in set(clust_k[clust_k >= 0].tolist())]
        pos = 0
        for j in order:
            if clust_k[j] < 0:
                clust_k[j] = (
                    rest[pos % len(rest)]
                    if rest
                    else int(np.argmin(np.bincount(clust_k[clust_k >= 0], minlength=k)))
                )
                pos += 1
        fold = clust_k[lab]
        if np.any(np.bincount(fold, minlength=k) / n > maxp):
            continue
        W = _wasserstein(_cv_nnd_kfold(c, fold), gij)
        if W < best[0] - 1e-12:
            best = (W, fold, int(q))
    if best[1] is None:
        raise LabError(
            "kNNDM found no admissible fold assignment (a fold would hold more than half the samples)."
        )
    return (
        best[1],
        best[0],
        f"kNNDM: {best[2]} Ward clusters merged into {k} folds, W = {best[0]:.1f} m",
    )


# ── public ─────────────────────────────────────────────────────────────────
def make_folds(
    xy,
    scheme: str,
    k: int = 5,
    size: float | None = None,
    radius: float | None = None,
    pred_xy=None,
    seed: int = 42,
) -> FoldSet:
    xy = np.asarray(xy, dtype=float)
    n = xy.shape[0]
    if scheme not in SCHEMES:
        raise LabError(f"Unknown validation design '{scheme}'.")
    if n < 3:
        raise LabError("Cross-validation needs at least three samples.")
    k = int(k)
    if scheme != "bloo" and not 2 <= k <= n:
        raise LabError(f"k must be between 2 and the number of samples ({n}).")
    rng = np.random.default_rng(np.random.SeedSequence([int(seed), SCHEMES.index(scheme)]))
    origin = xy.min(axis=0)
    c = xy - origin
    blocks = None
    note = LABELS[scheme]
    W = None
    if scheme == "random":
        fold = np.empty(n, dtype=np.int64)
        fold[rng.permutation(n)] = np.arange(n) % k
    elif scheme in ("blocks", "hex"):
        if not size or size <= 0 or not math.isfinite(size):
            raise LabError("Spatial blocks need a positive block size in metres.")
        if scheme == "blocks":
            col = np.floor(c[:, 0] / size).astype(np.int64)
            row = np.floor(c[:, 1] / size).astype(np.int64)
        else:
            col, row, side = _hex_ids(c, size)
        ids = col * 1_000_003 + row
        uniq, inv = np.unique(ids, return_inverse=True)
        if uniq.size < k:
            raise LabError(
                f"Only {uniq.size} blocks hold samples; use a smaller block size or fewer folds."
            )
        fold = _balance(inv, k, rng)
        blocks = []
        for b, _bid in enumerate(uniq):
            first = int(np.nonzero(inv == b)[0][0])
            cc, rr = int(col[first]), int(row[first])
            if scheme == "blocks":
                x0, y0 = origin[0] + cc * size, origin[1] + rr * size
                ring = [
                    (x0, y0),
                    (x0 + size, y0),
                    (x0 + size, y0 + size),
                    (x0, y0 + size),
                    (x0, y0),
                ]
            else:
                cx = origin[0] + side * math.sqrt(3.0) * (cc + rr / 2.0)
                cy = origin[1] + side * 1.5 * rr
                ring = [
                    (
                        cx + side * math.cos(math.radians(30 + 60 * i)),
                        cy + side * math.sin(math.radians(30 + 60 * i)),
                    )
                    for i in range(6)
                ]
                ring.append(ring[0])
            blocks.append((int(fold[first]), ring))
        note = f"{LABELS[scheme]} of {size:.0f} m, {uniq.size} blocks in {k} folds"
    elif scheme == "cluster":
        fold = _kmeans(c, k, rng)
        note = f"k-means++ clusters of the coordinates, k = {k}"
    elif scheme == "bloo":
        if radius is None or radius < 0 or not math.isfinite(radius):
            raise LabError("Buffered leave-one-out needs a buffer radius in metres.")
        fold = np.arange(n, dtype=np.int64)
        return FoldSet(
            scheme,
            n,
            fold,
            BufferMask(xy, radius),
            None,
            None,
            float(radius),
            int(seed),
            f"Buffered LOO, radius {radius:.0f} m",
            None,
            xy,
        )
    else:  # knndm
        if pred_xy is None or len(pred_xy) == 0:
            raise LabError("kNNDM needs prediction locations (pred_xy).")
        pred = np.asarray(pred_xy, dtype=float) - origin
        fold, W, note = _knndm(c, pred, k, rng)
    return FoldSet(
        scheme,
        k,
        fold.astype(np.int64),
        KFoldMask(fold),
        blocks,
        size,
        radius,
        int(seed),
        note,
        W,
        xy,
    )


def inner_design(outer: FoldSet, xy_train: np.ndarray, k: int = 3, seed: int = 42) -> FoldSet:
    """The design used inside one outer training set for nested tuning.

    Same scheme and block size for random / blocks / hex / cluster; kNNDM and buffered LOO use
    coordinate clusters (kNNDM needs the prediction set, bLOO would need n inner fits per fold).
    Falls back to coordinate clusters when the blocks are too few.
    """
    k = max(2, min(int(k), xy_train.shape[0]))
    scheme = outer.scheme
    if scheme in ("random", "cluster"):
        return make_folds(xy_train, scheme, k=k, seed=seed)
    if scheme in ("blocks", "hex"):
        try:
            return make_folds(xy_train, scheme, k=k, size=outer.size, seed=seed)
        except LabError:
            return make_folds(xy_train, "cluster", k=k, seed=seed)
    return make_folds(xy_train, "cluster", k=k, seed=seed)


def fold_polygons(foldset: FoldSet) -> list:
    """Fold areas as ``[(fold, ring), ...]`` with rings as closed lists of (x, y) tuples.

    Square or hexagonal blocks for ``blocks`` / ``hex``; for ``cluster`` and ``knndm`` the convex
    hull of each fold's samples (computed with the monotone chain algorithm; fewer than three
    distinct points give a degenerate ring). ``random`` and ``bloo`` have no fold areas: ``[]``.
    """
    if foldset is None or foldset.scheme in ("random", "bloo"):
        return []
    if foldset.blocks:
        return [(int(f), [(float(x), float(y)) for x, y in ring]) for f, ring in foldset.blocks]
    xy = getattr(foldset, "xy", None)
    if xy is None:
        return []
    xy = np.asarray(xy, dtype=float)
    out = []
    for f in foldset.test_ids():
        hull = convex_hull(xy[foldset.fold == f])
        if hull:
            out.append((int(f), hull + [hull[0]]))
    return out


def convex_hull(points) -> list:
    """Convex hull (counter-clockwise, not closed) of 2-D points by Andrew's monotone chain."""
    pts = sorted({(float(x), float(y)) for x, y in np.asarray(points, dtype=float)})
    if len(pts) <= 2:
        return pts

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower: list = []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    upper: list = []
    for p in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    return lower[:-1] + upper[:-1]
