# SPDX-License-Identifier: GPL-2.0-or-later
# Copyright (C) 2026 Yusuf Eminoğlu (Geophilo)
"""Histogram decision trees shared by the random forest and gradient boosting.

One builder serves both models. Every covariate is cut into at most ``max_bins`` quantile bins
once per model (Ke et al. 2017, LightGBM); a node is split where the gain

    G_L^2 / (H_L + lam) + G_R^2 / (H_R + lam) - G^2 / (H + lam)

is largest, with G the (weighted) sum of the per-row target vector g and H the sum of the
hessian h. With g = y, h = 1, lam = 0 the gain is the reduction of the squared error (CART
regression, Breiman et al. 1984); with g = one-hot class indicator it is the reduction of the
Gini impurity times the node size; with g = y - p, h = p(1 - p), lam > 0 it is the Newton gain
of gradient boosting (Friedman 2001). Categorical codes are ordered by the node mean of the
first output before the cumulative scan (Fisher 1958; Breiman et al. 1984, sec. 9.4), so the
best "set of categories goes left" split is found in one pass for regression and binary targets.

Trees are grown level by level with one ``np.bincount`` per level for all open nodes, and are
stored as flat arrays (``TreeArrays``) that predict from raw covariate values: numeric splits go
left when ``x <= threshold``; categorical splits go left when the code is in the node's left set
(unseen codes go right; NaN goes right and callers mask NaN rows).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, cast

import numpy as np


# ── binning ─────────────────────────────────────────────────────────────────
class Binner:
    """Quantile cut points per numeric column; categorical columns use their integer codes."""

    def __init__(self, max_bins: int = 64, cat: dict | None = None):
        self.max_bins = int(max_bins)
        self.cat = dict(cat or {})  # column index -> number of levels
        self.cuts: list = []
        self.n_bins: Any = None

    def fit(self, X: np.ndarray) -> "Binner":
        X = np.asarray(X, dtype=float)
        self.cuts = []
        n_bins = []
        for j in range(X.shape[1]):
            if j in self.cat:
                levels = max(int(self.cat[j]), int(np.nanmax(X[:, j])) + 1 if X.shape[0] else 1, 1)
                self.cuts.append(None)
                n_bins.append(levels)
                continue
            col = X[:, j]
            u = np.unique(col[np.isfinite(col)])
            if u.size <= 1:
                cuts = np.empty(0)
            elif u.size <= self.max_bins:
                cuts = (u[:-1] + u[1:]) / 2.0
            else:
                q = np.quantile(col, np.linspace(0.0, 1.0, self.max_bins + 1)[1:-1])
                cuts = np.unique(q)
                cuts = cuts[cuts < u[-1]]
            self.cuts.append(cuts)
            n_bins.append(cuts.size + 1)
        self.n_bins = np.asarray(n_bins, dtype=np.int64)
        return self

    @property
    def width(self) -> int:
        return int(self.n_bins.max()) if self.n_bins is not None and self.n_bins.size else 1

    def transform(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        out = np.zeros(X.shape, dtype=np.int64)
        for j in range(X.shape[1]):
            if self.cuts[j] is None:
                codes = np.where(np.isfinite(X[:, j]), X[:, j], -1).astype(np.int64)
                out[:, j] = np.clip(codes, 0, self.n_bins[j] - 1)
            else:
                out[:, j] = np.searchsorted(self.cuts[j], X[:, j], side="left")
        return out


# ── tree storage ────────────────────────────────────────────────────────────
@dataclass
class TreeArrays:
    """A fitted binary tree as flat arrays (node 0 is the root; leaves have feature -1)."""

    left: np.ndarray  # (m,) int64, -1 at leaves
    right: np.ndarray  # (m,) int64
    feature: np.ndarray  # (m,) int64, -1 at leaves
    threshold: np.ndarray  # (m,) float64 (numeric nodes)
    is_cat: np.ndarray  # (m,) bool, categorical split
    cat_left: np.ndarray  # (m, C) bool, codes that go left at categorical nodes
    value: np.ndarray  # (m, K) float64 node value (leaf output)
    cover: np.ndarray  # (m,) float64 weighted training count reaching the node
    gain: np.ndarray = field(default_factory=lambda: np.empty(0))  # (m,) split gain

    @property
    def n_nodes(self) -> int:
        return int(self.left.size)

    def depth(self) -> int:
        d = np.zeros(self.n_nodes, dtype=np.int64)
        for i in range(self.n_nodes):
            if self.left[i] >= 0:
                d[self.left[i]] = d[i] + 1
                d[self.right[i]] = d[i] + 1
        return int(d.max()) if d.size else 0

    def apply(self, X: np.ndarray) -> np.ndarray:
        return pack([self]).apply(X)[:, 0]

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.value[self.apply(X)]


def build_tree(
    Xb: np.ndarray,
    g: np.ndarray,
    h: np.ndarray,
    w: np.ndarray,
    binner: Binner,
    *,
    max_depth: int | None = None,
    min_leaf: float = 1.0,
    lam: float = 0.0,
    mtry: int | None = None,
    rng: np.random.Generator | None = None,
    min_gain: float = 0.0,
) -> TreeArrays:
    """Grow one tree level by level.

    ``Xb`` (n, p) bin codes from ``binner``; ``g`` (n, K) per-row target vector; ``h`` (n,) hessian;
    ``w`` (n,) row weights (bootstrap counts or subsample indicator; 0 = row not used).
    ``mtry`` covariates are drawn per node without replacement (all when None).
    """
    Xb = np.asarray(Xb, dtype=np.int64)
    g = np.asarray(g, dtype=float)
    if g.ndim == 1:
        g = g[:, None]
    rows = np.nonzero(w > 0)[0]
    Xr = Xb[rows]
    wr = w[rows].astype(float)
    gr = g[rows] * wr[:, None]
    hr = h[rows] * wr
    cr = wr
    n_r, p = Xr.shape
    K = g.shape[1]
    B = max(2, binner.width)
    C = max([int(binner.n_bins[j]) for j in binner.cat] or [1])
    cat_cols = np.zeros(p, dtype=bool)
    for j in binner.cat:
        cat_cols[j] = True
    if mtry is None or mtry >= p:
        mtry = p
    max_depth = 10**9 if max_depth is None else int(max_depth)

    cap = 2 * max(n_r, 1) + 1
    left = np.full(cap, -1, dtype=np.int64)
    right = np.full(cap, -1, dtype=np.int64)
    feat = np.full(cap, -1, dtype=np.int64)
    thr = np.full(cap, np.nan)
    iscat = np.zeros(cap, dtype=bool)
    catl = np.zeros((cap, C), dtype=bool)
    val = np.zeros((cap, K))
    cov = np.zeros(cap)
    gains = np.zeros(cap)
    cut_tab = np.full((p, B), np.nan)
    for j in range(p):
        if binner.cuts[j] is not None and len(binner.cuts[j]):
            cut_tab[j, : len(binner.cuts[j])] = binner.cuts[j]

    def set_nodes(ids, G, H, Cn):
        den = H + lam
        val[ids] = np.where((den > 0)[:, None], G / np.where(den > 0, den, 1.0)[:, None], 0.0)
        cov[ids] = Cn

    set_nodes(
        np.array([0]),
        gr.sum(axis=0)[None, :],
        np.array([float(hr.sum())]),
        np.array([float(cr.sum())]),
    )
    n_nodes = 1
    node_of = np.zeros(n_r, dtype=np.int64)  # local index of the open node, -1 = closed
    open_ids = np.array([0], dtype=np.int64)
    depth = 0
    flat_p = np.arange(p)
    binpos = np.arange(B)
    while open_ids.size and depth < max_depth:
        m = open_ids.size
        sel = np.nonzero(node_of >= 0)[0]
        if sel.size == 0:
            break
        ln = node_of[sel]
        idx = ((ln[:, None] * p + flat_p[None, :]) * B + Xr[sel]).ravel()
        size = m * p * B
        Gh = np.empty((m, p, B, K))
        for k in range(K):
            Gh[..., k] = np.bincount(idx, weights=np.repeat(gr[sel, k], p), minlength=size).reshape(
                m, p, B
            )
        Hh = np.bincount(idx, weights=np.repeat(hr[sel], p), minlength=size).reshape(m, p, B)
        Ch = np.bincount(idx, weights=np.repeat(cr[sel], p), minlength=size).reshape(m, p, B)
        order = None
        if cat_cols.any():
            order = np.broadcast_to(binpos, (m, p, B)).copy()
            with np.errstate(divide="ignore", invalid="ignore"):
                mean = np.where(Ch > 0, Gh[..., 0] / np.where(Hh > 0, Hh, 1.0), np.inf)
            order[:, cat_cols, :] = np.argsort(mean[:, cat_cols, :], axis=2, kind="stable")
            Gh = np.take_along_axis(Gh, order[..., None], axis=2)
            Hh = np.take_along_axis(Hh, order, axis=2)
            Ch = np.take_along_axis(Ch, order, axis=2)
        Gt = Gh.sum(axis=2)
        Ht = Hh.sum(axis=2)
        Ct = Ch.sum(axis=2)
        GL = np.cumsum(Gh, axis=2)[:, :, :-1, :]
        HL = np.cumsum(Hh, axis=2)[:, :, :-1]
        CL = np.cumsum(Ch, axis=2)[:, :, :-1]
        GR = Gt[:, :, None, :] - GL
        HR = Ht[:, :, None] - HL
        CR = Ct[:, :, None] - CL
        with np.errstate(divide="ignore", invalid="ignore"):
            parent = (Gt**2).sum(axis=-1) / (Ht + lam)
            gain = (
                (GL**2).sum(axis=-1) / (HL + lam)
                + (GR**2).sum(axis=-1) / (HR + lam)
                - parent[:, :, None]
            )
        valid = (CL >= min_leaf) & (CR >= min_leaf) & np.isfinite(gain)
        if mtry < p:
            draw = cast(np.random.Generator, rng).random((m, p))
            rank = np.argsort(np.argsort(draw, axis=1, kind="stable"), axis=1, kind="stable")
            valid &= (rank < mtry)[:, :, None]
        gain = np.where(valid, gain, -np.inf)
        flat = gain.reshape(m, -1)
        best = np.argmax(flat, axis=1)
        best_gain = flat[np.arange(m), best]
        bj = best // (B - 1)
        bt = best % (B - 1)
        scale = np.abs(parent[:, 0]) + 1e-300
        split = np.isfinite(best_gain) & (best_gain > np.maximum(min_gain, 1e-12 * scale))
        sa = np.nonzero(split)[0]
        if sa.size == 0:
            break
        j_s, t_s = bj[sa], bt[sa]
        if order is None:
            left_table = binpos[None, :] <= bt[:, None]
        else:
            rank_bins = np.argsort(
                order[np.arange(m), bj], axis=1, kind="stable"
            )  # position of each bin
            left_table = rank_bins <= bt[:, None]
        left_table = left_table & split[:, None]
        parents = open_ids[sa]
        li = n_nodes + 2 * np.arange(sa.size)
        ri = li + 1
        n_nodes += 2 * sa.size
        set_nodes(li, GL[sa, j_s, t_s], HL[sa, j_s, t_s], CL[sa, j_s, t_s])
        set_nodes(ri, GR[sa, j_s, t_s], HR[sa, j_s, t_s], CR[sa, j_s, t_s])
        left[parents], right[parents], feat[parents] = li, ri, j_s
        gains[parents] = best_gain[sa]
        is_c = cat_cols[j_s]
        iscat[parents] = is_c
        thr[parents] = np.where(is_c, np.nan, cut_tab[j_s, t_s])
        if is_c.any():
            catl[parents[is_c]] = left_table[sa[is_c], :C]
        child_local = np.full((m, 2), -1, dtype=np.int64)
        child_local[sa, 0] = 2 * np.arange(sa.size)
        child_local[sa, 1] = 2 * np.arange(sa.size) + 1
        goes_left = left_table[ln, Xr[sel, bj[ln]]]
        new_local = np.where(goes_left, child_local[ln, 0], child_local[ln, 1])
        node_of[sel] = np.where(split[ln], new_local, -1)
        open_ids = np.column_stack([li, ri]).ravel()
        depth += 1

    k = n_nodes
    return TreeArrays(
        left=left[:k].copy(),
        right=right[:k].copy(),
        feature=feat[:k].copy(),
        threshold=thr[:k].copy(),
        is_cat=iscat[:k].copy(),
        cat_left=catl[:k].copy(),
        value=val[:k].copy(),
        cover=cov[:k].copy(),
        gain=gains[:k].copy(),
    )


# ── many trees at once ──────────────────────────────────────────────────────
@dataclass
class PackedTrees:
    """All trees of an ensemble in one set of arrays, for a vectorised traversal."""

    left: np.ndarray
    right: np.ndarray
    feature: np.ndarray
    threshold: np.ndarray
    is_cat: np.ndarray
    cat_left: np.ndarray
    roots: np.ndarray
    offsets: np.ndarray

    def apply(self, X: np.ndarray, max_cells: int = 250_000) -> np.ndarray:
        """Global leaf index (n, T) of every row in every tree."""
        X = np.asarray(X, dtype=float)
        n = X.shape[0]
        T = self.roots.size
        out = np.empty((n, T), dtype=np.int64)
        C = self.cat_left.shape[1]
        step = max(1, max_cells // max(T, 1))
        p = X.shape[1]
        feat = self.feature.astype(np.int32)
        child = np.stack([self.right, self.left]).astype(np.int32)  # child[go, node]
        thr = np.where(np.isfinite(self.threshold), self.threshold, np.inf)
        any_cat = bool(self.is_cat.any())
        for s in range(0, n, step):
            xs = np.ascontiguousarray(X[s : s + step], dtype=float).ravel()
            m = xs.size // p if p else 0
            node = np.tile(self.roots.astype(np.int32), m)  # flat (m * T,)
            base = np.repeat(np.arange(m, dtype=np.int64) * p, T)
            act = np.arange(node.size)
            it = 0
            while act.size:
                nd = node[act]
                f = feat[nd]
                if it % 3 == 0:
                    keep = f >= 0
                    if not keep.all():
                        act, nd, f = act[keep], nd[keep], f[keep]
                        if not act.size:
                            break
                elif not (f >= 0).any():
                    break
                inner = f >= 0
                fi = np.where(inner, f, 0)
                x = xs[base[act] + fi]
                go = x <= thr[nd]
                if any_cat:
                    catn = self.is_cat[nd] & inner
                    if catn.any():
                        ci = np.nonzero(catn)[0]
                        xc = x[ci]
                        code = np.where(np.isfinite(xc), xc, -1).astype(np.int64)
                        okc = (code >= 0) & (code < C)
                        cg = np.zeros(ci.size, dtype=bool)
                        cg[okc] = self.cat_left[nd[ci][okc], code[okc]]
                        go[ci] = cg
                node[act] = np.where(inner, child[go.view(np.int8), nd], nd)
                it += 1
            out[s : s + step] = node.reshape(m, T)
        return out


def pack(trees: list[TreeArrays]) -> PackedTrees:
    sizes = np.array([t.n_nodes for t in trees], dtype=np.int64)
    offsets = np.concatenate([[0], np.cumsum(sizes)[:-1]]).astype(np.int64)
    C = max(t.cat_left.shape[1] for t in trees)

    def shift(a, off):
        return np.where(a >= 0, a + off, -1)

    cat = np.zeros((int(sizes.sum()), C), dtype=bool)
    for t, off in zip(trees, offsets):
        cat[off : off + t.n_nodes, : t.cat_left.shape[1]] = t.cat_left
    return PackedTrees(
        left=np.concatenate([shift(t.left, o) for t, o in zip(trees, offsets)]),
        right=np.concatenate([shift(t.right, o) for t, o in zip(trees, offsets)]),
        feature=np.concatenate([t.feature for t in trees]),
        threshold=np.concatenate([t.threshold for t in trees]),
        is_cat=np.concatenate([t.is_cat for t in trees]),
        cat_left=cat,
        roots=offsets.copy(),
        offsets=offsets,
    )


def stacked_values(trees: list[TreeArrays]) -> np.ndarray:
    return np.vstack([t.value for t in trees])


def impurity_importance(trees: list[TreeArrays], p: int) -> np.ndarray:
    imp = np.zeros(p)
    for t in trees:
        m = t.feature >= 0
        np.add.at(imp, t.feature[m], t.gain[m])
    total = imp.sum()
    return imp / total if total > 0 else imp


def from_sklearn(est, n_outputs: int = 1, classes: int | None = None) -> TreeArrays:
    """Convert a fitted scikit-learn decision tree into TreeArrays (same ``x <= threshold`` rule)."""
    t = est.tree_
    left = t.children_left.astype(np.int64)
    right = t.children_right.astype(np.int64)
    feature = np.where(left >= 0, t.feature, -1).astype(np.int64)
    value = np.asarray(t.value, dtype=float)
    if classes:
        value = value[:, 0, :]
        s = value.sum(axis=1, keepdims=True)
        value = np.divide(value, s, out=np.zeros_like(value), where=s > 0)
    else:
        value = value.reshape(value.shape[0], -1)[:, :n_outputs]
    m = left.size
    return TreeArrays(
        left=np.where(left >= 0, left, -1),
        right=np.where(right >= 0, right, -1),
        feature=feature,
        threshold=np.where(left >= 0, t.threshold, np.nan).astype(float),
        is_cat=np.zeros(m, dtype=bool),
        cat_left=np.zeros((m, 1), dtype=bool),
        value=value,
        cover=np.asarray(t.weighted_n_node_samples, dtype=float),
        gain=np.zeros(m),
    )
