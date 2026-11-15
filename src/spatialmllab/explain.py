# SPDX-License-Identifier: GPL-2.0-or-later
# Copyright (C) 2026 Yusuf Eminoğlu (Geophilo)
"""Model explanations computed on held-out data or on the fitted model.

* Permutation importance (Breiman 2001; Fisher, Rudin & Dominici 2019): for each CV fold the fold
  model's loss on its test rows is recomputed after permuting covariate j within those rows,
  repeated R times; importance = mean increase (RMSE for regression, log loss for classification).
  With buffered LOO (one row per fold) covariate j is permuted across all held-out rows and each
  row is predicted by its own fold model (computed inline during CV).
* Exact path-dependent TreeSHAP (Lundberg et al. 2020, Algorithm 2; the EXTEND / UNWIND recursion of
  the reference implementation), vectorised over rows: the path's one-fractions and permutation
  weights are row vectors, so every row is explained in one pass per tree. Local accuracy
  sum_j phi_j + phi_0 = f(x) holds exactly, phi_0 being the cover-weighted mean leaf value.
* Linear SHAP for OLS / GWR / MGWR: phi_j(x) = beta_j(u)(x_j - mean_j) (Lundberg & Lee 2017).
* Partial dependence f_j(z) = (1/n) sum_i f(z, x_i,-j) (Friedman 2001) with ICE curves on a row
  subsample (Goldstein et al. 2015).
* Accumulated local effects (Apley & Zhu 2020): quantile bins z_0 < ... < z_K of x_j; for the rows in
  bin k the mean of f(z_k, x_-j) - f(z_{k-1}, x_-j); accumulated and centred so the sample mean
  effect is zero (bin-count weighted mean of the bin-mid values).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from .errors import LabError
from .progress import as_step


@dataclass
class ImportanceResult:
    names: list
    mean: np.ndarray
    std: np.ndarray
    per_fold: np.ndarray
    loss: str = "rmse"


@dataclass
class ShapResult:
    values: np.ndarray
    base: float | np.ndarray
    rows: np.ndarray
    names: list
    trees_used: int = 0
    trees_total: int = 0


@dataclass
class EffectCurve:
    kind: str
    feature: str
    grid: np.ndarray
    value: np.ndarray
    ice: np.ndarray | None
    rug: np.ndarray


def _loss(task, y, pred, proba=None):
    if task == "regression":
        return float(np.sqrt(np.mean((y - pred) ** 2)))
    if proba is not None:
        P = np.clip(proba, 1e-15, 1 - 1e-15)
        return float(-np.mean(np.log(P[np.arange(y.size), y.astype(np.int64)])))
    return float(np.mean(y != pred))


# ── permutation importance ─────────────────────────────────────────────────
def permutation_importance(
    cvres, table, repeats: int = 10, seed: int = 42, feedback=None
) -> ImportanceResult:
    step = as_step(feedback)
    task = table.task
    p = table.p
    lname = "rmse" if task == "regression" else "log loss"
    if not cvres.fold_models:
        cache = cvres.perm_cache
        if cache is None:
            raise LabError(
                "No fold models were kept; run the validation again with importance enabled."
            )
        R = cache["pred"].shape[0]
        ok = np.isfinite(cvres.yhat)
        base = _loss(
            task, cvres.y[ok], cvres.yhat[ok], None if cvres.proba is None else cvres.proba[ok]
        )
        inc = np.empty((R, p))
        for r in range(R):
            for j in range(p):
                pr = None if cache["proba"] is None else cache["proba"][r, j][ok]
                inc[r, j] = _loss(task, cvres.y[ok], cache["pred"][r, j][ok], pr) - base
        return ImportanceResult(
            list(table.names), inc.mean(axis=0), inc.std(axis=0), inc.mean(axis=0)[None, :], lname
        )
    rng = np.random.default_rng(np.random.SeedSequence([int(seed), 11]))
    per_fold = np.zeros((len(cvres.fold_models), p))
    allinc = []
    for fi, (f, model) in enumerate(cvres.fold_models):
        step.check()
        te = np.nonzero(cvres.fold == f)[0]
        X, y, xy = table.X[te], table.y[te], table.xy[te]
        if task == "classification":
            pb = model.predict_proba(X, xy)
            base = _loss(task, y, pb.argmax(axis=1), pb)
        else:
            base = _loss(task, y, model.predict(X, xy))
        incs = np.empty((repeats, p))
        for j in range(p):
            Xs = np.repeat(X[None, :, :], repeats, axis=0)
            for r in range(repeats):
                Xs[r, :, j] = X[rng.permutation(te.size), j]
            flat = Xs.reshape(-1, p)
            xyr = np.tile(xy, (repeats, 1))
            if task == "classification":
                pb = model.predict_proba(flat, xyr).reshape(repeats, te.size, -1)
                incs[:, j] = [
                    _loss(task, y, pb[r].argmax(axis=1), pb[r]) - base for r in range(repeats)
                ]
            else:
                pr = model.predict(flat, xyr).reshape(repeats, te.size)
                incs[:, j] = [_loss(task, y, pr[r]) - base for r in range(repeats)]
        per_fold[fi] = incs.mean(axis=0)
        allinc.append(incs)
        step.set(100.0 * (fi + 1) / len(cvres.fold_models))
    stacked = np.vstack(allinc)
    return ImportanceResult(
        list(table.names), per_fold.mean(axis=0), stacked.std(axis=0), per_fold, lname
    )


# ── TreeSHAP ────────────────────────────────────────────────────────────────
def _extend(feat, zero, one, pw, pz, po, pi):
    d = len(feat)
    feat = feat + [pi]
    zero = zero + [pz]
    one = one + [po]
    pw = [w.copy() for w in pw] + [np.ones_like(po) if d == 0 else np.zeros_like(po)]
    for i in range(d - 1, -1, -1):
        pw[i + 1] = pw[i + 1] + po * pw[i] * ((i + 1) / (d + 1))
        pw[i] = pz * pw[i] * ((d - i) / (d + 1))
    return feat, zero, one, pw


def _unwind(feat, zero, one, pw, k):
    d = len(feat) - 1
    of, zf = one[k], zero[k]
    nz = of != 0
    of_safe = np.where(nz, of, 1.0)
    nxt = pw[d].copy()
    new = [w.copy() for w in pw[:d]]
    for i in range(d - 1, -1, -1):
        tmp = pw[i]
        a = nxt * (d + 1) / ((i + 1) * of_safe)
        b = tmp * (d + 1) / (zf * (d - i)) if zf != 0 else np.zeros_like(tmp)
        new_i = np.where(nz, a, b)
        nxt = np.where(nz, tmp - new_i * zf * (d - i) / (d + 1), nxt)
        new[i] = new_i
    feat = feat[:k] + feat[k + 1 :]
    zero = zero[:k] + zero[k + 1 :]
    one = one[:k] + one[k + 1 :]
    return feat, zero, one, new


def _unwound_sum(zero, one, pw, k):
    d = len(pw) - 1
    of, zf = one[k], zero[k]
    nz = of != 0
    of_safe = np.where(nz, of, 1.0)
    nxt = pw[d]
    tot_a = np.zeros_like(nxt)
    tot_b = np.zeros_like(nxt)
    for i in range(d - 1, -1, -1):
        tmp = nxt * (d + 1) / ((i + 1) * of_safe)
        tot_a = tot_a + tmp
        nxt = pw[i] - tmp * zf * ((d - i) / (d + 1))
        if zf != 0:
            tot_b = tot_b + pw[i] / (zf * ((d - i) / (d + 1)))
    return np.where(nz, tot_a, tot_b)


def _go_left(tree, node, X):
    f = tree.feature[node]
    x = X[:, f]
    if tree.is_cat[node]:
        code = np.where(np.isfinite(x), x, -1).astype(np.int64)
        C = tree.cat_left.shape[1]
        out = np.zeros(x.size, dtype=bool)
        okc = (code >= 0) & (code < C)
        out[okc] = tree.cat_left[node, code[okc]]
        return out
    return x <= tree.threshold[node]


def tree_shap_one(tree, X: np.ndarray, p: int) -> np.ndarray:
    """(n, p, K) path-dependent SHAP values of one tree."""
    n = X.shape[0]
    K = tree.value.shape[1]
    phi = np.zeros((n, p, K))
    ones = np.ones(n)

    def recurse(node, feat, zero, one, pw, pz, po, pi):
        feat, zero, one, pw = _extend(feat, zero, one, pw, pz, po, pi)
        if tree.left[node] < 0:
            v = tree.value[node]
            for i in range(1, len(feat)):
                w = _unwound_sum(zero, one, pw, i)
                phi[:, feat[i], :] += ((w * (one[i] - zero[i]))[:, None]) * v[None, :]
            return
        split = int(tree.feature[node])
        left, right = int(tree.left[node]), int(tree.right[node])
        cover = tree.cover[node]
        iz, io = 1.0, ones
        if split in feat[1:]:
            k = feat.index(split, 1)
            iz, io = zero[k], one[k]
            feat, zero, one, pw = _unwind(feat, zero, one, pw, k)
        gl = _go_left(tree, node, X).astype(float)
        recurse(left, feat, zero, one, pw, iz * tree.cover[left] / cover, io * gl, split)
        recurse(right, feat, zero, one, pw, iz * tree.cover[right] / cover, io * (1.0 - gl), split)

    recurse(0, [], [], [], [], 1.0, ones, -1)
    return phi


def expected_value(tree) -> np.ndarray:
    leaves = tree.left < 0
    return (tree.cover[leaves][:, None] * tree.value[leaves]).sum(axis=0) / tree.cover[0]


def tree_shap(model, X, background_cover: bool = True, max_trees: int | None = None, feedback=None):
    """SHAP values of a tree model: (n, p) for regression / binary boosting, (n, p, C) for RF classification.

    Returns the array; the base value is available as ``tree_shap_base(model, max_trees)``.
    ``max_trees`` limits the ensemble to its first trees (the card states it).
    """
    if not getattr(model, "is_tree", False):
        raise LabError("TreeSHAP needs a random forest or gradient boosting model.")
    step = as_step(feedback)
    trees, weight, _offset = model.tree_ensemble()
    if max_trees:
        trees = trees[: int(max_trees)]
        if model.key == "rf":
            weight = 1.0 / len(trees)
    X = np.asarray(X, dtype=float)
    p = X.shape[1]
    total: Any = None
    for t, tree in enumerate(trees):
        step.check()
        phi = tree_shap_one(tree, X, p) * weight
        total = phi if total is None else total + phi
        step.tick(t, len(trees), every=5)
    if total.shape[2] == 1:
        return total[:, :, 0]
    return total


def tree_shap_base(model, max_trees: int | None = None):
    trees, weight, offset = model.tree_ensemble()
    if max_trees:
        trees = trees[: int(max_trees)]
        if model.key == "rf":
            weight = 1.0 / len(trees)
    ev = sum(expected_value(t) for t in trees) * weight + offset
    return float(ev[0]) if ev.size == 1 else ev


def truncated_prediction(model, X, max_trees: int | None = None) -> np.ndarray:
    """The model output (regression value, boosting log-odds, RF class shares) of the first trees."""
    trees, weight, offset = model.tree_ensemble()
    if max_trees:
        trees = trees[: int(max_trees)]
        if model.key == "rf":
            weight = 1.0 / len(trees)
    out = sum(t.predict(np.asarray(X, dtype=float)) for t in trees) * weight + offset
    return out[:, 0] if out.shape[1] == 1 else out


# ── effects ─────────────────────────────────────────────────────────────────
def _feature_index(model, feature, X):
    if isinstance(feature, (int, np.integer)):
        return int(feature), str(feature)
    names = model.schema.get("names") if hasattr(model, "schema") else None
    if not names or feature not in names:
        raise LabError(f"Unknown covariate '{feature}'.")
    return names.index(feature), str(feature)


def _output(model, X, xy):
    if model.task == "classification":
        return model.predict_proba(X, xy)
    return model.predict(X, xy)


def pdp_ice(
    model, X, feature, grid: int = 25, ice_rows: int = 100, seed: int = 42, xy=None
) -> EffectCurve:
    X = np.asarray(X, dtype=float)
    j, name = _feature_index(model, feature, X)
    col = X[:, j]
    cat = j in (model.schema.get("cat") or {})
    if cat:
        z = np.unique(col[np.isfinite(col) & (col >= 0)])
    else:
        z = np.unique(np.quantile(col, np.linspace(0, 1, int(grid))))
    rng = np.random.default_rng(seed)
    ice_idx = np.sort(rng.choice(X.shape[0], min(ice_rows, X.shape[0]), replace=False))
    n = X.shape[0]
    Xg = np.repeat(X[None], z.size, axis=0)
    Xg[:, :, j] = z[:, None]
    xyg = None if xy is None else np.tile(np.asarray(xy, dtype=float), (z.size, 1))
    out = _output(model, Xg.reshape(-1, X.shape[1]), xyg)
    out = out.reshape((z.size, n) + out.shape[1:])
    value = out.mean(axis=1)
    ice = np.moveaxis(out[:, ice_idx], 0, 1)
    rug = np.quantile(col, np.linspace(0.05, 0.95, 10))
    return EffectCurve("pdp", name, z, value, ice, rug)


def ale(model, X, feature, bins: int = 20, xy=None) -> EffectCurve:
    X = np.asarray(X, dtype=float)
    j, name = _feature_index(model, feature, X)
    col = X[:, j]
    edges = np.unique(np.quantile(col, np.linspace(0, 1, int(bins) + 1)))
    if edges.size < 2:
        raise LabError(f"Covariate '{name}' is constant; no ALE can be computed.")
    K = edges.size - 1
    k = np.clip(np.searchsorted(edges, col, side="left"), 1, K)
    lo = X.copy()
    hi = X.copy()
    lo[:, j] = edges[k - 1]
    hi[:, j] = edges[k]
    xyv = None if xy is None else np.asarray(xy, dtype=float)
    diff = _output(model, hi, xyv) - _output(model, lo, xyv)
    shape = diff.shape[1:]
    cnt = np.bincount(k, minlength=K + 1)[1:].astype(float)
    flat = diff.reshape(diff.shape[0], -1)
    sums = np.vstack(
        [np.bincount(k, weights=flat[:, c], minlength=K + 1)[1:] for c in range(flat.shape[1])]
    ).T
    mean = sums / np.where(cnt > 0, cnt, 1.0)[:, None]
    acc = np.vstack([np.zeros((1, flat.shape[1])), np.cumsum(mean, axis=0)])
    mid = (acc[:-1] + acc[1:]) / 2.0
    centre = (cnt[:, None] * mid).sum(axis=0) / cnt.sum()
    value = (acc - centre).reshape((K + 1,) + shape)
    rug = np.quantile(col, np.linspace(0.05, 0.95, 10))
    return EffectCurve("ale", name, edges, value, None, rug)


def linear_shap(model, X, xy=None):
    """(phi (n, p), base) for OLS / GWR / MGWR models."""
    if not hasattr(model, "linear_shap"):
        raise LabError("Linear SHAP needs an OLS, GWR or MGWR model.")
    return model.linear_shap(np.asarray(X, dtype=float), xy)
