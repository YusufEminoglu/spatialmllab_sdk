# SPDX-License-Identifier: GPL-2.0-or-later
# Copyright (C) 2026 Yusuf Eminoğlu (Geophilo)
"""Cross-validation, nested tuning, metrics and residual autocorrelation.

Metrics on pooled held-out predictions: RMSE, MAE, R^2 = 1 - SSE/SST, bias = mean(yhat - y),
Lin's (1989) concordance correlation CCC = 2 s_xy / (s_x^2 + s_y^2 + (mean_x - mean_y)^2) with
1/n moments; classification: accuracy, balanced accuracy (mean recall over the classes present in
y), Cohen's kappa, macro F1 (over the classes present in y or predicted), log loss (p clipped to
[1e-15, 1 - 1e-15]) and the multi-class Brier score mean_i sum_c (p_ic - 1[y_i = c])^2.

Moran's I of residuals (Moran 1950) on 8 nearest neighbours, row-standardised:
I = (n / S0) sum_ij w_ij z_i z_j / sum_i z_i^2 with z = e - mean(e) and S0 = n; one-sided
permutation p = (1 + #{I_perm >= I}) / (R + 1), R = 999, seeded.

Nested tuning: within each outer training set the grid is scored on an inner design
(:func:`folds.inner_design`, k = 3) and the best configuration is fitted on the whole outer
training set; the outer test rows are never seen while choosing (Varma & Simon 2006). The
leaderboard score is therefore the nested estimate. Child seeds are derived from
(seed, model key, fold) so a fold always gets the same seed (replay).
"""

from __future__ import annotations

import itertools
import math
import zlib
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from . import folds as F
from . import models as M
from .errors import LabError
from .progress import as_step


@dataclass
class ModelScore:
    model: str
    scheme: str
    params: dict
    rmse: float | None = None
    mae: float | None = None
    r2: float | None = None
    bias: float | None = None
    ccc: float | None = None
    accuracy: float | None = None
    balanced_accuracy: float | None = None
    kappa: float | None = None
    macro_f1: float | None = None
    log_loss: float | None = None
    brier: float | None = None
    moran_i_residual: float | None = None
    moran_p: float | None = None
    coverage: float | None = None

    def error(self) -> float:
        """The number the leaderboard sorts by (lower is better)."""
        if self.rmse is not None:
            return self.rmse
        if self.balanced_accuracy is not None:
            return 1.0 - self.balanced_accuracy
        return float("inf")

    def to_dict(self) -> dict:
        return {k: getattr(self, k) for k in self.__dataclass_fields__}


@dataclass
class CVResult:
    model: str
    scheme: str
    y: np.ndarray
    yhat: np.ndarray
    proba: np.ndarray | None
    lower: np.ndarray | None
    upper: np.ndarray | None
    fold: np.ndarray
    fold_models: list
    score: ModelScore
    fold_params: dict = field(default_factory=dict)  # fold -> params used (nested choice)
    inner_scores: dict = field(default_factory=dict)  # fold -> list of grid scores
    grid: list = field(default_factory=list)
    perm_cache: dict | None = None  # bLOO: permuted predictions computed inline
    task: str = "regression"


@dataclass
class TuneResult:
    model: str
    grid: list
    scores: list
    best: dict


def fold_seed(seed: int, key: str, f: int) -> int:
    ss = np.random.SeedSequence([int(seed), zlib.crc32(key.encode()) & 0xFFFFFFFF, int(f) + 1])
    return int(ss.generate_state(1)[0])


# ── metrics ─────────────────────────────────────────────────────────────────
def _f(v):
    return None if v is None or not math.isfinite(float(v)) else float(v)


def metrics(y, yhat, task, proba=None, classes=None) -> dict:
    y = np.asarray(y, dtype=float)
    yhat = np.asarray(yhat, dtype=float)
    ok = np.isfinite(y) & np.isfinite(yhat)
    y, yhat = y[ok], yhat[ok]
    if y.size == 0:
        return {}
    if task == "regression":
        e = yhat - y
        sst = float(((y - y.mean()) ** 2).sum())
        mx, my = yhat.mean(), y.mean()
        sxy = float(((yhat - mx) * (y - my)).mean())
        den = float(yhat.var() + y.var() + (mx - my) ** 2)
        return {
            "rmse": _f(math.sqrt(float((e**2).mean()))),
            "mae": _f(float(np.abs(e).mean())),
            "r2": _f(1.0 - float((e**2).sum()) / sst) if sst > 0 else None,
            "bias": _f(float(e.mean())),
            "ccc": _f(2.0 * sxy / den) if den > 0 else None,
        }
    yi = y.astype(np.int64)
    pi = yhat.astype(np.int64)
    C = (
        int(max(yi.max(), pi.max()) + 1)
        if classes is None
        else (len(classes) if not isinstance(classes, int) else classes)
    )
    cm = np.zeros((C, C))
    np.add.at(cm, (yi, pi), 1)
    n = cm.sum()
    acc = float(np.trace(cm) / n)
    present = cm.sum(axis=1) > 0
    recall = np.diag(cm)[present] / cm.sum(axis=1)[present]
    bal = float(recall.mean())
    pe = float((cm.sum(axis=0) * cm.sum(axis=1)).sum() / n**2)
    kappa = (acc - pe) / (1 - pe) if pe < 1 else None
    used = present | (cm.sum(axis=0) > 0)
    f1s = []
    for c in np.nonzero(used)[0]:
        tp = cm[c, c]
        prec = tp / cm[:, c].sum() if cm[:, c].sum() > 0 else 0.0
        rec = tp / cm[c, :].sum() if cm[c, :].sum() > 0 else 0.0
        f1s.append(2 * prec * rec / (prec + rec) if prec + rec > 0 else 0.0)
    out = {
        "accuracy": acc,
        "balanced_accuracy": bal,
        "kappa": _f(kappa),
        "macro_f1": float(np.mean(f1s)),
    }
    if proba is not None:
        P = np.asarray(proba, dtype=float)[ok]
        Pc = np.clip(P, 1e-15, 1 - 1e-15)
        out["log_loss"] = _f(float(-np.mean(np.log(Pc[np.arange(yi.size), yi]))))
        onehot = np.zeros_like(P)
        onehot[np.arange(yi.size), yi] = 1.0
        out["brier"] = _f(float(np.mean(((P - onehot) ** 2).sum(axis=1))))
    return out


def moran_i(values, xy, k: int = 8, permutations: int = 999, seed: int = 42):
    """(I, one-sided permutation p) on k-NN row-standardised weights."""
    from . import optional

    v = np.asarray(values, dtype=float)
    xy = np.asarray(xy, dtype=float)
    ok = np.isfinite(v)
    v, xy = v[ok], xy[ok]
    n = v.size
    if n < k + 2:
        return None, None
    c = xy - xy.min(axis=0)
    _, idx = optional.kdtree(c).query(c, k + 1)
    nb = idx[:, 1:]
    z = v - v.mean()
    denom = float(z @ z)
    if denom <= 0:
        return None, None
    I_obs = float((z * z[nb].mean(axis=1)).sum() / denom)
    rng = np.random.default_rng(seed)
    count = 0
    done = 0
    chunk = max(1, 2_000_000 // max(n * k, 1))
    while done < permutations:
        m = min(chunk, permutations - done)
        perm = np.argsort(rng.random((m, n)), axis=1)
        zp = z[perm]
        lag = zp[:, nb].mean(axis=2)
        Ip = (zp * lag).sum(axis=1) / denom
        count += int((Ip >= I_obs).sum())
        done += m
    return I_obs, (count + 1) / (permutations + 1)


def score_from(
    model_key, scheme, params, task, y, yhat, proba, lower, upper, xy, classes, seed
) -> ModelScore:
    m = metrics(y, yhat, task, proba, classes)
    s = ModelScore(model=model_key, scheme=scheme, params=dict(params), **m)
    if task == "regression":
        I, p = moran_i(y - yhat, xy, seed=seed)
        s.moran_i_residual, s.moran_p = _f(I), _f(p)
        if lower is not None and upper is not None:
            okc = np.isfinite(lower) & np.isfinite(upper) & np.isfinite(y)
            s.coverage = (
                float(((y[okc] >= lower[okc]) & (y[okc] <= upper[okc])).mean())
                if okc.any()
                else None
            )
    return s


# ── CV ──────────────────────────────────────────────────────────────────────
def _grid_list(grid: dict) -> list[dict]:
    if not grid:
        return [{}]
    keys = sorted(grid)
    return [dict(zip(keys, combo)) for combo in itertools.product(*[grid[k] for k in keys])]


def _loss(task, y, yhat):
    if task == "regression":
        return math.sqrt(float(np.mean((y - yhat) ** 2)))
    return 1.0 - metrics(y, yhat, task)["balanced_accuracy"]


def _schema(table, foldset):
    sch = table.schema()
    if foldset is not None:
        sch["design"] = (
            foldset.scheme
            if foldset.scheme in ("random", "blocks", "hex", "cluster")
            else "cluster",
            foldset.size,
        )
    return sch


def tune(
    model_key, table, foldset, grid=None, seed=42, feedback=None, engine="native", base_params=None
) -> TuneResult:
    """Score every grid configuration on ``foldset`` (no nesting) and return the best (lowest loss)."""
    spec = M.MODELS[model_key]
    configs = _grid_list(spec.grid if grid is None else grid)
    step = as_step(feedback)
    scores = []
    for i, cfg in enumerate(configs):
        step.check()
        params = dict(base_params or {})
        params.update(spec.tune_fixed)
        params.update(cfg)
        res = cross_validate(
            model_key,
            table,
            foldset,
            params=params,
            engine=engine,
            seed=seed,
            feedback=step.sub(100.0 * i / len(configs), 100.0 * (i + 1) / len(configs)),
            keep_models=False,
            intervals=False,
            score=False,
        )
        scores.append(_loss(table.task, res.y, res.yhat))
    best = int(np.argmin(scores))
    return TuneResult(model_key, configs, scores, configs[best])


def cross_validate(
    model_key,
    table,
    foldset,
    params=None,
    engine="native",
    seed=42,
    feedback=None,
    *,
    tune_grid: bool = False,
    grid=None,
    inner_k: int = 3,
    perm_repeats: int = 0,
    level: float = 0.9,
    keep_models: bool = True,
    intervals: bool = True,
    score: bool = True,
    fold_params: dict | None = None,
) -> CVResult:
    """Held-out predictions of ``model_key`` for every test fold of ``foldset``.

    ``tune_grid=True`` runs nested tuning (``fold_params`` replays recorded choices instead).
    ``perm_repeats`` > 0 with bLOO computes permuted predictions inline (fold models are not kept).
    """
    step = as_step(feedback)
    task = table.task
    spec = M.MODELS[model_key]
    if task not in spec.tasks:
        raise LabError(f"{spec.label} does not support {task}.")
    n = table.n
    yhat = np.full(n, np.nan)
    C = len(table.classes) if table.classes else None
    proba: Any = np.full((n, C), np.nan) if task == "classification" else None
    lower = np.full(n, np.nan)
    upper = np.full(n, np.nan)
    ids = foldset.test_ids()
    is_bloo = foldset.scheme == "bloo"
    keep = keep_models and not is_bloo
    fold_models, used_params, inner_scores = [], {}, {}
    grid_list = _grid_list(spec.grid if grid is None else grid) if tune_grid else []
    base = dict(params or {})
    schema = _schema(table, foldset)
    perm_cache: Any = None
    perms: Any = None
    if is_bloo and perm_repeats > 0:
        rngp = np.random.default_rng(np.random.SeedSequence([int(seed), 99]))
        perms = rngp.permuted(np.tile(np.arange(n), (perm_repeats * table.p, 1)), axis=1)
        perm_cache = {
            "pred": np.full((perm_repeats, table.p, n), np.nan),
            "proba": None
            if task == "regression"
            else np.full((perm_repeats, table.p, n, C), np.nan),
        }
    for fi, f in enumerate(ids):
        step.check()
        test = foldset.fold == f
        train = foldset.train_mask(f) & ~test
        tr_idx = np.nonzero(train)[0]
        if tr_idx.size < 3:
            continue
        fseed = fold_seed(seed, model_key, f)
        if fold_params is not None and f in fold_params:
            pf = dict(fold_params[f])
        elif tune_grid and len(grid_list) > 1:
            sub = table.subset(tr_idx)
            inner = F.inner_design(foldset, sub.xy, k=inner_k, seed=fseed)
            tr = tune(
                model_key,
                sub,
                inner,
                grid=spec.grid if grid is None else grid,
                seed=fseed,
                engine=engine,
                base_params=base,
            )
            pf = dict(base)
            pf.update(tr.best)
            inner_scores[f] = tr.scores
        else:
            pf = dict(base)
        used_params[f] = dict(pf)
        model: Any = M.make(model_key, task, pf, engine, fseed)
        model.fit(
            table.X[tr_idx],
            table.y[tr_idx],
            table.xy[tr_idx],
            dict(schema, step=step.sub(100.0 * fi / len(ids), 100.0 * (fi + 0.95) / len(ids))),
        )
        te = np.nonzero(test)[0]
        yhat[te] = model.predict(table.X[te], table.xy[te])
        if task == "classification":
            proba[te] = model.predict_proba(table.X[te], table.xy[te])
        elif intervals and spec.interval in ("analytic", "qrf"):
            lo, hi = model.predict_interval(table.X[te], table.xy[te], level)
            if lo is not None:
                lower[te], upper[te] = lo, hi
        if perm_cache is not None:
            R, p = perm_repeats, table.p
            Xp = np.repeat(table.X[te], R * p, axis=0)
            for r in range(R):
                for j in range(p):
                    Xp[r * p + j, j] = table.X[perms[r * p + j, te[0]], j]
            out = model.predict(Xp, np.repeat(table.xy[te], R * p, axis=0))
            perm_cache["pred"][:, :, te[0]] = out.reshape(R, p)
            if task == "classification":
                perm_cache["proba"][:, :, te[0], :] = model.predict_proba(
                    Xp, np.repeat(table.xy[te], R * p, axis=0)
                ).reshape(R, p, C)
        if keep:
            fold_models.append((f, model))
        step.set(100.0 * (fi + 1) / len(ids))
    if task == "regression" and intervals and spec.interval == "conformal":
        res = np.abs(table.y - yhat)
        for f in ids:
            test = foldset.fold == f
            others = ~test & np.isfinite(res)
            q = M.conformal_quantile(res[others], level)
            lower[test] = yhat[test] - q
            upper[test] = yhat[test] + q
    has_int = task == "regression" and np.isfinite(lower).any()
    sc = (
        score_from(
            model_key,
            foldset.scheme,
            base,
            task,
            table.y,
            yhat,
            proba,
            lower if has_int else None,
            upper if has_int else None,
            table.xy,
            table.classes,
            seed,
        )
        if score
        else ModelScore(model_key, foldset.scheme, base)
    )
    if fold_params is None and tune_grid and used_params:
        sc.params = dict(_consensus(used_params, inner_scores, grid_list, base))
    return CVResult(
        model=model_key,
        scheme=foldset.scheme,
        y=table.y.copy(),
        yhat=yhat,
        proba=proba,
        lower=lower if has_int else None,
        upper=upper if has_int else None,
        fold=foldset.fold.copy(),
        fold_models=fold_models,
        score=sc,
        fold_params=used_params,
        inner_scores=inner_scores,
        grid=grid_list,
        perm_cache=perm_cache,
        task=task,
    )


def _consensus(used_params, inner_scores, grid_list, base):
    """Final hyperparameters after nested tuning: the grid point with the lowest mean inner loss."""
    if not inner_scores or not grid_list:
        return next(iter(used_params.values()))
    mean = np.mean(np.array(list(inner_scores.values())), axis=0)
    out = dict(base)
    out.update(grid_list[int(np.argmin(mean))])
    return out
