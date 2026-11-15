# SPDX-License-Identifier: GPL-2.0-or-later
# Copyright (C) 2026 Yusuf Eminoğlu (Geophilo)
"""One predictive-mapping study in one call: explore, design, validate, explain and the AOA.

:func:`run_study` follows the stages of the QGIS plugin 02SpatialML on a :class:`SampleTable`:

1. Explore: variogram of the target and of the OLS residuals, VIF and correlation matrix.
2. Design: the chosen validation design (block size and buffer radius default to the practical
   range of the variogram) plus random k-fold for comparison, and the nearest-neighbour distance
   diagnostics against the prediction locations.
3. Validate: every model cross-validated on the same folds (nested tuning when asked), then on the
   random folds with the chosen hyperparameters, then refitted on all samples; the leaderboard is
   sorted by RMSE (regression) or 1 - balanced accuracy (classification).
4. Explain: permutation importance on held-out folds, TreeSHAP for the best tree model, PDP / ICE
   and ALE for the most important covariates of the best model.
5. AOA: dissimilarity index model weighted by the permutation importance of the best model.

Use :func:`predict.predict_grid` or :meth:`StudyResult.predict` for the map.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from . import aoa as A
from . import explain as E
from . import folds as F
from . import models as M
from . import nnd as N
from . import validate as V
from . import variogram as VG
from .errors import Cancelled, LabError
from .progress import as_step


@dataclass
class StudyResult:
    table: Any
    cv_scheme: str
    explore: dict = field(default_factory=dict)
    variogram: Any = None
    foldsets: dict = field(default_factory=dict)
    nnd: dict | None = None
    cv: dict = field(default_factory=dict)
    leaderboard: list = field(default_factory=list)
    best: str | None = None
    models: dict = field(default_factory=dict)
    importance: dict = field(default_factory=dict)
    shap: Any = None
    shap_model: str | None = None
    effects: dict = field(default_factory=dict)
    effects_model: str | None = None
    aoa: Any = None
    interval: float = 0.9
    log: list = field(default_factory=list)

    def optimism_gap(self) -> dict:
        """{model: spatial RMSE - random RMSE} (regression) or random BA - spatial BA (classification)."""
        return optimism_gap(self.cv, self.models, self.cv_scheme)

    def leaderboard_rows(self) -> list:
        return [s.to_dict() for s in self.leaderboard]

    def predict(self, X, xy=None, model: str | None = None, encoded: bool = False) -> dict:
        """Prediction outputs for raw covariate rows with the best (or the named) model, AOA included."""
        from .predict import predict_rows

        key = model or self.best
        if key not in self.models:
            raise LabError(f"No fitted model '{key}'.")
        return predict_rows(
            self.models[key], self.table, X, xy, self.interval, self.aoa, encoded=encoded
        )

    def predict_grid(
        self, stack, x_min: float, y_max: float, cell: float, model: str | None = None, **kw
    ) -> dict:
        from .predict import predict_grid

        key = model or self.best
        return predict_grid(
            self.models[key], self.table, stack, x_min, y_max, cell, self.interval, self.aoa, **kw
        )


def explore(table) -> dict:
    """Variograms of the target and of the OLS residuals, VIF and the covariate correlation matrix."""
    from .linear import OLS, design, vif

    log = []
    z = table.y.astype(float)
    if table.task == "classification":
        z = (table.y == np.bincount(table.y.astype(int)).argmax()).astype(float)
    vg_target = vg_res = None
    try:
        vg_target = VG.fit(table.xy, z, on="target")
    except LabError as exc:
        log.append(f"Variogram of the target: {exc}")
    if table.task == "regression":
        try:
            ols = OLS(table.names).fit(table.X, table.y, table.cat_map)
            vg_res = VG.fit(table.xy, ols.residuals, on="ols_residuals")
        except LabError as exc:
            log.append(f"Variogram of the OLS residuals: {exc}")
    Ad, labels, _src = design(table.X, table.cat_map, True, table.names)
    with np.errstate(invalid="ignore", divide="ignore"):
        corr = np.corrcoef(table.X, rowvar=False) if table.p > 1 else np.ones((1, 1))
    try:
        vifs = vif(Ad, labels)
    except np.linalg.LinAlgError:
        vifs = {}
    return {
        "variogram_target": vg_target,
        "variogram_residuals": vg_res,
        "variogram": vg_res if vg_res is not None else vg_target,
        "vif": vifs,
        "corr": corr,
        "names": list(table.names),
        "log": log,
    }


def suggested_size(variogram) -> float | None:
    """Default block size and bLOO radius: the practical range of the variogram (metres)."""
    if variogram is None or not np.isfinite(variogram.range) or variogram.range <= 0:
        return None
    return float(variogram.range)


def optimism_gap(cv: dict, models, scheme: str) -> dict:
    out = {}
    for key in models:
        a = cv.get(f"{key}:{scheme}")
        b = cv.get(f"{key}:random")
        if a is None or b is None or scheme == "random":
            continue
        if a.score.rmse is not None and b.score.rmse is not None:
            out[key] = a.score.rmse - b.score.rmse
        elif a.score.balanced_accuracy is not None and b.score.balanced_accuracy is not None:
            out[key] = b.score.balanced_accuracy - a.score.balanced_accuracy
    return out


def models_for(table, keys, log=None) -> list:
    """The chosen models that support the task and the sample size (others are logged and skipped)."""
    log = log if log is not None else []
    out = []
    for k in keys:
        if k not in M.MODELS:
            raise LabError(f"Unknown model '{k}'.")
        if not M.supports(k, table.task):
            log.append(f"{M.MODELS[k].label} skipped: it does not support {table.task}.")
            continue
        if k == "gbm" and table.task == "classification" and len(table.classes) > 2:
            log.append("Gradient boosting skipped: binary classification only.")
            continue
        if (k == "gwr" and table.n > 20000) or (k == "mgwr" and table.n > 10000):
            log.append(f"{M.MODELS[k].label} skipped: too many samples for the native engine.")
            continue
        out.append(k)
    if not out:
        raise LabError("None of the chosen models supports this task.")
    return out


def subset_rows(table, m: int, seed: int) -> np.ndarray:
    """Stratified (by target decile / class) subset of at most m rows, sorted."""
    n = table.n
    if n <= m:
        return np.arange(n)
    rng = np.random.default_rng(seed)
    if table.task == "classification":
        strata = table.y.astype(int)
    else:
        strata = np.searchsorted(np.quantile(table.y, np.linspace(0, 1, 11)[1:-1]), table.y)
    rows: list = []
    for s in np.unique(strata):
        idx = np.nonzero(strata == s)[0]
        take = max(1, int(round(m * idx.size / n)))
        rows.extend(rng.choice(idx, min(take, idx.size), replace=False).tolist())
    return np.sort(np.array(rows[:m] if len(rows) > m else rows))


def run_study(
    table,
    cv: str = "blocks",
    k: int = 5,
    block_size: float | None = None,
    buffer_radius: float | None = None,
    pred_xy=None,
    models=("ols", "rf", "gbm", "gwr"),
    model_params: dict | None = None,
    tune: bool = True,
    compare_random: bool = True,
    engine: str = "native",
    importance_repeats: int = 10,
    interval: float = 0.9,
    seed: int = 42,
    inner_k: int = 3,
    explain: bool = True,
    shap_max_rows: int = 500,
    shap_max_trees: int = 100,
    pdp_features=None,
    pdp_grid: int = 25,
    aoa: bool = True,
    feedback=None,
) -> StudyResult:
    """Run a whole study on ``table``; see the module docstring for the stages.

    ``pred_xy`` (m, 2) are the prediction locations (needed by kNNDM and by the distance
    diagnostics). ``model_params`` = {model key: parameters} overrides the defaults of
    ``models.MODELS`` (for example ``{"rf": {"n_trees": 100}}``). ``engine="sklearn"`` grows the random forest and boosting trees with
    scikit-learn when it is installed.
    """
    step = as_step(feedback)
    res = StudyResult(table=table, cv_scheme=cv, interval=float(interval))
    # 1. explore
    res.explore = explore(table)
    res.log += res.explore.pop("log")
    res.variogram = res.explore["variogram"]
    step.set(5)
    # 2. design
    size, radius = block_size, buffer_radius
    if cv in ("blocks", "hex") and not size:
        size = suggested_size(res.variogram)
        if size is None:
            raise LabError("No variogram range is available; set block_size.")
    if cv == "bloo" and not radius:
        radius = suggested_size(res.variogram)
        if radius is None:
            raise LabError("No variogram range is available; set buffer_radius.")
    primary = F.make_folds(table.xy, cv, k=k, size=size, radius=radius, pred_xy=pred_xy, seed=seed)
    res.foldsets = {cv: primary}
    res.log.append(primary.note)
    if compare_random and cv != "random":
        res.foldsets["random"] = F.make_folds(table.xy, "random", k=k, seed=seed)
    res.nnd = N.g_functions(table.xy, pred_xy, res.foldsets)
    step.set(10)
    # 3. validate
    keys = models_for(table, models, res.log)
    span = 60.0 / len(keys)
    for i, key in enumerate(keys):
        try:
            _validate_one(
                res,
                key,
                table,
                primary,
                cv,
                step.sub(10 + span * i, 10 + span * (i + 1)),
                model_params,
                tune,
                engine,
                seed,
                inner_k,
                importance_repeats,
                interval,
            )
        except Cancelled:
            raise
        except LabError as exc:
            for name in (f"{key}:{cv}", f"{key}:random"):
                res.cv.pop(name, None)
            res.models.pop(key, None)
            res.log.append(f"{M.MODELS[key].label} skipped: {exc}")
    keys = [k for k in keys if k in res.models]
    if not keys:
        raise LabError("Every chosen model failed; see the log: " + " ".join(res.log))
    res.leaderboard = sorted(
        [c.score for c in res.cv.values()], key=lambda s: (s.scheme != cv, s.error())
    )
    res.best = [s for s in res.leaderboard if s.scheme == cv][0].model
    step.set(70)
    # 4. explain
    if explain:
        for key in keys:
            res.importance[key] = E.permutation_importance(
                res.cv[f"{key}:{cv}"], table, importance_repeats, seed
            )
        tree_keys = [
            s.model for s in res.leaderboard if s.scheme == cv and res.models[s.model].is_tree
        ]
        if tree_keys:
            tk = tree_keys[0]
            tm = res.models[tk]
            rows = subset_rows(table, shap_max_rows, seed)
            vals = E.tree_shap(tm, table.X[rows], max_trees=shap_max_trees)
            total = len(tm.tree_ensemble()[0])
            res.shap = E.ShapResult(
                vals,
                E.tree_shap_base(tm, shap_max_trees),
                rows,
                list(table.names),
                min(total, shap_max_trees),
                total,
            )
            res.shap_model = tk
        best = res.models[res.best]
        imp = res.importance[res.best].mean
        feats = (
            list(pdp_features) if pdp_features else [table.names[j] for j in np.argsort(-imp)[:6]]
        )
        for nm in feats:
            c = E.pdp_ice(best, table.X, nm, pdp_grid, 100, seed, table.xy)
            res.effects[f"pdp:{nm}"] = c
            if nm not in table.categorical:
                res.effects[f"ale:{nm}"] = E.ale(best, table.X, nm, 20, table.xy)
        res.effects_model = res.best
    step.set(90)
    # 5. area of applicability
    if aoa:
        imp_r = res.importance.get(res.best)
        if imp_r is None:
            imp_r = E.permutation_importance(
                res.cv[f"{res.best}:{cv}"], table, importance_repeats, seed
            )
            res.importance[res.best] = imp_r
        w = np.maximum(imp_r.mean, 0.0)
        if w.sum() <= 0:
            w = np.ones_like(w)
            res.log.append(
                "AOA: every permutation importance is <= 0; covariates weighted equally."
            )
        res.aoa = A.train_di(table, w, primary)
    step.set(100)
    return res


def _validate_one(
    res,
    key,
    table,
    primary,
    cv,
    sub,
    model_params,
    tune,
    engine,
    seed,
    inner_k,
    importance_repeats,
    interval,
) -> None:
    """Cross-validate one model on the primary and random designs and refit it on all samples."""
    do_tune = tune and bool(M.MODELS[key].grid) and cv != "bloo"
    if tune and cv == "bloo" and M.MODELS[key].grid:
        res.log.append(
            f"{M.MODELS[key].label}: no nested tuning with buffered LOO (defaults used)."
        )
    cvp = V.cross_validate(
        key,
        table,
        primary,
        params=(model_params or {}).get(key),
        engine=engine,
        seed=seed,
        feedback=sub.sub(0, 60),
        tune_grid=do_tune,
        inner_k=inner_k,
        perm_repeats=importance_repeats,
        level=interval,
    )
    res.cv[f"{key}:{cv}"] = cvp
    chosen = dict(cvp.score.params)
    if "random" in res.foldsets and cv != "random":
        res.cv[f"{key}:random"] = V.cross_validate(
            key,
            table,
            res.foldsets["random"],
            params=chosen,
            engine=engine,
            seed=seed,
            feedback=sub.sub(60, 85),
            level=interval,
        )
    sch = dict(V._schema(table, primary), step=sub.sub(85, 100))
    final = dict(chosen, inference=True) if key == "mgwr" else chosen
    model = M.make(key, table.task, final, engine, V.fold_seed(seed, key, -1))
    model.fit(table.X, table.y, table.xy, sch)
    if table.task == "regression" and M.MODELS[key].interval == "conformal":
        model.set_conformal(table.y - cvp.yhat)
    res.models[key] = model
