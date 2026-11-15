# SPDX-License-Identifier: GPL-2.0-or-later
# Copyright (C) 2026 Yusuf Eminoğlu (Geophilo)
"""Gradient boosting with squared-error or binary logistic loss (Friedman 2001, 2002).

F_0 is the mean of y (regression) or the log-odds of the positive class (binary). At round m,
on a subsample of rows drawn without replacement (fraction 0.8, Friedman 2002), the pseudo
residual g_i = y_i - F(x_i) (squared error) or g_i = y_i - p_i with hessian h_i = p_i(1 - p_i)
(logistic) is fitted by a depth-limited histogram tree whose leaf values are the Newton steps
gamma = sum g / (sum h + lam); F <- F + nu * tree. Defaults: nu = 0.05, depth 4, subsample 0.8,
lam = 1, min_leaf 5.

The number of rounds is chosen by early stopping on an inner validation split (patience 30,
at most 500 rounds). When the caller gives coordinates the split is spatial: one fold of the
inner design (``design``; coordinate clusters unless the validation code passes the outer
scheme), so the stopping rule does not see rows near the validation rows. The model trained on
the inner training part is kept, truncated at the best round (no refit), which costs one fit.
"""

from __future__ import annotations

import numpy as np

from . import trees as T
from .errors import LabError


def _sigmoid(f):
    return 1.0 / (1.0 + np.exp(-np.clip(f, -35, 35)))


class GradientBoosting:
    def __init__(
        self,
        task: str = "regression",
        learning_rate: float = 0.05,
        max_depth: int = 4,
        subsample: float = 0.8,
        lam: float = 1.0,
        min_leaf: int = 5,
        n_estimators: int = 500,
        early_stopping: bool = True,
        patience: int = 30,
        max_bins: int = 64,
        seed: int = 42,
        engine: str = "native",
        design: tuple | None = None,
    ):
        self.task = task
        self.learning_rate = float(learning_rate)
        self.max_depth = int(max_depth)
        self.subsample = float(subsample)
        self.lam = float(lam)
        self.min_leaf = int(min_leaf)
        self.n_estimators = int(n_estimators)
        self.early_stopping = bool(early_stopping)
        self.patience = int(patience)
        self.max_bins = int(max_bins)
        self.seed = int(seed)
        self.engine = engine
        self.design = design
        self.trees: list[T.TreeArrays] = []

    def fit(self, X, y, xy=None, cat: dict | None = None, n_classes: int | None = None, step=None):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        n, p = X.shape
        self.p = p
        if self.task == "classification":
            k = int(n_classes or (int(y.max()) + 1))
            if k > 2:
                raise LabError(
                    "Gradient boosting supports binary classification only; use the random forest "
                    "for more than two classes."
                )
            self.n_classes: int | None = 2
        else:
            self.n_classes = None
        rng = np.random.default_rng(np.random.SeedSequence([self.seed, 7]))
        valid = np.zeros(n, dtype=bool)
        if self.early_stopping and n >= 30:
            if xy is not None:
                from . import folds as _folds

                scheme, size = self.design or ("cluster", None)
                fs = _folds.make_folds(
                    np.asarray(xy, dtype=float), scheme, k=5, size=size, seed=self.seed
                )
                first = int(np.min(fs.fold[fs.fold >= 0]))
                valid = fs.fold == first
            else:
                valid[rng.permutation(n)[: max(1, n // 5)]] = True
            if valid.all() or not valid.any():
                valid[:] = False
        train = ~valid
        self.binner = T.Binner(self.max_bins, cat).fit(X[train])
        Xb = self.binner.transform(X)
        yt = y[train]
        if self.task == "classification":
            pm = np.clip(yt.mean(), 1e-6, 1 - 1e-6)
            self.f0 = float(np.log(pm / (1 - pm)))
        else:
            self.f0 = float(yt.mean())
        F = np.full(n, self.f0)
        best_loss, best_m, since = np.inf, 0, 0
        self.trees = []
        self.val_curve = []
        idx_train = np.nonzero(train)[0]
        n_sub = max(2, int(round(self.subsample * idx_train.size)))
        for m in range(self.n_estimators):
            if self.task == "classification":
                pr = _sigmoid(F)
                g = y - pr
                h = np.maximum(pr * (1 - pr), 1e-12)
            else:
                g = y - F
                h = np.ones(n)
            w = np.zeros(n)
            w[rng.choice(idx_train, size=n_sub, replace=False)] = 1.0
            tree = T.build_tree(
                Xb,
                g[:, None],
                h,
                w,
                self.binner,
                max_depth=self.max_depth,
                min_leaf=self.min_leaf,
                lam=self.lam,
                mtry=None,
                rng=rng,
            )
            tree.value = tree.value * self.learning_rate
            self.trees.append(tree)
            F = F + tree.predict(X)[:, 0]
            if valid.any():
                if self.task == "classification":
                    pv = np.clip(_sigmoid(F[valid]), 1e-15, 1 - 1e-15)
                    loss = float(-np.mean(y[valid] * np.log(pv) + (1 - y[valid]) * np.log(1 - pv)))
                else:
                    loss = float(np.mean((y[valid] - F[valid]) ** 2))
                self.val_curve.append(loss)
                if loss < best_loss - 1e-12:
                    best_loss, best_m, since = loss, m + 1, 0
                else:
                    since += 1
                    if since >= self.patience:
                        break
            if step is not None:
                step.tick(m, self.n_estimators, every=20)
        if valid.any():
            self.trees = self.trees[: max(best_m, 1)]
        self.n_rounds = len(self.trees)
        self.packed = T.pack(self.trees)
        self.values = T.stacked_values(self.trees)
        return self

    def decision_function(self, X):
        X = np.asarray(X, dtype=float)
        leaves = self.packed.apply(X)
        return self.f0 + self.values[leaves][..., 0].sum(axis=1)

    def predict(self, X):
        f = self.decision_function(X)
        if self.task == "classification":
            return (f > 0).astype(np.int64)
        return f

    def predict_proba(self, X):
        p1 = _sigmoid(self.decision_function(X))
        return np.column_stack([1 - p1, p1])

    def impurity_importance(self) -> np.ndarray:
        return T.impurity_importance(self.trees, self.p)
