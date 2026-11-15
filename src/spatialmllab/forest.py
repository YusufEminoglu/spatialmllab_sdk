# SPDX-License-Identifier: GPL-2.0-or-later
# Copyright (C) 2026 Yusuf Eminoğlu (Geophilo)
"""Random forest for regression and classification, with quantile regression forest intervals.

Breiman (2001): each tree is grown on a bootstrap sample (n draws with replacement, used as
row weights) with ``mtry`` covariates drawn at every node; regression trees minimise the squared
error, classification trees the Gini impurity (one-hot targets), both through the histogram
builder in :mod:`trees`. Defaults follow Breiman / randomForest: ``mtry = ceil(p/3)`` and
``min_leaf = 5`` for regression, ``mtry = ceil(sqrt(p))`` and ``min_leaf = 1`` for
classification, 300 trees, unlimited depth.

Quantile regression forest (Meinshausen 2006): the conditional distribution at x is the ECDF of
the training targets with weights w_i(x) = (1/T) sum_t c_ti 1[i in L_t(x)] / sum_j c_tj 1[j in L_t(x)],
where c_ti is the bootstrap count of row i in tree t (in-bag rows only); the interval at level
1 - alpha is [Q(alpha/2), Q(1 - alpha/2)] with Q(a) = min{y : F(y) >= a}.

``engine="sklearn"`` grows each tree with ``sklearn.tree.DecisionTreeRegressor`` /
``DecisionTreeClassifier`` on the same bootstrap counts (as sample weights) and converts it to
TreeArrays, so TreeSHAP, intervals and the AOA work the same way.
"""

from __future__ import annotations

import math

import numpy as np

from . import trees as T
from .errors import LabError


def default_mtry(p: int, task: str) -> int:
    return max(1, math.ceil(p / 3.0)) if task == "regression" else max(1, math.ceil(math.sqrt(p)))


class RandomForest:
    def __init__(
        self,
        task: str = "regression",
        n_trees: int = 300,
        mtry: int | None = None,
        min_leaf: int | None = None,
        max_depth: int | None = None,
        max_bins: int = 64,
        seed: int = 42,
        engine: str = "native",
        feedback=None,
    ):
        self.task = task
        self.n_trees = int(n_trees)
        self.mtry = mtry
        self.min_leaf = min_leaf if min_leaf is not None else (5 if task == "regression" else 1)
        self.max_depth = max_depth
        self.max_bins = int(max_bins)
        self.seed = int(seed)
        self.engine = engine
        self.feedback = feedback
        self.trees: list[T.TreeArrays] = []

    # ── fitting ─────────────────────────────────────────────────────────
    def fit(
        self, X, y, cat: dict | None = None, n_classes: int | None = None, step=None
    ) -> "RandomForest":
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        n, p = X.shape
        if n < 2:
            raise LabError("The random forest needs at least two training rows.")
        self.p = p
        self.cat = dict(cat or {})
        mtry = int(self.mtry) if self.mtry else default_mtry(p, self.task)
        self.mtry_used = max(1, min(p, mtry))
        if self.task == "classification":
            yc = y.astype(np.int64)
            self.n_classes: int | None = int(n_classes or (yc.max() + 1))
            g = np.zeros((n, self.n_classes))
            g[np.arange(n), yc] = 1.0
        else:
            self.n_classes = None
            g = y.astype(float)[:, None]
        h = np.ones(n)
        self.binner = T.Binner(self.max_bins, self.cat).fit(X)
        Xb = self.binner.transform(X)
        children = np.random.SeedSequence(self.seed).spawn(self.n_trees)
        self.trees = []
        self.inbag = np.zeros((self.n_trees, n), dtype=np.int32)
        use_sk = self.engine == "sklearn"
        for t in range(self.n_trees):
            rng = np.random.default_rng(children[t])
            draw = rng.integers(0, n, n)
            counts = np.bincount(draw, minlength=n)
            self.inbag[t] = counts
            if use_sk:
                tree = self._sk_tree(X, y, counts, rng)
            else:
                tree = T.build_tree(
                    Xb,
                    g,
                    h,
                    counts.astype(float),
                    self.binner,
                    max_depth=self.max_depth,
                    min_leaf=self.min_leaf,
                    lam=0.0,
                    mtry=self.mtry_used,
                    rng=rng,
                )
            self.trees.append(tree)
            if step is not None:
                step.tick(t, self.n_trees, every=10)
        self.packed = T.pack(self.trees)
        self.values = T.stacked_values(self.trees)
        self.y_train = y.astype(float) if self.task == "regression" else y.astype(np.int64)
        self._train_leaves = self.packed.apply(X)  # (n, T) global leaf ids
        self._qrf_index()
        self._oob(X)
        return self

    def _sk_tree(self, X, y, counts, rng):
        from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

        seed = int(rng.integers(0, 2**31 - 1))
        if self.task == "classification":
            est = DecisionTreeClassifier(
                max_features=self.mtry_used,
                min_samples_leaf=self.min_leaf,
                max_depth=self.max_depth,
                random_state=seed,
            )
            yy = y.astype(np.int64)
            est.fit(X, yy, sample_weight=counts.astype(float))
            tree = T.from_sklearn(est, classes=self.n_classes)
            full = np.zeros((tree.value.shape[0], self.n_classes))
            full[:, est.classes_.astype(np.int64)] = tree.value
            tree.value = full
            return tree
        est = DecisionTreeRegressor(
            max_features=self.mtry_used,
            min_samples_leaf=self.min_leaf,
            max_depth=self.max_depth,
            random_state=seed,
        )
        est.fit(X, y.astype(float), sample_weight=counts.astype(float))
        return T.from_sklearn(est, n_outputs=1)

    def _qrf_index(self):
        """Per tree: training rows sorted by leaf with their bootstrap counts (in-bag only)."""
        self._members = []
        for t in range(self.n_trees):
            lv = self._train_leaves[:, t]
            c = self.inbag[t]
            rows = np.nonzero(c > 0)[0]
            order = rows[np.argsort(lv[rows], kind="stable")]
            leaves = lv[order]
            uniq, start = np.unique(leaves, return_index=True)
            end = np.append(start[1:], order.size)
            tot = np.add.reduceat(c[order].astype(float), start) if order.size else np.empty(0)
            self._members.append((uniq, start, end, order, tot))

    def _oob(self, X):
        oob = self.inbag == 0  # (T, n)
        cnt = oob.sum(axis=0)
        vals = self.values[self._train_leaves]  # (n, T, K)
        s = np.einsum("tn,ntk->nk", oob.astype(float), vals)
        with np.errstate(invalid="ignore", divide="ignore"):
            pred = s / cnt[:, None]
        ok = cnt > 0
        self.oob_prediction = np.where(ok[:, None], pred, np.nan)
        if not ok.any():
            self.oob_score = None
            return
        if self.task == "regression":
            yt = self.y_train[ok]
            e = yt - pred[ok, 0]
            sst = ((yt - yt.mean()) ** 2).sum()
            self.oob_score = float(1 - (e**2).sum() / sst) if sst > 0 else None
        else:
            self.oob_score = float((pred[ok].argmax(axis=1) == self.y_train[ok]).mean())

    # ── prediction ──────────────────────────────────────────────────────
    def _mean_values(self, X):
        leaves = self.packed.apply(X)
        return self.values[leaves].mean(axis=1)  # (n, K)

    def predict(self, X):
        v = self._mean_values(np.asarray(X, dtype=float))
        if self.task == "regression":
            return v[:, 0]
        return v.argmax(axis=1)

    def predict_proba(self, X):
        if self.task != "classification":
            raise LabError("Class probabilities exist for classification only.")
        return self._mean_values(np.asarray(X, dtype=float))

    def qrf_weights(self, X) -> np.ndarray:
        """Dense (m, n_train) QRF weights; rows sum to 1."""
        leaves = self.packed.apply(np.asarray(X, dtype=float))
        m = leaves.shape[0]
        n = self.y_train.size
        idx_all, w_all = [], []
        for t in range(self.n_trees):
            uniq, start, end, order, tot = self._members[t]
            pos = np.searchsorted(uniq, leaves[:, t])
            pos = np.clip(pos, 0, max(uniq.size - 1, 0))
            okl = uniq.size > 0 and True
            if not okl:
                continue
            hit = uniq[pos] == leaves[:, t]
            s, e = start[pos], end[pos]
            lens = np.where(hit, e - s, 0)
            total = int(lens.sum())
            if total == 0:
                continue
            q_rep = np.repeat(np.arange(m), lens)
            first = np.repeat(s, lens)
            offs = np.arange(total) - np.repeat(np.cumsum(lens) - lens, lens)
            train = order[first + offs]
            wt = self.inbag[t][train] / np.repeat(tot[pos], lens)
            idx_all.append(q_rep * n + train)
            w_all.append(wt)
        if not idx_all:
            return np.zeros((m, n))
        W = np.bincount(
            np.concatenate(idx_all), weights=np.concatenate(w_all), minlength=m * n
        ).reshape(m, n)
        return W / self.n_trees

    def predict_quantiles(self, X, quantiles, chunk: int = 2000) -> np.ndarray:
        """(m, len(quantiles)) QRF quantiles (Meinshausen 2006)."""
        if self.task != "regression":
            raise LabError("Quantile intervals exist for regression only.")
        X = np.asarray(X, dtype=float)
        qs = np.asarray(quantiles, dtype=float)
        order = np.argsort(self.y_train, kind="stable")
        ys = self.y_train[order]
        out = np.empty((X.shape[0], qs.size))
        for s in range(0, X.shape[0], chunk):
            W = self.qrf_weights(X[s : s + chunk])[:, order]
            cw = np.cumsum(W, axis=1)
            cw /= np.where(cw[:, -1:] > 0, cw[:, -1:], 1.0)
            for j, q in enumerate(qs):
                k = np.argmax(cw >= q - 1e-12, axis=1)
                out[s : s + chunk, j] = ys[k]
        return out

    def predict_interval(self, X, level: float = 0.9):
        a = (1.0 - float(level)) / 2.0
        q = self.predict_quantiles(X, [a, 1.0 - a])
        return q[:, 0], q[:, 1]

    def impurity_importance(self) -> np.ndarray:
        return T.impurity_importance(self.trees, self.p)
