# SPDX-License-Identifier: GPL-2.0-or-later
# Copyright (C) 2026 Yusuf Eminoğlu (Geophilo)
"""Ordinary least squares with diagnostics, the design matrix shared with GWR/MGWR, and the
Student t distribution (numpy only).

OLS: beta = (X'X)^-1 X'y solved through the QR decomposition X = QR (beta = R^-1 Q'y);
s^2 = RSS / (n - k); adjusted R^2 = 1 - (1 - R^2)(n - 1)/(n - k); AICc in the form used for GWR
(Fotheringham et al. 2002, eq. 2.33, with tr(S) = k): 2n ln(sigma) + n ln(2 pi) + n (n + k) / (n - 2 - k),
sigma^2 = RSS / n; VIF_j = 1 / (1 - R_j^2) from regressing column j on the others.
Prediction interval: y0 +- t_{1-alpha/2, n-k} s sqrt(1 + x0' (X'X)^-1 x0).

Categorical covariates enter as one-hot columns with the first level dropped; an unseen code
(-1) gets all-zero dummies (the reference level).

t distribution: the regularised incomplete beta function by the continued fraction of
Numerical Recipes (Press et al. 2007, sec. 6.4, modified Lentz), the CDF
F(t) = 1 - I_{nu/(nu+t^2)}(nu/2, 1/2)/2 for t > 0, and the quantile by bisection to 1e-13.
"""

from __future__ import annotations

import math

import numpy as np

from .errors import LabError


# ── t distribution ──────────────────────────────────────────────────────────
def _betacf(a, b, x, max_iter=500, eps=3e-16):
    tiny = 1e-300
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    d = tiny if abs(d) < tiny else d
    d = 1.0 / d
    h = d
    for m in range(1, max_iter + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        d = tiny if abs(d) < tiny else d
        c = 1.0 + aa / c
        c = tiny if abs(c) < tiny else c
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        d = tiny if abs(d) < tiny else d
        c = 1.0 + aa / c
        c = tiny if abs(c) < tiny else c
        d = 1.0 / d
        de = d * c
        h *= de
        if abs(de - 1.0) < eps:
            break
    return h


def betainc(a: float, b: float, x: float) -> float:
    """Regularised incomplete beta I_x(a, b)."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    lbt = (
        math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log1p(-x)
    )
    if x < (a + 1.0) / (a + b + 2.0):
        return math.exp(lbt) * _betacf(a, b, x) / a
    return 1.0 - math.exp(lbt) * _betacf(b, a, 1.0 - x) / b


def t_cdf(t: float, df: float) -> float:
    if not math.isfinite(t):
        return 1.0 if t > 0 else 0.0
    x = df / (df + t * t)
    tail = 0.5 * betainc(df / 2.0, 0.5, x)
    return 1.0 - tail if t > 0 else tail


def t_ppf(q: float, df: float) -> float:
    """Quantile of Student's t with ``df`` degrees of freedom."""
    if not 0.0 < q < 1.0:
        raise LabError("t quantile needs 0 < q < 1.")
    if df <= 0:
        return float("nan")
    if q == 0.5:
        return 0.0
    if q < 0.5:
        return -t_ppf(1.0 - q, df)
    lo, hi = 0.0, 1.0
    while t_cdf(hi, df) < q:
        hi *= 2.0
        if hi > 1e12:
            return float("inf")
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if t_cdf(mid, df) < q:
            lo = mid
        else:
            hi = mid
        if hi - lo < 1e-13 * max(1.0, hi):
            break
    return 0.5 * (lo + hi)


# ── design matrix ───────────────────────────────────────────────────────────
def design(X, cat: dict | None = None, intercept: bool = True, names=None):
    """(matrix, column labels, source column per design column) with one-hot categorical columns."""
    X = np.asarray(X, dtype=float)
    cat = dict(cat or {})
    cols, labels, source = [], [], []
    if intercept:
        cols.append(np.ones(X.shape[0]))
        labels.append("intercept")
        source.append(-1)
    for j in range(X.shape[1]):
        nm = names[j] if names is not None else f"x{j}"
        if j in cat:
            for lev in range(1, int(cat[j])):
                cols.append((X[:, j] == lev).astype(float))
                labels.append(f"{nm}={lev}")
                source.append(j)
        else:
            cols.append(X[:, j])
            labels.append(nm)
            source.append(j)
    return np.column_stack(cols) if cols else np.empty((X.shape[0], 0)), labels, np.asarray(source)


def aicc_gwr_form(rss: float, n: int, trs: float) -> float:
    """AICc = 2n ln(sigma) + n ln(2 pi) + n (n + tr S)/(n - 2 - tr S), sigma^2 = RSS/n."""
    if n - 2.0 - trs <= 0 or rss <= 0:
        return float("inf")
    sigma = math.sqrt(rss / n)
    return 2.0 * n * math.log(sigma) + n * math.log(2.0 * math.pi) + n * (n + trs) / (n - 2.0 - trs)


def ols_core(A: np.ndarray, y: np.ndarray):
    """beta, residuals, (A'A)^-1 via QR; raises LabError when A is rank deficient."""
    Q, R = np.linalg.qr(A)
    d = np.abs(np.diag(R))
    if d.size and d.min() <= 1e-10 * max(d.max(), 1e-300):
        raise LabError(
            "The covariates are collinear (the design matrix is rank deficient); remove a "
            "duplicated or constant covariate."
        )
    beta = np.linalg.solve(R, Q.T @ y)
    Rinv = np.linalg.solve(R, np.eye(R.shape[0]))
    xtx_inv = Rinv @ Rinv.T
    return beta, y - A @ beta, xtx_inv


def vif(A: np.ndarray, labels) -> dict:
    """VIF of every non-intercept design column."""
    out = {}
    has_icpt = labels and labels[0] == "intercept"
    start = 1 if has_icpt else 0
    for j in range(start, A.shape[1]):
        others = np.delete(A, j, axis=1)
        if not has_icpt:
            others = np.column_stack([np.ones(A.shape[0]), others])
        yj = A[:, j]
        sol, *_ = np.linalg.lstsq(others, yj, rcond=None)
        res = yj - others @ sol
        sst = ((yj - yj.mean()) ** 2).sum()
        r2 = 1 - (res**2).sum() / sst if sst > 0 else 1.0
        out[labels[j]] = float(1.0 / (1.0 - r2)) if r2 < 1 - 1e-12 else float("inf")
    return out


class OLS:
    """Linear regression baseline (regression task only)."""

    def __init__(self, names=None):
        self.names = names

    def fit(self, X, y, cat: dict | None = None):
        self.cat = dict(cat or {})
        A, self.labels, self.source = design(X, self.cat, True, self.names)
        y = np.asarray(y, dtype=float)
        n, k = A.shape
        if n <= k + 1:
            raise LabError(f"OLS needs more samples ({n}) than coefficients plus one ({k + 1}).")
        self.beta, res, self.xtx_inv = ols_core(A, y)
        self.n, self.k = n, k
        self.rss = float(res @ res)
        self.df = n - k
        self.s2 = self.rss / self.df
        sst = float(((y - y.mean()) ** 2).sum())
        self.r2 = 1 - self.rss / sst if sst > 0 else float("nan")
        self.adj_r2 = 1 - (1 - self.r2) * (n - 1) / (n - k) if sst > 0 else float("nan")
        self.aicc = aicc_gwr_form(self.rss, n, k)
        self.se = np.sqrt(np.diag(self.xtx_inv) * self.s2)
        self.t = self.beta / np.where(self.se > 0, self.se, np.nan)
        self.vif = vif(A, self.labels)
        self.residuals = res
        self.x_mean = A.mean(axis=0)
        return self

    def predict(self, X):
        A, _, _ = design(X, self.cat, True, self.names)
        return A @ self.beta

    def predict_interval(self, X, level: float = 0.9):
        A, _, _ = design(X, self.cat, True, self.names)
        yhat = A @ self.beta
        tq = t_ppf(1.0 - (1.0 - level) / 2.0, self.df)
        lev = np.einsum("ij,jk,ik->i", A, self.xtx_inv, A)
        half = tq * math.sqrt(self.s2) * np.sqrt(1.0 + lev)
        return yhat - half, yhat + half

    def linear_shap(self, X):
        """phi_j = beta_j (x_j - mean_j) per design column, summed back to the source covariates."""
        A, _, _ = design(X, self.cat, True, self.names)
        contrib = (A - self.x_mean) * self.beta
        p = int(self.source.max()) + 1 if self.source.size else 0
        out = np.zeros((A.shape[0], p))
        for c in range(1, A.shape[1]):
            out[:, self.source[c]] += contrib[:, c]
        return out, float(self.x_mean @ self.beta)
