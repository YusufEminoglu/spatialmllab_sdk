# SPDX-License-Identifier: GPL-2.0-or-later
# Copyright (C) 2026 Yusuf Eminoğlu (Geophilo)
"""Geographically weighted regression (GWR) and multiscale GWR (MGWR), numpy only.

GWR (Brunsdon, Fotheringham & Charlton 1996; Fotheringham, Brunsdon & Charlton 2002):
beta(u_i) = (X'W_iX)^-1 X'W_i y with kernel weights w_ij of the distance d_ij:

* adaptive bisquare (default): w = (1 - (d/d_k)^2)^2 for d < d_k, else 0, where d_k is the
  distance to the k-th nearest sample counting the sample itself, times 1.0000001 (as PySAL mgwr);
* fixed Gaussian: w = exp(-0.5 (d/b)^2), b in metres.

Hat diagonal S_ii = x_i'(X'W_iX)^-1 x_i w_ii; AICc = 2n ln(sigma) + n ln(2 pi) + n (n + tr S)/(n - 2 - tr S)
with sigma^2 = RSS/n (Hurvich, Simonoff & Tsai 1998; Fotheringham et al. 2002 eq. 2.33);
CV = mean((e_i / (1 - S_ii))^2). The bandwidth is found by the golden-section search of PySAL mgwr
(delta = 0.38197, bounds 40 + 2k .. n neighbours for adaptive kernels, half the smallest to twice
the largest pairwise distance for fixed kernels, integer steps for adaptive, stop when two scores
differ by less than 1e-6). Local standard errors from C_i C_i' sigma2, C_i = (X'W_iX)^-1 X'W_i,
sigma2 = RSS/(n - tr S); local t; the multiple-testing adjusted alpha of da Silva & Fotheringham
(2016) xi = alpha k / tr S with critical t at n - tr S degrees of freedom; local R^2 =
1 - sum_j w_ij e_j^2 / sum_j w_ij (y_j - ybar_i)^2 (weighted mean ybar_i); condition number of
X'W_iX per location (square root, i.e. of W_i^(1/2) X). Prediction at a new location uses the same
kernel on the training samples (adaptive: k-th nearest training sample).

MGWR (Fotheringham, Yang & Kang 2017; Oshan et al. 2019): X (except the intercept) and y are
standardised (population sd); back-fitting from the GWR solution: for each term j the partial
residual e + f_j is regressed on x_j alone by a univariate GWR whose bandwidth is chosen by
golden section on its AICc; convergence when SOC = sqrt( (sum (f_new - f)^2 / n) / sum (sum_j f_new,j)^2 )
< 1e-5 or after 200 iterations; a term whose bandwidth repeats five times is frozen (PySAL
default). Covariate-specific ENP_j = tr(R_j) and standard errors from the operator R_j of Yu et al.
(2020), iterated with the final bandwidths: R_j <- A_j (I - sum_{l != j} R_l) with A_j the
univariate hat matrix of term j, until no entry moves by more than 1e-6 of the largest entry of
sum_j R_j (or 200 sweeps); SE_j(i) = sigma sqrt(sum_l (R_j[i,l] / x_ij)^2); adjusted alpha
alpha / ENP_j with ENP_j floored at 1. Computed when n <= 3000. Prediction at a new location evaluates each term's local regression of its final
partial residual at that location with the term's bandwidth.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from .errors import LabError
from .linear import aicc_gwr_form, design, t_ppf

KERNELS = ("bisquare", "gaussian")  # adaptive bisquare | fixed Gaussian
DELTA = 0.38197


def _dist(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    d2 = np.zeros((a.shape[0], b.shape[0]))
    for j in range(a.shape[1]):
        diff = a[:, j : j + 1] - b[None, :, j]
        d2 += diff * diff
    return np.sqrt(d2)


def kernel_weights(D: np.ndarray, bw: float, kernel: str, self_included: bool = True) -> np.ndarray:
    if kernel == "bisquare":
        k = int(round(bw))
        k = max(1, min(k, D.shape[1]))
        dk = np.partition(D, k - 1, axis=1)[:, k - 1] * 1.0000001
        z = D / np.where(dk > 0, dk, 1e-300)[:, None]
        W = (1.0 - z**2) ** 2
        W[D >= dk[:, None]] = 0.0
        return W
    if kernel == "gaussian":
        return np.exp(-0.5 * (D / bw) ** 2)
    raise LabError(f"Unknown GWR kernel '{kernel}'.")


def _chunks(n: int, k: int, budget: int = 8_000_000):
    step = max(1, budget // max(n * max(k, 1), 1))
    for s in range(0, n, step):
        yield s, min(n, s + step)


RCOND = 1e-12  # local systems with a reciprocal condition number below this count as singular


def _well_conditioned(M: np.ndarray) -> np.ndarray:
    """True for (k, k) slices whose smallest singular value exceeds RCOND x the largest.

    A categorical dummy with no sample inside a local window makes X'W_iX singular; LU inversion
    then returns finite but meaningless numbers, so such slices are flagged here.
    """
    with np.errstate(invalid="ignore"):
        sv = np.linalg.svd(M, compute_uv=False)
    return np.isfinite(sv).all(axis=1) & (sv[:, -1] > RCOND * sv[:, 0])


def _batched_inv(M: np.ndarray):
    """Inverse of each (k, k) slice; NaN slices where singular or ill-conditioned."""
    try:
        inv = np.linalg.inv(M)
        ok = np.all(np.isfinite(inv), axis=(1, 2)) & _well_conditioned(M)
        return inv, ok
    except np.linalg.LinAlgError:
        inv = np.full_like(M, np.nan)
        ok = np.zeros(M.shape[0], dtype=bool)
        for i in range(M.shape[0]):
            try:
                inv[i] = np.linalg.inv(M[i])
                ok[i] = np.all(np.isfinite(inv[i])) and bool(_well_conditioned(M[i : i + 1])[0])
            except np.linalg.LinAlgError:
                ok[i] = False
        return inv, ok


def gwr_pass(A, y, c, bw, kernel, full: bool = False):
    """One GWR fit at the training locations. Returns a dict (params, S, predy, ... when ``full``)."""
    n, k = A.shape
    params = np.full((n, k), np.nan)
    S = np.full(n, np.nan)
    if full:
        bse = np.full((n, k), np.nan)
        cond = np.full(n, np.nan)
    for s, e in _chunks(n, k):
        D = _dist(c[s:e], c)
        W = kernel_weights(D, bw, kernel)
        M = np.einsum("mn,nk,nl->mkl", W, A, A, optimize=True)
        inv, ok = _batched_inv(M)
        b = np.einsum("mn,nk,n->mk", W, A, y, optimize=True)
        beta = np.einsum("mkl,ml->mk", inv, b)
        xi = A[s:e]
        wii = W[np.arange(e - s), np.arange(s, e)]
        S[s:e] = np.where(ok, np.einsum("mk,mkl,ml->m", xi, inv, xi) * wii, np.nan)
        params[s:e] = np.where(ok[:, None], beta, np.nan)
        if full:
            M2 = np.einsum("mn,nk,nl->mkl", W * W, A, A, optimize=True)
            cct = np.einsum("mij,mjk,mkl->mil", inv, M2, inv)
            bse[s:e] = np.sqrt(np.maximum(np.einsum("mii->mi", cct), 0.0))
            ev = np.linalg.eigvalsh(M)
            with np.errstate(divide="ignore", invalid="ignore"):
                cond[s:e] = np.sqrt(ev[:, -1] / ev[:, 0])
    predy = np.einsum("nk,nk->n", A, params)
    resid = y - predy
    out = {"params": params, "S": S, "predy": predy, "resid": resid}
    if full:
        out.update(bse_unit=bse, cond=cond)
    return out


def gwr_score(A, y, c, bw, kernel, criterion="AICc") -> float:
    r = gwr_pass(A, y, c, bw, kernel)
    if not np.all(np.isfinite(r["S"])):
        return float("inf")
    n = A.shape[0]
    rss = float(r["resid"] @ r["resid"])
    trs = float(r["S"].sum())
    if criterion == "AICc":
        return aicc_gwr_form(rss, n, trs)
    if criterion == "CV":
        den = 1.0 - r["S"]
        if np.any(den <= 0):
            return float("inf")
        return float(np.mean((r["resid"] / den) ** 2))
    raise LabError(f"Unknown bandwidth criterion '{criterion}'.")


def golden_section(a, c, function, tol=1.0e-6, max_iter=200, int_score=False):
    """The golden-section search of PySAL mgwr (sel_bw.golden_section), with a score cache."""
    b = a + DELTA * abs(c - a)
    d = c - DELTA * abs(c - a)
    cache = {}
    diff = 1.0e9
    iters = 0
    opt_val, opt_score = b, np.inf
    trace = []
    while abs(diff) > tol and iters < max_iter:
        iters += 1
        if int_score:
            b = float(np.round(b))
            d = float(np.round(d))
        score_b = cache[b] if b in cache else cache.setdefault(b, function(b))
        score_d = cache[d] if d in cache else cache.setdefault(d, function(d))
        if score_b <= score_d:
            opt_val, opt_score = b, score_b
            c = d
            d = b
            b = a + DELTA * abs(c - a)
        else:
            opt_val, opt_score = d, score_d
            a = b
            b = d
            d = c - DELTA * abs(c - a)
        trace.append((opt_val, opt_score))
        diff = (
            score_b - score_d
            if np.isfinite(score_b - score_d)
            else (1.0 if score_b != score_d else 0.0)
        )
    return float(np.round(opt_val, 2)), float(opt_score), trace


def search_bounds(c, kernel, n_vars):
    n = c.shape[0]
    if kernel == "bisquare":
        return float(min(40 + 2 * n_vars, n)), float(n)
    sample = c if n <= 3000 else c[np.linspace(0, n - 1, 3000).astype(int)]
    D = _dist(sample, sample)
    off = D[~np.eye(D.shape[0], dtype=bool)]
    return float(off.min() / 2.0), float(off.max() * 2.0)


def select_bandwidth(A, y, c, kernel="bisquare", criterion="AICc"):
    a, b = search_bounds(c, kernel, A.shape[1])
    bw, score, trace = golden_section(
        a, b, lambda h: gwr_score(A, y, c, h, kernel, criterion), int_score=(kernel == "bisquare")
    )
    if kernel == "bisquare":
        bw = float(int(round(bw)))
    return bw, score, trace


class GWR:
    """Geographically weighted regression on X (one-hot categorical) with an intercept."""

    def __init__(
        self,
        kernel: str = "bisquare",
        bandwidth: float | None = None,
        criterion: str = "AICc",
        names=None,
        alpha: float = 0.05,
    ):
        if kernel not in KERNELS:
            raise LabError(f"Unknown GWR kernel '{kernel}'.")
        self.kernel = kernel
        self.bandwidth = bandwidth
        self.criterion = criterion
        self.names = names
        self.alpha = alpha

    def fit(self, X, y, xy, cat: dict | None = None, step=None):
        self.cat = dict(cat or {})
        A, self.labels, self.source = design(X, self.cat, True, self.names)
        y = np.asarray(y, dtype=float)
        xy = np.asarray(xy, dtype=float)
        n, k = A.shape
        if n > 20000:
            raise LabError("GWR is limited to 20 000 samples.")
        if n <= k + 2:
            raise LabError("GWR needs more samples than coefficients plus two.")
        self.origin = xy.min(axis=0)
        c = xy - self.origin
        if step is not None:
            step.check()
        if self.bandwidth is None:
            bw, _, self.trace = select_bandwidth(A, y, c, self.kernel, self.criterion)
        else:
            bw, self.trace = float(self.bandwidth), []
        if step is not None:
            step.check()
            step.set(80.0)
        self.bw = bw
        r = gwr_pass(A, y, c, bw, self.kernel, full=True)
        if not np.all(np.isfinite(r["params"])):
            raise LabError(
                "GWR failed at some locations (local design matrix singular); use a larger "
                "bandwidth or fewer covariates."
            )
        self.A, self.y, self.c = A, y, c
        self.params = r["params"]
        self.S = r["S"]
        self.tr_S = float(self.S.sum())
        self.predy = r["predy"]
        self.resid = r["resid"]
        self.rss = float(self.resid @ self.resid)
        self.n, self.k = n, k
        self.sigma2 = self.rss / (n - self.tr_S)
        self.bse = r["bse_unit"] * math.sqrt(self.sigma2)
        self.tvalues = self.params / np.where(self.bse > 0, self.bse, np.nan)
        self.cond = r["cond"]
        self.aicc = aicc_gwr_form(self.rss, n, self.tr_S)
        sst = float(((y - y.mean()) ** 2).sum())
        self.r2 = 1 - self.rss / sst if sst > 0 else float("nan")
        local_r2 = np.full(n, np.nan)
        for s, e in _chunks(n, k):
            W = kernel_weights(_dist(c[s:e], c), bw, self.kernel)
            ybar = (W @ y) / W.sum(axis=1)
            tss = (W * (y[None, :] - ybar[:, None]) ** 2).sum(axis=1)
            rssw = (W * (self.resid[None, :] ** 2)).sum(axis=1)
            local_r2[s:e] = 1 - rssw / np.where(tss > 0, tss, np.nan)
        self.local_r2 = local_r2
        self.adj_alpha = self.alpha * k / self.tr_S
        self.critical_t = t_ppf(1 - self.adj_alpha / 2.0, n - self.tr_S)
        return self

    def coefficients_at(self, xy_new) -> np.ndarray:
        c0 = np.asarray(xy_new, dtype=float) - self.origin
        out = np.full((c0.shape[0], self.k), np.nan)
        for s, e in _chunks(c0.shape[0], self.k):
            D = _dist(c0[s:e], self.c)
            W = kernel_weights(D, self.bw, self.kernel)
            M = np.einsum("mn,nk,nl->mkl", W, self.A, self.A, optimize=True)
            inv, ok = _batched_inv(M)
            b = np.einsum("mn,nk,n->mk", W, self.A, self.y, optimize=True)
            out[s:e] = np.where(ok[:, None], np.einsum("mkl,ml->mk", inv, b), np.nan)
        return out

    def predict(self, X, xy):
        A, _, _ = design(X, self.cat, True, self.names)
        return np.einsum("nk,nk->n", A, self.coefficients_at(xy))

    def linear_shap(self, X, xy):
        A, _, _ = design(X, self.cat, True, self.names)
        B = self.coefficients_at(xy)
        mean = self.A.mean(axis=0)
        contrib = B * (A - mean)
        p = int(self.source.max()) + 1
        out = np.zeros((A.shape[0], p))
        for col in range(1, A.shape[1]):
            out[:, self.source[col]] += contrib[:, col]
        base = np.einsum("nk,k->n", B, mean)
        return out, base


# ── MGWR ────────────────────────────────────────────────────────────────────
def _uni_pass(x, r, D, bw, kernel):
    W = kernel_weights(D, bw, kernel)
    num = W @ (x * r)
    den = W @ (x * x)
    beta = np.where(den > 0, num / np.where(den > 0, den, 1.0), np.nan)
    wii = np.diagonal(W) if W.shape[0] == W.shape[1] else np.ones(W.shape[0])
    S = wii * x * x / np.where(den > 0, den, np.nan)
    return beta, S, W, den


class MGWR:
    """Multiscale GWR on standardised X and y (coefficients are on the standardised scale)."""

    def __init__(
        self,
        kernel: str = "bisquare",
        names=None,
        tol: float = 1e-5,
        max_iter: int = 200,
        alpha: float = 0.05,
        inference_limit: int = 3000,
    ):
        self.kernel = kernel
        self.names = names
        self.tol = tol
        self.max_iter = max_iter
        self.alpha = alpha
        self.inference_limit = inference_limit

    def fit(self, X, y, xy, cat: dict | None = None, step=None):
        self.cat = dict(cat or {})
        A, self.labels, self.source = design(X, self.cat, True, self.names)
        y = np.asarray(y, dtype=float)
        n, k = A.shape
        if n > 10000:
            raise LabError("MGWR is limited to 10 000 samples (3 000 with standard errors).")
        self.x_mean = A[:, 1:].mean(axis=0)
        self.x_sd = A[:, 1:].std(axis=0)
        if np.any(self.x_sd == 0):
            raise LabError("A covariate is constant; MGWR needs varying covariates.")
        self.y_mean, self.y_sd = float(y.mean()), float(y.std())
        Z = A.copy()
        Z[:, 1:] = (A[:, 1:] - self.x_mean) / self.x_sd
        ys = (y - self.y_mean) / self.y_sd
        xy = np.asarray(xy, dtype=float)
        self.origin = xy.min(axis=0)
        c = xy - self.origin
        D = _dist(c, c)
        init_bw, _, _ = select_bandwidth(Z, ys, c, self.kernel, "AICc")
        self.init_bw = init_bw
        g = gwr_pass(Z, ys, c, init_bw, self.kernel)
        params = g["params"].copy()
        XB = Z * params
        err = ys - XB.sum(axis=1)
        a_lo, a_hi = search_bounds(c, self.kernel, 1)
        bws: list[Any] = [None] * k
        history: list[list] = [[] for _ in range(k)]
        frozen = [False] * k
        self.soc = []
        it = 0
        for it in range(1, self.max_iter + 1):
            new_XB = np.empty_like(XB)
            for j in range(k):
                x = Z[:, j]
                r = XB[:, j] + err
                if frozen[j]:
                    bw = bws[j]
                else:

                    def score(h, x=x, r=r):
                        beta, S, _W, _d = _uni_pass(x, r, D, h, self.kernel)
                        if not np.all(np.isfinite(S)):
                            return float("inf")
                        e = r - x * beta
                        return aicc_gwr_form(float(e @ e), n, float(S.sum()))

                    bw, _, _ = golden_section(
                        a_lo, a_hi, score, int_score=(self.kernel == "bisquare")
                    )
                    if self.kernel == "bisquare":
                        bw = float(int(round(bw)))
                beta, _S, _W, _d = _uni_pass(x, r, D, bw, self.kernel)
                params[:, j] = beta
                new_XB[:, j] = x * beta
                err = r - new_XB[:, j]
                bws[j] = bw
                history[j].append(bw)
                if len(history[j]) >= 5 and len(set(history[j][-5:])) == 1:
                    frozen[j] = True
            num = np.sum((new_XB - XB) ** 2) / n
            den = np.sum(np.sum(new_XB, axis=1) ** 2)
            soc = math.sqrt(num / den) if den > 0 else 0.0
            XB = new_XB
            self.soc.append(soc)
            if step is not None:
                step.check()
                step.set(min(90.0, 100.0 * it / 50.0))
            if soc < self.tol:
                break
        self.iterations = it
        self.converged = bool(self.soc) and self.soc[-1] < self.tol
        self.bws = bws
        self.params = params
        self.Z, self.ys, self.c = Z, ys, c
        self.partial = XB + err[:, None]  # final partial residual of every term
        self.predy_std = XB.sum(axis=1)
        self.resid_std = ys - self.predy_std
        self.n, self.k = n, k
        self.rss = float(self.resid_std @ self.resid_std)
        self.enp = None
        self.bse = None
        self.tr_S = None
        self.aicc = None
        if n <= self.inference_limit:
            self._operator(D, init_bw, step)
        return self

    def _operator(self, D, init_bw, step=None):
        n, k, Z = self.n, self.k, self.Z
        Aj = []
        for j in range(k):
            W = kernel_weights(D, self.bws[j], self.kernel)
            x = Z[:, j]
            den = W @ (x * x)
            Aj.append((x[:, None] * W * x[None, :]) / den[:, None])
        W0 = kernel_weights(D, init_bw, self.kernel)
        M = np.einsum("mn,nk,nl->mkl", W0, Z, Z, optimize=True)
        inv, _ok = _batched_inv(M)
        C = np.einsum("mkl,mn,nl->mkn", inv, W0, Z, optimize=True)  # (n, k, n)
        R = [Z[:, j][:, None] * C[:, j, :] for j in range(k)]
        eye = np.eye(n)
        total = sum(R)
        self.operator_iterations = 0
        for it in range(self.max_iter):
            delta = 0.0
            for j in range(k):
                new = Aj[j] @ (eye - (total - R[j]))
                delta = max(delta, float(np.max(np.abs(new - R[j]))))
                total += new - R[j]
                R[j] = new
            self.operator_iterations = it + 1
            if step is not None:
                step.check()
            # stop when no entry of any R_j moves by more than 1e-6 of the largest entry (SE to ~1e-6)
            if delta < 1e-6 * max(float(np.max(np.abs(total))), 1e-300):
                break
        self.enp = np.array([float(np.trace(Rj)) for Rj in R])
        self.tr_S = float(self.enp.sum())
        sigma2 = self.rss / (n - self.tr_S)
        self.sigma2 = sigma2
        bse = np.empty((n, k))
        for j in range(k):
            x = Z[:, j]
            with np.errstate(divide="ignore", invalid="ignore"):
                bse[:, j] = np.sqrt(np.sum((R[j] / x[:, None]) ** 2, axis=1) * sigma2)
        self.bse = bse
        self.tvalues = self.params / np.where(bse > 0, bse, np.nan)
        self.aicc = aicc_gwr_form(self.rss, n, self.tr_S)
        self.adj_alpha = self.alpha / np.maximum(
            self.enp, 1.0
        )  # xi_j = alpha / ENP_j, ENP_j floored at 1
        self.critical_t = np.array([t_ppf(1 - a / 2.0, n - self.tr_S) for a in self.adj_alpha])

    def _standardise(self, X):
        A, _, _ = design(X, self.cat, True, self.names)
        Z = A.copy()
        Z[:, 1:] = (A[:, 1:] - self.x_mean) / self.x_sd
        return Z

    def coefficients_at(self, xy_new) -> np.ndarray:
        c0 = np.asarray(xy_new, dtype=float) - self.origin
        out = np.empty((c0.shape[0], self.k))
        for s, e in _chunks(c0.shape[0], 1):
            D = _dist(c0[s:e], self.c)
            for j in range(self.k):
                x = self.Z[:, j]
                W = kernel_weights(D, self.bws[j], self.kernel)
                den = W @ (x * x)
                out[s:e, j] = np.where(
                    den > 0, (W @ (x * self.partial[:, j])) / np.where(den > 0, den, 1.0), np.nan
                )
        return out

    def predict(self, X, xy):
        Z = self._standardise(X)
        return self.y_mean + self.y_sd * np.einsum("nk,nk->n", Z, self.coefficients_at(xy))

    def linear_shap(self, X, xy):
        Z = self._standardise(X)
        B = self.coefficients_at(xy)
        mean = self.Z.mean(axis=0)
        contrib = self.y_sd * B * (Z - mean)
        p = int(self.source.max()) + 1
        out = np.zeros((Z.shape[0], p))
        for col in range(1, Z.shape[1]):
            out[:, self.source[col]] += contrib[:, col]
        base = self.y_mean + self.y_sd * np.einsum("nk,k->n", B, mean)
        return out, base
