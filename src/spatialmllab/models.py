# SPDX-License-Identifier: GPL-2.0-or-later
# Copyright (C) 2026 Yusuf Eminoğlu (Geophilo)
"""Model registry and one uniform fit / predict interface over the five engines.

``make(key, task, params, engine, seed)`` returns a :class:`Model`; every model has
``fit(X, y, xy=None, schema=None)``, ``predict(X, xy=None)``, ``predict_proba`` (classification)
and ``predict_interval(X, xy=None, level=0.9)``. ``X`` holds one column per covariate with integer
codes for categorical covariates (-1 = level unseen in training); the linear models expand them
to one-hot columns themselves. ``schema`` = {"cat": {column: n_levels}, "n_classes": C,
"names": [...], "design": (scheme, size)}.

Intervals: OLS analytic, RF quantile regression forest, GBM / GWR / MGWR split-conformal on
spatial-CV absolute residuals (``set_conformal(residuals)``; q is the ceil((n + 1)(1 - alpha))-th
smallest |r|, Lei et al. 2018).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .errors import LabError


@dataclass(frozen=True)
class ModelSpec:
    key: str
    label: str
    tasks: tuple
    defaults: dict
    grid: dict
    reference: str
    interval: str  # "qrf" | "conformal" | "analytic" | "none"
    explain: str  # "shap" | "coefficients"
    tune_fixed: dict = field(default_factory=dict)  # overrides while tuning (cheaper inner fits)
    formula: str = ""  # LaTeX, shared with the report and the manual


MODELS: dict[str, ModelSpec] = {
    "ols": ModelSpec(
        "ols",
        "OLS baseline",
        ("regression",),
        {},
        {},
        "Ordinary least squares (baseline)",
        "analytic",
        "coefficients",
        formula=r"\hat{\beta} = (X^\top X)^{-1} X^\top y",
    ),
    "rf": ModelSpec(
        "rf",
        "Random forest",
        ("regression", "classification"),
        {"n_trees": 300, "mtry": None, "min_leaf": None},
        {"mtry": ["sqrt", "third", "half"], "min_leaf": [1, 5, 10]},
        "Breiman 2001; Meinshausen 2006",
        "qrf",
        "shap",
        {"n_trees": 100},
        formula=r"\hat{f}(x) = \frac{1}{T}\sum_{t=1}^{T} f_t(x)",
    ),
    "gbm": ModelSpec(
        "gbm",
        "Gradient boosting",
        ("regression", "classification"),
        {
            "learning_rate": 0.05,
            "max_depth": 4,
            "subsample": 0.8,
            "lam": 1.0,
            "min_leaf": 5,
            "n_estimators": 500,
        },
        {"max_depth": [2, 4, 6], "learning_rate": [0.03, 0.1]},
        "Friedman 2001; Friedman 2002",
        "conformal",
        "shap",
        {"n_estimators": 300},
        formula=r"F_m(x) = F_{m-1}(x) + \nu \sum_{l} \gamma_{lm} \mathbf{1}[x \in R_{lm}],\quad "
        r"\gamma = \frac{\sum g_i}{\sum h_i + \lambda}",
    ),
    "gwr": ModelSpec(
        "gwr",
        "GWR",
        ("regression",),
        {"kernel": "bisquare", "criterion": "AICc"},
        {"kernel": ["bisquare", "gaussian"]},
        "Brunsdon, Fotheringham & Charlton 1996",
        "conformal",
        "coefficients",
        formula=r"\hat{\beta}(u_i) = (X^\top W_i X)^{-1} X^\top W_i y",
    ),
    "mgwr": ModelSpec(
        "mgwr",
        "MGWR",
        ("regression",),
        {"kernel": "bisquare"},
        {},
        "Fotheringham, Yang & Kang 2017; Oshan et al. 2019",
        "conformal",
        "coefficients",
        formula=r"y_i = \sum_{j} \beta_{b_j j}(u_i)\, x_{ij} + \varepsilon_i",
    ),
}

FACTORIES: dict = {}


def register(spec: ModelSpec, factory) -> None:
    """Add a model (tests register an instrumented one). ``factory(task, params, engine, seed)``."""
    MODELS[spec.key] = spec
    FACTORIES[spec.key] = factory


def conformal_quantile(abs_res, level: float) -> float:
    r = np.sort(np.asarray(abs_res, dtype=float)[np.isfinite(abs_res)])
    n = r.size
    if n == 0:
        return float("nan")
    q = math.ceil((n + 1) * level - 1e-9)  # guard: (9 + 1) * 0.9 is 9.000000000000002 in binary
    # q > n: the split-conformal interval is the whole real line (Lei et al. 2018); it is reported as
    # missing (NULL / nodata), never as an infinite value.
    return float(r[q - 1]) if q <= n else float("nan")


class Model:
    """Uniform wrapper. Subclasses implement ``_fit`` and ``_predict``."""

    is_tree = False
    is_local = False

    def __init__(self, key: str, task: str, params: dict, engine: str = "native", seed: int = 42):
        self.key = key
        self.task = task
        self.params = dict(params)
        self.engine = engine
        self.seed = int(seed)
        self.cv_abs_residuals: np.ndarray | None = None
        self.schema: dict = {}

    @property
    def spec(self) -> ModelSpec:
        return MODELS[self.key]

    def fit(self, X, y, xy=None, schema=None):
        """``schema["step"]`` (optional) is a progress.Step for progress and cancel inside long fits; it is
        used during the fit only and never stored on the model."""
        sch = dict(schema or {})
        self._step = sch.pop("step", None)
        self.schema = sch
        X = np.asarray(X, dtype=float)
        if X.ndim != 2 or X.shape[0] != len(y):
            raise LabError("Covariate matrix and target do not match.")
        self.p = X.shape[1]
        try:
            self._fit(X, np.asarray(y), None if xy is None else np.asarray(xy, dtype=float))
        finally:
            self._step = None
        return self

    def set_conformal(self, residuals) -> None:
        self.cv_abs_residuals = np.abs(np.asarray(residuals, dtype=float))

    def predict_proba(self, X, xy=None):
        raise LabError(f"{self.spec.label} gives no class probabilities.")

    def predict_interval(self, X, xy=None, level: float = 0.9):
        if self.task != "regression":
            return None, None
        if self.spec.interval == "conformal":
            if self.cv_abs_residuals is None:
                return None, None
            q = conformal_quantile(self.cv_abs_residuals, level)
            yhat = self.predict(X, xy)
            return yhat - q, yhat + q
        return self._interval(np.asarray(X, dtype=float), xy, level)

    def _interval(self, X, xy, level):
        return None, None

    def _fit(self, X, y, xy):
        raise NotImplementedError

    def predict(self, X, xy=None):
        raise NotImplementedError


def _mtry(value, p, task):
    if value in (None, "default"):
        return None
    if value == "sqrt":
        return max(1, math.ceil(math.sqrt(p)))
    if value == "third":
        return max(1, math.ceil(p / 3.0))
    if value == "half":
        return max(1, math.ceil(p / 2.0))
    return int(value)


class OLSModel(Model):
    def _fit(self, X, y, xy):
        if self.task != "regression":
            raise LabError("OLS supports regression only.")
        from .linear import OLS

        self.engine_obj = OLS(self.schema.get("names")).fit(
            X, y.astype(float), self.schema.get("cat")
        )

    def predict(self, X, xy=None):
        return self.engine_obj.predict(np.asarray(X, dtype=float))

    def _interval(self, X, xy, level):
        return self.engine_obj.predict_interval(X, level)

    def linear_shap(self, X, xy=None):
        return self.engine_obj.linear_shap(np.asarray(X, dtype=float))


class RFModel(Model):
    is_tree = True

    def _fit(self, X, y, xy):
        from .forest import RandomForest

        p = X.shape[1]
        self.engine_obj = RandomForest(
            self.task,
            n_trees=int(self.params.get("n_trees", 300)),
            mtry=_mtry(self.params.get("mtry"), p, self.task),
            min_leaf=self.params.get("min_leaf"),
            seed=self.seed,
            engine=self.engine,
        )
        self.engine_obj.fit(
            X, y, self.schema.get("cat"), self.schema.get("n_classes"), step=self._step
        )

    def predict(self, X, xy=None):
        return self.engine_obj.predict(np.asarray(X, dtype=float))

    def predict_proba(self, X, xy=None):
        return self.engine_obj.predict_proba(np.asarray(X, dtype=float))

    def _interval(self, X, xy, level):
        return self.engine_obj.predict_interval(X, level)

    def tree_ensemble(self):
        """(trees, weight per tree, base offset) for TreeSHAP."""
        T = len(self.engine_obj.trees)
        return self.engine_obj.trees, 1.0 / T, 0.0


class GBMModel(Model):
    is_tree = True

    def _fit(self, X, y, xy):
        from .boosting import GradientBoosting

        p = dict(self.params)
        self.engine_obj = GradientBoosting(
            self.task,
            learning_rate=float(p.get("learning_rate", 0.05)),
            max_depth=int(p.get("max_depth", 4)),
            subsample=float(p.get("subsample", 0.8)),
            lam=float(p.get("lam", 1.0)),
            min_leaf=int(p.get("min_leaf", 5)),
            n_estimators=int(p.get("n_estimators", 500)),
            seed=self.seed,
            engine=self.engine,
            design=self.schema.get("design"),
        )
        self.engine_obj.fit(
            X, y, xy, self.schema.get("cat"), self.schema.get("n_classes"), step=self._step
        )
        self.params["n_rounds"] = self.engine_obj.n_rounds

    def predict(self, X, xy=None):
        return self.engine_obj.predict(np.asarray(X, dtype=float))

    def predict_proba(self, X, xy=None):
        return self.engine_obj.predict_proba(np.asarray(X, dtype=float))

    def tree_ensemble(self):
        return self.engine_obj.trees, 1.0, self.engine_obj.f0


class GWRModel(Model):
    is_local = True

    def _fit(self, X, y, xy):
        if self.task != "regression":
            raise LabError("GWR supports regression only.")
        if xy is None:
            raise LabError("GWR needs sample coordinates.")
        from .gwr import GWR

        self.engine_obj = GWR(
            kernel=self.params.get("kernel", "bisquare"),
            bandwidth=self.params.get("bandwidth"),
            criterion=self.params.get("criterion", "AICc"),
            names=self.schema.get("names"),
        )
        self.engine_obj.fit(X, y.astype(float), xy, self.schema.get("cat"), step=self._step)
        self.params["bandwidth_selected"] = self.engine_obj.bw

    def predict(self, X, xy=None):
        if xy is None:
            raise LabError("GWR prediction needs coordinates.")
        return self.engine_obj.predict(np.asarray(X, dtype=float), xy)

    def linear_shap(self, X, xy=None):
        return self.engine_obj.linear_shap(np.asarray(X, dtype=float), xy)


class MGWRModel(Model):
    is_local = True

    def _fit(self, X, y, xy):
        if self.task != "regression":
            raise LabError("MGWR supports regression only.")
        if xy is None:
            raise LabError("MGWR needs sample coordinates.")
        from .gwr import MGWR

        limit = (
            3000 if self.params.get("inference", False) else 0
        )  # operator only when asked (refit)
        self.engine_obj = MGWR(
            kernel=self.params.get("kernel", "bisquare"),
            names=self.schema.get("names"),
            inference_limit=limit,
        )
        self.engine_obj.fit(X, y.astype(float), xy, self.schema.get("cat"), step=self._step)
        self.params["bandwidths"] = list(self.engine_obj.bws)

    def predict(self, X, xy=None):
        if xy is None:
            raise LabError("MGWR prediction needs coordinates.")
        return self.engine_obj.predict(np.asarray(X, dtype=float), xy)

    def linear_shap(self, X, xy=None):
        return self.engine_obj.linear_shap(np.asarray(X, dtype=float), xy)


FACTORIES.update(
    {
        "ols": lambda task, params, engine, seed: OLSModel("ols", task, params, engine, seed),
        "rf": lambda task, params, engine, seed: RFModel("rf", task, params, engine, seed),
        "gbm": lambda task, params, engine, seed: GBMModel("gbm", task, params, engine, seed),
        "gwr": lambda task, params, engine, seed: GWRModel("gwr", task, params, engine, seed),
        "mgwr": lambda task, params, engine, seed: MGWRModel("mgwr", task, params, engine, seed),
    }
)


def supports(key: str, task: str) -> bool:
    return key in MODELS and task in MODELS[key].tasks


def make(
    key: str, task: str, params: dict | None = None, engine: str = "native", seed: int = 42
) -> Model:
    if key not in MODELS or key not in FACTORIES:
        raise LabError(f"Unknown model '{key}'.")
    spec = MODELS[key]
    if task not in spec.tasks:
        raise LabError(f"{spec.label} does not support {task}.")
    if engine == "sklearn" and key in ("rf", "gbm"):
        from . import optional

        if not optional.has("sklearn"):
            raise LabError("The scikit-learn engine was chosen but scikit-learn is not installed.")
    merged = dict(spec.defaults)
    merged.update(params or {})
    return FACTORIES[key](task, merged, engine if key in ("rf", "gbm") else "native", seed)
