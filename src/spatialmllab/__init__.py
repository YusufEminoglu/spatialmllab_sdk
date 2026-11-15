"""spatialmllab: spatial machine learning for predictive mapping, in NumPy.

Spatial cross-validation designs (random k-fold, square and hexagonal blocks, coordinate
clusters, buffered leave-one-out, kNNDM) with nearest-neighbour distance diagnostics and the
Wasserstein distance; OLS, random forest with quantile regression forest intervals, gradient
boosting with split-conformal intervals, GWR and MGWR on the same folds with nested tuning;
permutation importance, exact TreeSHAP, PDP / ICE and ALE; dissimilarity index and area of
applicability. The analytical core of the QGIS plugin 02SpatialML; coordinates in projected
metres. SciPy and scikit-learn are used when installed.
"""

from . import formulas
from ._version import __version__
from .aoa import AOAModel, train_di
from .demo import DemoLandscape, demo_landscape
from .errors import Cancelled, SpatialMLError
from .explain import (
    EffectCurve,
    ImportanceResult,
    ShapResult,
    ale,
    linear_shap,
    pdp_ice,
    permutation_importance,
    tree_shap,
    tree_shap_base,
)
from .folds import (
    LABELS,
    SCHEMES,
    FoldSet,
    convex_hull,
    fold_polygons,
    inner_design,
    make_folds,
    wasserstein,
)
from .gwr import GWR, MGWR
from .linear import OLS, vif
from .models import MODELS, Model, make
from .nnd import cv_nnd, ecdf, g_functions, prediction_nnd, sample_nnd
from .predict import aoa_share, entropy, predict_grid, predict_rows
from .study import StudyResult, explore, optimism_gap, run_study, suggested_size
from .table import SampleTable, detect_task, from_arrays, table_hash
from .validate import CVResult, ModelScore, cross_validate, metrics, moran_i, tune
from .variogram import VariogramFit
from .variogram import fit as fit_variogram

__all__ = [
    "AOAModel",
    "CVResult",
    "Cancelled",
    "DemoLandscape",
    "EffectCurve",
    "FoldSet",
    "GWR",
    "ImportanceResult",
    "LABELS",
    "MGWR",
    "MODELS",
    "Model",
    "ModelScore",
    "OLS",
    "SCHEMES",
    "SampleTable",
    "ShapResult",
    "SpatialMLError",
    "StudyResult",
    "VariogramFit",
    "__version__",
    "ale",
    "aoa_share",
    "convex_hull",
    "cross_validate",
    "cv_nnd",
    "demo_landscape",
    "detect_task",
    "ecdf",
    "entropy",
    "explore",
    "fit_variogram",
    "fold_polygons",
    "formulas",
    "from_arrays",
    "g_functions",
    "inner_design",
    "linear_shap",
    "make",
    "make_folds",
    "metrics",
    "moran_i",
    "optimism_gap",
    "pdp_ice",
    "permutation_importance",
    "predict_grid",
    "predict_rows",
    "prediction_nnd",
    "run_study",
    "sample_nnd",
    "suggested_size",
    "table_hash",
    "train_di",
    "tree_shap",
    "tree_shap_base",
    "tune",
    "vif",
    "wasserstein",
]
