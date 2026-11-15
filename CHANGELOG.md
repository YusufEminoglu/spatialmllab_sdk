# Changelog

All notable changes to this project will be documented in this file.

## [Unreleased]

## [0.1.0] - 2026-11-16
### Added
- First release: the analytical core of the QGIS plugin 02SpatialML 0.1.0 without QGIS.
- Sample table from arrays (`from_arrays`): missing rows dropped and counted, categorical
  covariates as level codes, regression or classification target.
- Variogram (Matheron estimator, spherical and exponential fit by Cressie weighted least squares)
  and its practical range as the default block size and buffer radius.
- Validation designs: random k-fold, square and hexagonal blocks, k-means++ coordinate clusters,
  buffered leave-one-out and kNNDM (Ward linkage with SciPy or an exact NumPy fallback), fold
  polygons and cluster hulls.
- Nearest-neighbour distance diagnostics (G_j, G_ij, G*_j) and the Wasserstein distance per design.
- Models on shared folds: OLS, random forest with quantile regression forest intervals, gradient
  boosting with split-conformal intervals, GWR and MGWR; optional scikit-learn tree engine;
  nested tuning; regression and classification metrics, residual Moran's I, interval coverage.
- Explanations: permutation importance on held-out folds, exact TreeSHAP, linear SHAP, PDP with
  ICE, ALE.
- Dissimilarity index and area of applicability; prediction on rows and on in-memory covariate
  grids with intervals, DI and AOA mask.
- `run_study` for the whole workflow, optional shapely / geopandas adapters, a command line
  (`spatialmllab demo|variogram|folds|nnd|cv|study`) and the plugin's demo landscape.
- Tests reproduce the plugin's reference fixtures (sample table hash, fold vectors, GWR
  coefficients and AICc, OLS cross-validation metrics, variogram, Wasserstein distances) and its
  parity checks with GeoStats Lab and spatialcv.
