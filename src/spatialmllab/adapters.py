# SPDX-License-Identifier: GPL-2.0-or-later
# Copyright (C) 2026 Yusuf Eminoğlu (Geophilo)
"""Optional adapters for shapely and geopandas (``pip install spatialmllab[geo]``).

The core takes NumPy arrays. These helpers turn geometries into coordinates and fold areas
into polygons; they import shapely / geopandas only when called.
"""

from __future__ import annotations

import numpy as np

from .errors import LabError
from .folds import FoldSet, fold_polygons
from .table import SampleTable, from_arrays


def _require(pkg: str):
    import importlib

    try:
        return importlib.import_module(pkg)
    except ImportError as exc:
        raise LabError(f"This function needs {pkg}: pip install spatialmllab[geo]") from exc


def xy_from_geometries(geoms) -> np.ndarray:
    """(n, 2) coordinates of shapely geometries: the point itself, else the centroid."""
    out = np.full((len(geoms), 2), np.nan)
    for i, g in enumerate(geoms):
        if g is None or g.is_empty:
            continue
        p = g if g.geom_type == "Point" else g.centroid
        out[i] = (p.x, p.y)
    return out


def table_from_geodataframe(
    gdf, target: str, covariates, categorical=(), task: str = "auto", id_column: str | None = None
) -> SampleTable:
    """A sample table from a GeoDataFrame of points or polygons (polygons give their centroid).

    The GeoDataFrame must be in a projected CRS in metres; reproject first with ``to_crs``.
    """
    crs = getattr(gdf, "crs", None)
    if crs is not None and not crs.is_projected:
        raise LabError(
            "The samples are in a geographic CRS; reproject to a projected CRS in metres."
        )
    missing = [c for c in [target, *covariates] if c not in gdf.columns]
    if missing:
        raise LabError(f"Column(s) not found: {', '.join(missing)}.")
    X = {c: gdf[c].to_numpy() for c in covariates}
    fids = gdf[id_column].to_numpy() if id_column else np.arange(len(gdf))
    return from_arrays(
        X,
        gdf[target].to_numpy(),
        xy_from_geometries(list(gdf.geometry)),
        categorical=categorical,
        task=task,
        fids=fids,
        target=target,
        crs_wkt=crs.to_wkt() if crs is not None else "",
        crs_authid=crs.to_string() if crs is not None else "",
    )


def fold_shapes(foldset: FoldSet) -> list:
    """Fold areas as ``[(fold, shapely Polygon), ...]`` (blocks or cluster hulls)."""
    shapely_geometry = _require("shapely.geometry")
    out = []
    for f, ring in fold_polygons(foldset):
        poly = shapely_geometry.Polygon(ring)
        if poly.area == 0:
            poly = shapely_geometry.MultiPoint(ring).buffer(1.0, 4)
        out.append((f, poly))
    return out


def folds_to_geodataframe(foldset: FoldSet, crs=None):
    """A GeoDataFrame with columns ``block``, ``fold`` and the fold polygons."""
    gpd = _require("geopandas")
    shapes = fold_shapes(foldset)
    return gpd.GeoDataFrame(
        {"block": list(range(len(shapes))), "fold": [f for f, _ in shapes]},
        geometry=[g for _, g in shapes],
        crs=crs,
    )


def samples_to_geodataframe(table: SampleTable, columns: dict | None = None, crs=None):
    """Sample points with fid, target and extra per-sample columns (fold ids, CV predictions)."""
    gpd = _require("geopandas")
    shapely_geometry = _require("shapely.geometry")
    data = {"fid": table.fids, table.target or "target": table.y}
    for k, v in (columns or {}).items():
        data[k] = np.asarray(v)
    geoms = [shapely_geometry.Point(float(x), float(y)) for x, y in table.xy]
    return gpd.GeoDataFrame(data, geometry=geoms, crs=crs or (table.crs_wkt or None))
