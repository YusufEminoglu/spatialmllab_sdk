# SPDX-License-Identifier: GPL-2.0-or-later
# Copyright (C) 2026 Yusuf Eminoğlu (Geophilo)
"""The sample table: target, covariates and coordinates of every usable sample.

:func:`from_arrays` builds a :class:`SampleTable` from plain arrays. Rows with a missing target
or a NaN covariate are dropped and counted per reason. Categorical covariates are stored as
integer codes 0..L-1 of their sorted levels (numbers or strings); the linear models expand them
to one-hot columns. A classification target is stored as codes 0..C-1 of its sorted class labels
(numbers before strings), ``classes`` keeps the labels. Coordinates are metres in a projected CRS.

The same rules are used by the QGIS plugin 02SpatialML after it has read the covariates from the
attribute table and the raster stack.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, field

import numpy as np

from .errors import LabError

MAX_CLASSES = 30
MAX_COVARIATES = 200


@dataclass
class SampleTable:
    X: np.ndarray
    y: np.ndarray
    xy: np.ndarray
    names: list
    categorical: list
    classes: list | None
    fids: np.ndarray
    dropped: dict
    sha256: str = ""
    task: str = "regression"
    target: str = ""
    cat_levels: dict = field(default_factory=dict)  # covariate -> sorted raw level values
    crs_wkt: str = ""
    crs_authid: str = ""
    sources: dict = field(default_factory=dict)  # covariate -> "raster" | "field" | "array"
    log: list = field(default_factory=list)

    def __post_init__(self):
        if not self.sha256:
            self.sha256 = table_hash(self.X, self.y, self.xy)

    @property
    def n(self) -> int:
        return int(self.y.size)

    @property
    def p(self) -> int:
        return int(self.X.shape[1])

    @property
    def cat_map(self) -> dict:
        return {
            self.names.index(c): len(self.cat_levels.get(c, []))
            for c in self.categorical
            if c in self.names
        }

    def schema(self) -> dict:
        return {
            "cat": self.cat_map,
            "n_classes": len(self.classes) if self.classes else None,
            "names": list(self.names),
        }

    def subset(self, rows) -> SampleTable:
        rows = np.asarray(rows)
        return SampleTable(
            self.X[rows],
            self.y[rows],
            self.xy[rows],
            list(self.names),
            list(self.categorical),
            self.classes,
            self.fids[rows],
            {},
            "",
            self.task,
            self.target,
            dict(self.cat_levels),
            self.crs_wkt,
            self.crs_authid,
            dict(self.sources),
        )

    def encode(self, raw) -> np.ndarray:
        """Raw covariate values (floats) -> model columns: categorical values to codes,
        unseen levels to -1, NaN kept (nodata)."""
        out = np.array(raw, dtype=float, copy=True)
        if out.ndim == 1:
            out = out[None, :]
        for c in self.categorical:
            j = self.names.index(c)
            levels = np.asarray(self.cat_levels[c], dtype=float)
            col = out[:, j]
            ok = np.isfinite(col)
            idx = np.searchsorted(levels, col[ok])
            idx_c = np.clip(idx, 0, max(levels.size - 1, 0))
            hit = levels.size > 0
            code = np.where(hit & (levels[idx_c] == col[ok]), idx_c, -1).astype(float)
            col[ok] = code
            out[:, j] = col
        return out

    def decode_classes(self, codes) -> list:
        """Class labels for integer class codes (classification)."""
        if not self.classes:
            raise LabError("The table holds a regression target.")
        return [self.classes[int(c)] if int(c) >= 0 else None for c in np.asarray(codes)]

    def to_npz(self, path: str) -> str:
        np.savez(path, X=self.X, y=self.y, xy=self.xy, fids=self.fids)
        return path


def table_hash(X, y, xy) -> str:
    """SHA-256 of the float64 bytes of X, y and xy (the run identity used by the plugin)."""
    h = hashlib.sha256()
    for a in (X, y, xy):
        h.update(np.ascontiguousarray(np.asarray(a, dtype=float)).tobytes())
    return h.hexdigest()


def _is_null(v) -> bool:
    if v is None:
        return True
    if isinstance(v, (float, np.floating)) and not math.isfinite(float(v)):
        return True
    return isinstance(v, str) and v == ""


def _num_key(s: str):
    try:
        return (0, float(s))
    except ValueError:
        return (1, 0.0)


def _is_numeric(values) -> bool:
    for v in values:
        if isinstance(v, (bool, np.bool_)):
            return False
        if not isinstance(v, (int, float, np.integer, np.floating)):
            return False
    return True


def detect_task(values, field_is_numeric: bool | None = None) -> str:
    """classification for text targets and for integer targets with at most 10 distinct values."""
    vals = [v for v in values if not _is_null(v)]
    if field_is_numeric is None:
        field_is_numeric = _is_numeric(vals)
    if not field_is_numeric:
        return "classification"
    if not vals:
        return "regression"
    uniq = {float(v) for v in vals}
    if all(float(v).is_integer() for v in uniq) and len(uniq) <= 10:
        return "classification"
    return "regression"


def _levels(values):
    """Sorted levels of a column: numbers ascending, then strings."""
    if _is_numeric(values):
        return sorted({float(v) for v in values}), True
    return sorted({str(v) for v in values}, key=lambda s: (_num_key(s), s)), False


def from_arrays(
    X,
    y,
    xy,
    names=None,
    categorical=(),
    task: str = "auto",
    fids=None,
    target: str = "target",
    crs_wkt: str = "",
    crs_authid: str = "",
) -> SampleTable:
    """A :class:`SampleTable` from covariates ``X`` (n, p), target ``y`` (n,) and coordinates ``xy`` (n, 2).

    ``X`` may be a 2-D numeric array or a mapping ``{name: column}`` (columns of strings allowed for
    categorical covariates). ``categorical`` names the covariates to encode as levels; a column
    holding strings is always categorical. ``task`` is ``"regression"``, ``"classification"`` or
    ``"auto"`` (text targets and integer targets with at most 10 distinct values are classes).
    ``fids`` are sample ids (default 0..n-1).
    """
    if isinstance(X, dict):
        names = list(X) if names is None else list(names)
        cols_raw = [list(np.asarray(X[nm]).tolist()) for nm in names]
    else:
        A = np.asarray(X)
        if A.ndim == 1:
            A = A[:, None]
        if A.ndim != 2:
            raise LabError("X must be a 2-D array (samples x covariates).")
        names = [f"x{j + 1}" for j in range(A.shape[1])] if names is None else list(names)
        if len(names) != A.shape[1]:
            raise LabError("The number of names does not match the columns of X.")
        cols_raw = [list(A[:, j].tolist()) for j in range(A.shape[1])]
    if len(set(names)) != len(names):
        raise LabError("Covariate names must be unique.")
    unknown = [c for c in categorical if c not in names]
    if unknown:
        raise LabError(f"Categorical covariate(s) not among the names: {', '.join(unknown)}.")
    if len(names) > MAX_COVARIATES:
        raise LabError(f"At most {MAX_COVARIATES} covariates are supported.")
    yv = list(np.asarray(y, dtype=object).tolist())
    P = np.asarray(xy, dtype=float)
    n = len(yv)
    if P.shape != (n, 2) or any(len(c) != n for c in cols_raw):
        raise LabError("X, y and xy must have the same number of rows (xy with two columns).")
    ids = np.arange(n, dtype=np.int64) if fids is None else np.asarray(fids, dtype=np.int64)
    dropped = {"null target": 0, "null covariate": 0, "no coordinates": 0}
    keep = []
    for i in range(n):
        if _is_null(yv[i]):
            dropped["null target"] += 1
        elif any(_is_null(c[i]) for c in cols_raw):
            dropped["null covariate"] += 1
        elif not np.all(np.isfinite(P[i])):
            dropped["no coordinates"] += 1
        else:
            keep.append(i)
    if not keep:
        raise LabError("No usable sample is left after dropping missing targets and covariates.")
    cat_set = set(categorical)
    cols, cat_levels = [], {}
    for nm, raw in zip(names, cols_raw):
        vals = [raw[i] for i in keep]
        numeric = _is_numeric(vals)
        if nm in cat_set or not numeric:
            levels, is_num = _levels(vals)
            lut = {lv: c for c, lv in enumerate(levels)}
            cols.append(np.array([lut[float(v) if is_num else str(v)] for v in vals], dtype=float))
            cat_levels[nm] = levels
            cat_set.add(nm)
        else:
            cols.append(np.array([float(v) for v in vals]))
    Xo = np.column_stack(cols)
    tvals = [yv[i] for i in keep]
    numeric_target = _is_numeric(tvals)
    if task == "auto":
        task = detect_task(tvals, numeric_target)
    if task == "classification":
        keys = sorted({_label(v) for v in tvals}, key=lambda s: (_num_key(s), s))
        lut = {k: c for c, k in enumerate(keys)}
        yo = np.array([lut[_label(v)] for v in tvals], dtype=float)
        classes: list | None = keys
        if len(keys) < 2:
            raise LabError("Classification needs at least two classes in the target.")
        if len(keys) > MAX_CLASSES:
            raise LabError(
                f"The target has {len(keys)} classes; at most {MAX_CLASSES} are supported."
            )
    elif task == "regression":
        if not numeric_target:
            raise LabError("Regression needs a numeric target.")
        yo = np.array([float(v) for v in tvals])
        classes = None
    else:
        raise LabError(f"Unknown task '{task}'.")
    return SampleTable(
        X=Xo,
        y=yo,
        xy=P[keep],
        names=list(names),
        categorical=[c for c in names if c in cat_set],
        classes=classes,
        fids=ids[keep],
        dropped={k: v for k, v in dropped.items() if v},
        task=task,
        target=target,
        cat_levels=cat_levels,
        crs_wkt=crs_wkt,
        crs_authid=crs_authid,
        sources=dict.fromkeys(names, "array"),
    )


def _label(v) -> str:
    """Class label as text; integral floats lose their '.0' (1.0 -> '1')."""
    if isinstance(v, (float, np.floating)) and float(v).is_integer():
        return str(int(v))
    return str(v)
