# SPDX-License-Identifier: GPL-2.0-or-later
# Copyright (C) 2026 Yusuf Eminoğlu (Geophilo)
"""Exceptions raised by spatialmllab.

A :class:`SpatialMLError` carries a message meant for the user (bad input, a design that cannot be
built); any other exception is a bug.
"""

from __future__ import annotations


class SpatialMLError(Exception):
    """A user-readable problem with the input or the run."""

    def __init__(self, message: str):
        super().__init__(message)
        self.message = message

    def __str__(self) -> str:
        return self.message


class Cancelled(SpatialMLError):
    """The run was cancelled through the feedback object."""

    def __init__(self, message: str = "The run was cancelled."):
        super().__init__(message)


# Names used inside the modules ported from the QGIS plugin 02SpatialML.
LabError = SpatialMLError
LabCancelled = Cancelled
