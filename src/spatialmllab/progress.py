# SPDX-License-Identifier: GPL-2.0-or-later
# Copyright (C) 2026 Yusuf Eminoğlu (Geophilo)
"""Progress and cancel plumbing over a feedback object, which may be None.

A feedback object may define ``setProgress(pct)``, ``isCanceled()`` and ``pushInfo(message)``;
any of them can be missing.

``Step`` maps a sub-step onto a slice of the parent progress, so nested core functions report one
monotonic 0-100 bar, and ``check()`` raises LabCancelled when the user pressed Cancel.
"""

from __future__ import annotations

import contextlib

from .errors import LabCancelled


class Step:
    """Maps a sub-step's 0-100 progress onto [start, end] of the parent feedback."""

    def __init__(self, feedback=None, start: float = 0.0, end: float = 100.0):
        self.feedback = feedback
        self.start = float(start)
        self.end = float(end)

    def sub(self, a: float, b: float) -> "Step":
        span = self.end - self.start
        return Step(self.feedback, self.start + span * a / 100.0, self.start + span * b / 100.0)

    def set(self, pct: float) -> None:
        if self.feedback is None:
            return
        with contextlib.suppress(AttributeError):
            self.feedback.setProgress(
                self.start + (self.end - self.start) * max(0.0, min(100.0, pct)) / 100.0
            )

    def check(self) -> None:
        fb = self.feedback
        if fb is not None and hasattr(fb, "isCanceled") and fb.isCanceled():
            raise LabCancelled()

    def tick(self, i: int, n: int, every: int = 200) -> None:
        if n and (i % every == 0):
            self.check()
            self.set(100.0 * i / n)

    def info(self, message: str) -> None:
        if self.feedback is not None and hasattr(self.feedback, "pushInfo"):
            self.feedback.pushInfo(message)


def as_step(feedback) -> Step:
    return feedback if isinstance(feedback, Step) else Step(feedback)
