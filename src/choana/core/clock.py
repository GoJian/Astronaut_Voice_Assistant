"""Clocks. The core never calls time.time() directly, so freshness is testable."""

from __future__ import annotations

import time


class SystemClock:
    def now(self) -> float:
        return time.time()


class VirtualClock:
    """Manually advanced clock, for tests, the simulator and text-UI demos."""

    def __init__(self, start: float | None = None):
        self._t = time.time() if start is None else float(start)

    def now(self) -> float:
        return self._t

    def advance(self, seconds: float) -> float:
        if seconds < 0:
            raise ValueError("time only moves forward")
        self._t += seconds
        return self._t
