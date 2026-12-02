"""Rolling FPS over the whole pipeline (decode -> inference -> logic -> encode)."""

from __future__ import annotations

import time
from collections import deque


class FpsMeter:
    def __init__(self, window: int = 30) -> None:
        self._stamps: deque[float] = deque(maxlen=window)

    def tick(self) -> float | None:
        """Call once per finished frame. Returns FPS over the last `window` frames."""
        self._stamps.append(time.perf_counter())
        if len(self._stamps) < 2:
            return None
        span = self._stamps[-1] - self._stamps[0]
        return (len(self._stamps) - 1) / span if span > 0 else None


class Pacer:
    """Real-time pacing: frame idx is not handled before idx / fps seconds after the first frame,
    like a live camera. A run that falls behind (slow frames) catches up at full speed."""

    def __init__(self, fps: float) -> None:
        self.fps = fps or 30.0
        self.t0: float | None = None

    def wait(self, idx: int) -> None:
        now = time.perf_counter()
        if self.t0 is None:
            self.t0 = now - idx / self.fps
        delay = self.t0 + idx / self.fps - now
        if delay > 0:
            time.sleep(delay)
