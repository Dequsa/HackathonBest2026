"""Stable lightbar box: accumulate lit pixels over a flash cycle, then smooth the box.

A single frame only shows the lamps that are lit right now, so a per-frame box covers
one lamp, jumps between the left and right half and shrinks in the dark phase. Over
~1 s every lamp of the bar has been lit at least once, so the union of the lit pixels
in that window is the whole bar. Pixels must be lit in `min_hits` frames, so a one-off
reflection doesn't stretch the box. The box is then smoothed (EMA) so it doesn't jitter.

Everything is in roof-band ROI coordinates (fixed size, relative to the vehicle box),
so the box follows the vehicle as it moves and changes size with it. Pure, no I/O.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np

from src.flash.blobs import blobs_bbox
from src.flash.color import Box


@dataclass
class LightbarAccumulator:
    window: int                 # frames in the accumulation window (>= 1)
    min_hits: int = 2           # frames a pixel must be lit in, within the window
    min_hit_frac: float = 0.0   # ... and at least this fraction of the most-lit pixel's count
    smooth: float = 0.35        # EMA weight of the newest box (1 = no smoothing)
    min_blob_area: int = 4
    _masks: deque[np.ndarray] = field(default_factory=deque)
    _hits: np.ndarray | None = None
    _box: tuple[float, float, float, float] | None = None

    def update(self, lit: np.ndarray) -> Box | None:
        """Add this frame's lit-and-changing mask (uint8 0/255, ROI size). Returns the smoothed
        box in ROI coords, or None until something has been lit in at least min_hits frames."""
        on = (lit > 0).astype(np.uint16)
        if self._hits is None or self._hits.shape != on.shape:
            self._hits, self._masks = np.zeros_like(on), deque()
        if len(self._masks) >= self.window:
            self._hits -= self._masks.popleft()
        self._masks.append(on)
        self._hits += on

        # Lamps flash over and over; reflections on the body light up only now and then.
        need = max(self.min_hits, self.min_hit_frac * float(self._hits.max()))
        acc = np.where(self._hits >= need, 255, 0).astype(np.uint8)
        raw = blobs_bbox(acc, self.min_blob_area)
        if raw is None:
            if not self._hits.any():
                self._box = None  # nothing lit for a whole window
            return self.box
        if self._box is None:
            self._box = tuple(float(c) for c in raw)  # type: ignore[assignment]
        else:
            a = self.smooth
            self._box = tuple((1 - a) * o + a * n for o, n in zip(self._box, raw))  # type: ignore[assignment]
        return self.box

    @property
    def box(self) -> Box | None:
        if self._box is None:
            return None
        x0, y0, x1, y1 = (int(round(c)) for c in self._box)
        return (x0, y0, max(x1, x0 + 1), max(y1, y0 + 1))
