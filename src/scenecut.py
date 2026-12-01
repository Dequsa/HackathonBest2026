"""Hard cuts in edited videos (compilations jump from one shot to the next).

After a cut, the tracker's second-chance matching (by centre distance) can hand a vehicle from
the old shot to a different vehicle in the new one, together with its flash history and CLIP
score. `SceneCut.step(frame)` says when the picture jumped: consecutive frames normally line up
(phase correlation response well above 0); a cut is one isolated frame that doesn't line up
with the one before. Each frame is normalised for brightness first, so strobes don't count.
"""

from __future__ import annotations

import cv2
import numpy as np

from src.config import TrackerConfig


class SceneCut:
    def __init__(self, cfg: TrackerConfig) -> None:
        self.cfg = cfg
        self._prev: np.ndarray | None = None
        self._prev_resp: float | None = None
        self._window: np.ndarray | None = None

    @property
    def enabled(self) -> bool:
        return self.cfg.cut_max_response > 0

    def step(self, frame: np.ndarray) -> bool:
        """True if this frame starts a new shot. Call once per frame, in order."""
        if not self.enabled:
            return False
        h, w = frame.shape[:2]
        width = self.cfg.cut_width
        small = cv2.resize(frame[:, :, :3], (width, max(8, width * h // w)), interpolation=cv2.INTER_AREA)
        g = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32)
        g = (g - g.mean()) / (g.std() + 1e-6)
        if self._window is None or self._window.shape != g.shape:
            self._window = cv2.createHanningWindow((g.shape[1], g.shape[0]), cv2.CV_32F)
            self._prev = self._prev_resp = None
        cut, resp = False, None
        if self._prev is not None:
            _, resp = cv2.phaseCorrelate(self._prev, g, self._window)
            # Isolated: the pair before lined up fine (rules out fast motion, rain, wipers).
            cut = (resp < self.cfg.cut_max_response and self._prev_resp is not None
                   and self._prev_resp >= self.cfg.cut_prev_min_response)
        self._prev, self._prev_resp = g, resp
        return cut
