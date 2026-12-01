"""Siren state shared between the two branches of the DL Streamer pipeline, in real time.

The audio branch (gvaaudiodetect -> gvapython, src/runners/gva_audio_callback.py) publishes one
siren score per inference window; the video branch (src/runners/gva_callback.py) asks
`heard_at(t)` for each frame. Both callbacks run in the same gst-launch process on different
streaming threads and import this module, so they share BOARD.

`heard_at(t)` only uses audio windows that ended at or before t: a frame never sees future audio.
If the audio branch is a little behind, the frame gets the latest state known so far, as a live
system would.
"""

from __future__ import annotations

import bisect
import threading

from src.audio.siren import SirenState, update_siren
from src.config import SirenConfig


class LiveSiren:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._cfg: SirenConfig | None = None
        self._state = SirenState()
        self._times: list[float] = []   # end time of each published window, increasing
        self._heard: list[bool] = []    # 'heard' flag after that window

    def configure(self, cfg: SirenConfig) -> None:
        with self._lock:
            self._cfg = cfg
            self._state = SirenState()
            self._times.clear()
            self._heard.clear()

    def publish(self, t: float, score: float) -> bool:
        """One inference window ending at t (seconds) with this siren score. Returns 'heard'."""
        with self._lock:
            if self._cfg is None:
                raise RuntimeError("LiveSiren.configure() must be called first")
            if self._times and t <= self._times[-1]:
                return self._heard[-1]  # out-of-order or repeated window: ignore
            heard = update_siren(self._state, score, t, self._cfg)
            self._times.append(t)
            self._heard.append(heard)
            return heard

    def heard_at(self, t: float) -> bool:
        with self._lock:
            i = bisect.bisect_right(self._times, t)
            return self._heard[i - 1] if i else False

    @property
    def score(self) -> float:
        return self._state.score


BOARD = LiveSiren()
