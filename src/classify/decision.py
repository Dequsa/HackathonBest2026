"""Final alert decision: flashing lights (src/flash) x "is it an emergency vehicle?" (CLIP).

The flash logic runs twice per frame on the same tracks:
  - blue only   (cfg.flash with use_red=False): the original behaviour
  - blue + red  (use_red=True), only if classifier.red_for_emergency
CLIP classifies a track once its lights start to swing (a "suspect"), then every
classifier.interval_frames frames; p_emergency is smoothed per track. Per vehicle:

  p >= high          -> alert on the blue+red verdict (or blue, whichever is active)
  low <= p < high    -> alert on blue only, with flash confidence >= mid_min_flash_conf
  p < low            -> no alert
  p unknown (None)   -> blue only, as without the classifier (box too small / not suspect yet)

confidence = flash confidence x p (flash confidence alone when p is unknown).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import replace

import cv2
import numpy as np

from src.config import ClassifierConfig, Config
from src.flash import FlashState, FrameResult, VehicleResult, analyze_frame, prune
from src.flash.color import Box

Classifier = Callable[[np.ndarray, list[Box]], list[float | None]]

TIER_COLORS = {"high": (0, 0, 255), "mid": (0, 165, 255), "low": (160, 160, 160)}


def tier(p: float | None, cc: ClassifierConfig) -> str | None:
    if p is None:
        return None
    return "high" if p >= cc.high else ("low" if p < cc.low else "mid")


def decide_vehicle(
    p: float | None, blue: VehicleResult, red: VehicleResult | None, cc: ClassifierConfig
) -> VehicleResult | None:
    """Reported vehicle (with combined confidence), or None if it must not raise an alert."""
    t = tier(p, cc)
    if t is None:
        return blue if blue.active else None
    assert p is not None
    if t == "low":
        return None
    if t == "high":
        src = red if (red is not None and red.active) else blue
        if not src.active:
            return None
        return replace(src, confidence=float(np.clip(src.confidence * p, 0.0, 1.0)))
    if blue.active and blue.confidence >= cc.mid_min_flash_conf:
        return replace(blue, confidence=float(np.clip(blue.confidence * p, 0.0, 1.0)))
    return None


class EmergencyDecider:
    """Drop-in replacement for analyze_frame + prune when classifier.enabled is true."""

    def __init__(self, cfg: Config, fps: float, classifier: Classifier | None = None) -> None:
        if classifier is None:
            from src.classify.clip import EmergencyClassifier

            classifier = EmergencyClassifier(cfg.classifier)
        self.cfg, self.cc, self.fps, self.clf = cfg, cfg.classifier, fps, classifier
        self.blue_cfg = replace(cfg.flash, use_red=False)
        self.red_cfg = replace(cfg.flash, use_red=True)
        self.blue_state = FlashState()
        self.red_state = FlashState() if self.cc.red_for_emergency else None
        self.p: dict[int, float] = {}
        self.last_cls: dict[int, int] = {}
        self.frame_idx = 0
        self._last_tracks: list[VehicleResult] = []

    def step(self, frame: np.ndarray, boxes: Sequence[Box], track_ids: Sequence[int]) -> FrameResult:
        max_missed = self.cfg.tracker.max_missed_frames
        blue = analyze_frame(frame, boxes, track_ids, self.blue_state, self.fps, self.blue_cfg)
        prune(self.blue_state, max_missed)
        red_by_id: dict[int, VehicleResult] = {}
        if self.red_state is not None:
            red = analyze_frame(frame, boxes, track_ids, self.red_state, self.fps, self.red_cfg)
            prune(self.red_state, max_missed)
            red_by_id = {v.track_id: v for v in red.all_tracks}

        self._classify_suspects(frame, blue.all_tracks, red_by_id)

        reported = []
        for v in blue.all_tracks:
            d = decide_vehicle(self.p.get(v.track_id), v, red_by_id.get(v.track_id), self.cc)
            if d is not None:
                reported.append(d)

        live = set(self.blue_state.tracks)
        for cache in (self.p, self.last_cls):
            for tid in [t for t in cache if t not in live]:
                del cache[tid]
        self.frame_idx += 1
        self._last_tracks = blue.all_tracks
        return FrameResult(bool(reported), reported, blue.all_tracks)

    def _classify_suspects(
        self, frame: np.ndarray, tracks: list[VehicleResult], red_by_id: dict[int, VehicleResult]
    ) -> None:
        min_swing = self.cc.suspect_swing_frac * self.cfg.flash.min_swing
        todo: list[VehicleResult] = []
        for v in tracks:
            r = red_by_id.get(v.track_id)
            swing = max(v.verdict.swing, r.verdict.swing if r is not None else 0.0)
            if swing < min_swing and not v.active and not (r is not None and r.active):
                continue
            last = self.last_cls.get(v.track_id)
            if last is not None and self.frame_idx - last < self.cc.interval_frames:
                continue
            todo.append(v)
        if not todo:
            return
        for v, p in zip(todo, self.clf(frame, [v.box for v in todo])):
            self.last_cls[v.track_id] = self.frame_idx
            if p is None:
                continue
            old = self.p.get(v.track_id)
            self.p[v.track_id] = p if old is None else self.cc.ema * p + (1 - self.cc.ema) * old

    def draw(self, frame: np.ndarray) -> None:
        """Write p_emergency under each classified vehicle (colour = decision tier)."""
        if not self.cc.show_scores:
            return
        for v in self._last_tracks:
            p = self.p.get(v.track_id)
            t = tier(p, self.cc)
            if t is None:
                continue
            x0, _, _, y1 = v.box
            y = min(frame.shape[0] - 5, y1 + 18)
            cv2.putText(frame, f"p_emerg {p:.2f}", (x0, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, TIER_COLORS[t], 2)
