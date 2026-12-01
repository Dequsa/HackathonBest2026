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

Optional OCR (ocr.enabled): flashing vehicles that CLIP does not already rate "high" are read
every ocr.interval_frames, at most ocr.max_attempts times per vehicle and ocr.max_per_frame per
frame; a service word found on the vehicle sets p to at least ocr.boost from then on.
"""

from __future__ import annotations

import sys
from collections.abc import Callable, Sequence
from dataclasses import replace

import cv2
import numpy as np

from src.config import ClassifierConfig, Config
from src.flash import FlashState, FrameResult, VehicleResult, analyze_frame, prune
from src.flash.color import Box

Classifier = Callable[[np.ndarray, list[Box]], list[float | None]]
Reader = Callable[[np.ndarray, Box], "str | None"]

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
    if t is None:  # not classified (too small / not suspect yet)
        return blue if (cc.unknown_alerts and blue.active) else None
    assert p is not None
    if t == "low" or (t == "mid" and not cc.mid_alerts):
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

    def __init__(
        self, cfg: Config, fps: float, classifier: Classifier | None = None, reader: Reader | None = None
    ) -> None:
        if classifier is None:
            from src.classify.clip import EmergencyClassifier

            classifier = EmergencyClassifier(cfg.classifier)
        if reader is None and cfg.ocr.enabled:
            from src.classify.ocr import TextReader

            try:
                reader = TextReader(cfg.ocr)
            except RuntimeError as e:  # optional extra not installed: run without OCR
                print(f"[ocr] disabled: {e}", file=sys.stderr)
        self.cfg, self.cc, self.fps, self.clf = cfg, cfg.classifier, fps, classifier
        self.reader = reader
        self.words: dict[int, str] = {}  # track -> service word read on it (sticky)
        self.last_ocr: dict[int, int] = {}
        self.ocr_tries: dict[int, int] = {}
        self._ocr_turn = 0
        # Blue pass stays blue-only even with a siren: red counts only through the CLIP gate.
        self.blue_cfg = replace(cfg.flash, use_red=False, siren_enables_red=False)
        self.red_cfg = replace(cfg.flash, use_red=True)
        self.blue_state = FlashState()
        self.red_state = FlashState() if self.cc.red_for_emergency else None
        self.p: dict[int, float] = {}
        self.last_cls: dict[int, int] = {}
        self.frame_idx = 0
        self._last_tracks: list[VehicleResult] = []

    def step(self, frame: np.ndarray, boxes: Sequence[Box], track_ids: Sequence[int],
             siren: bool = False) -> FrameResult:
        """`siren`: heard on the audio track this frame; lowers the bar for flashing vehicles."""
        max_missed = self.cfg.tracker.max_missed_frames
        blue = analyze_frame(frame, boxes, track_ids, self.blue_state, self.fps, self.blue_cfg, siren=siren)
        prune(self.blue_state, max_missed)
        red_by_id: dict[int, VehicleResult] = {}
        if self.red_state is not None:
            red = analyze_frame(frame, boxes, track_ids, self.red_state, self.fps, self.red_cfg, siren=siren)
            prune(self.red_state, max_missed)
            red_by_id = {v.track_id: v for v in red.all_tracks}

        self._classify_suspects(frame, blue.all_tracks, red_by_id)

        reported = []
        for v in blue.all_tracks:
            d = decide_vehicle(self.p_emergency(v.track_id), v, red_by_id.get(v.track_id), self.cc)
            if d is not None:
                reported.append(d)
        reported = self._drop_lit_neighbours(reported)

        live = set(self.blue_state.tracks)
        for cache in (self.p, self.last_cls, self.words, self.last_ocr, self.ocr_tries):
            for tid in [t for t in cache if t not in live]:
                del cache[tid]
        self.frame_idx += 1
        self._last_tracks = blue.all_tracks
        return FrameResult(bool(reported), reported, blue.all_tracks, siren)

    def _drop_lit_neighbours(self, reported: list[VehicleResult]) -> list[VehicleResult]:
        """An emergency vehicle's lights spill onto the cars around it. When a vehicle rated
        'high' is reported, drop reported non-high vehicles within neighbour_gap x its width."""
        gap = self.cc.neighbour_gap
        highs = [v for v in reported if tier(self.p_emergency(v.track_id), self.cc) == "high"]
        if gap <= 0 or not highs:
            return reported

        def near(a: Box, b: Box) -> bool:
            m = gap * (b[2] - b[0])
            return a[0] < b[2] + m and a[2] > b[0] - m and a[1] < b[3] + m and a[3] > b[1] - m

        return [v for v in reported if v in highs or not any(near(v.box, h.box) for h in highs)]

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
        if todo:
            for v, p in zip(todo, self.clf(frame, [v.box for v in todo])):
                self.last_cls[v.track_id] = self.frame_idx
                if p is None:
                    continue
                old = self.p.get(v.track_id)
                self.p[v.track_id] = p if old is None else self.cc.ema * p + (1 - self.cc.ema) * old
        if self.reader is not None:
            flashing = [
                v for v in tracks
                if v.active or (red_by_id.get(v.track_id) is not None and red_by_id[v.track_id].active)
            ]
            self._read_flashing(frame, flashing)

    def _read_flashing(self, frame: np.ndarray, flashing: list[VehicleResult]) -> None:
        """OCR flashing vehicles CLIP isn't sure about; round-robin, max_per_frame per frame."""
        oc = self.cfg.ocr
        due = [
            v for v in flashing
            if v.track_id not in self.words
            and self.ocr_tries.get(v.track_id, 0) < oc.max_attempts
            and tier(self.p.get(v.track_id), self.cc) != "high"
            and self.frame_idx - self.last_ocr.get(v.track_id, -oc.interval_frames) >= oc.interval_frames
        ]
        if not due:
            return
        start = self._ocr_turn % len(due)
        for v in (due[start:] + due[:start])[: oc.max_per_frame]:
            self.last_ocr[v.track_id] = self.frame_idx
            self.ocr_tries[v.track_id] = self.ocr_tries.get(v.track_id, 0) + 1
            word = self.reader(frame, v.box) if self.reader is not None else None
            if word is not None:
                self.words[v.track_id] = word
        self._ocr_turn += 1

    def p_emergency(self, track_id: int) -> float | None:
        """CLIP score, raised to ocr.boost once a service word was read on the vehicle."""
        p = self.p.get(track_id)
        if track_id in self.words:
            return max(p if p is not None else 0.0, self.cfg.ocr.boost)
        return p

    def draw(self, frame: np.ndarray) -> None:
        """Write p_emergency (and any word read) under each classified vehicle; colour = tier."""
        if not self.cc.show_scores:
            return
        for v in self._last_tracks:
            p = self.p_emergency(v.track_id)
            t = tier(p, self.cc)
            if t is None:
                continue
            word = self.words.get(v.track_id)
            label = f"p_emerg {p:.2f}" + (f" '{word}'" if word else "")
            x0, _, _, y1 = v.box
            y = min(frame.shape[0] - 5, y1 + 18)
            cv2.putText(frame, label, (x0, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, TIER_COLORS[t], 2)
