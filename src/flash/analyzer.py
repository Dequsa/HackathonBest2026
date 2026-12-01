"""Per-frame entry point shared by both runners.

`analyze_frame(frame, boxes, track_ids, state, fps, cfg)` is the only function
runners call. All per-track history lives in `FlashState`, which the caller owns.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field, replace
from typing import Mapping, Sequence

import cv2
import numpy as np

from src.config import FlashConfig, LightbarConfig
from src.flash.blobs import blobs_bbox, roi_to_frame
from src.flash.color import Box, change_mask, emergency_color_mask, extract_roi, roof_band
from src.flash.lightbar import LightbarHint, crop_box, fresh, from_rel, fuse_confidence, required_cycles
from src.flash.temporal import FlashVerdict, decide


@dataclass
class TrackHistory:
    scores: deque[float]
    left: deque[float]
    right: deque[float]
    rois: deque[np.ndarray]
    last_frame: int = 0
    # Lightbar kept in ROI coordinates so it follows the vehicle as its box moves.
    lightbar_roi: Box | None = None
    lightbar_frame: int = 0
    flash_frame: int | None = None  # last frame with a flashing verdict
    flash_conf: float = 0.0


@dataclass
class FlashState:
    frame_idx: int = 0
    tracks: dict[int, TrackHistory] = field(default_factory=dict)


@dataclass(frozen=True)
class VehicleResult:
    track_id: int
    box: Box
    confidence: float
    lightbar_box: Box | None
    verdict: FlashVerdict
    active: bool = False  # flashing now, or within alert_hold_s of the last flash
    light_swing: float = 0.0  # max - min roof-band light score so far (cheap "suspicious" signal)


@dataclass(frozen=True)
class FrameResult:
    emergency_active: bool
    vehicles: list[VehicleResult]  # flashing vehicles only
    all_tracks: list[VehicleResult]  # every analysed track (for debug drawing)


def _new_history(fps: float, cfg: FlashConfig) -> TrackHistory:
    win = max(cfg.min_samples, int(round(cfg.window_s * fps)))
    return TrackHistory(
        scores=deque(maxlen=win),
        left=deque(maxlen=win),
        right=deque(maxlen=win),
        rois=deque(maxlen=max(1, cfg.diff_lag_frames)),
    )


def _lit_fraction(mask: np.ndarray) -> float:
    return float(np.count_nonzero(mask)) / mask.size


def _swing(*series: deque[float]) -> float:
    return max((max(s) - min(s) for s in series if s), default=0.0)


def analyze_frame(
    frame: np.ndarray,
    boxes: Sequence[Box],
    track_ids: Sequence[int],
    state: FlashState,
    fps: float,
    cfg: FlashConfig,
    hints: Mapping[int, LightbarHint] | None = None,
    lb_cfg: LightbarConfig | None = None,
) -> FrameResult:
    """`hints` (optional) are lightbar-model answers per track id; needs `lb_cfg` too."""
    idx = state.frame_idx
    alert_hold = int(round(cfg.alert_hold_s * fps))
    lightbar_hold = int(round(cfg.lightbar_hold_s * fps))
    results: list[VehicleResult] = []
    for box, tid in zip(boxes, track_ids):
        band = roof_band(box, frame.shape, cfg)
        if band is None:
            continue
        hist = state.tracks.get(tid) or _new_history(fps, cfg)
        state.tracks[tid] = hist
        hist.last_frame = idx

        roi = extract_roi(frame, band, cfg)
        color = emergency_color_mask(roi, cfg)
        half = color.shape[1] // 2
        hist.scores.append(_lit_fraction(color))
        hist.left.append(_lit_fraction(color[:, :half]))
        hist.right.append(_lit_fraction(color[:, half:]))

        # Lightbar = coloured pixels that also changed recently (drops static blue).
        # rois[0] is exactly diff_lag_frames old once the deque is full.
        if cfg.diff_lag_frames > 0 and len(hist.rois) == cfg.diff_lag_frames:
            moving = change_mask(roi, hist.rois[0], cfg)
            lb_mask = cv2.bitwise_and(color, moving)
            lb = blobs_bbox(lb_mask, cfg.min_blob_area)
            if lb is not None:
                hist.lightbar_roi, hist.lightbar_frame = lb, idx
        hist.rois.append(roi)

        hint = fresh(hints.get(tid), idx, fps, lb_cfg) if hints and lb_cfg else None
        need = required_cycles(hint, cfg.min_cycles, lb_cfg) if lb_cfg else cfg.min_cycles
        verdict = decide(hist.scores, hist.left, hist.right, fps, cfg, min_cycles=need)
        if hint is not None and verdict.confidence > 0.0:  # temporal checks passed -> blend in the model
            fused = fuse_confidence(verdict.confidence, hint, lb_cfg)
            verdict = replace(verdict, confidence=fused, flashing=fused >= cfg.min_confidence)
        if verdict.flashing:
            hist.flash_frame, hist.flash_conf = idx, verdict.confidence
        active = hist.flash_frame is not None and idx - hist.flash_frame <= alert_hold
        confidence = verdict.confidence if verdict.flashing else (hist.flash_conf if active else 0.0)

        lightbar = None
        if hint is not None and hint.rel_box is not None:
            crop = crop_box(box, frame.shape, lb_cfg)
            lightbar = from_rel(hint.rel_box, crop) if crop else None  # model box, follows the vehicle
        if lightbar is None and hist.lightbar_roi is not None and idx - hist.lightbar_frame <= lightbar_hold:
            lightbar = roi_to_frame(hist.lightbar_roi, band, cfg.roi_size)  # mapped onto the current box

        swing = _swing(hist.scores, hist.left, hist.right)
        results.append(VehicleResult(tid, tuple(box), confidence, lightbar, verdict, active, swing))

    state.frame_idx += 1
    reported = [r for r in results if r.active]
    return FrameResult(bool(reported), reported, results)


def prune(state: FlashState, max_missed_frames: int) -> None:
    """Drop history for tracks not seen recently."""
    cutoff = state.frame_idx - max_missed_frames
    for tid in [t for t, h in state.tracks.items() if h.last_frame < cutoff]:
        del state.tracks[tid]
