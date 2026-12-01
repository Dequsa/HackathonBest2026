"""Per-frame entry point shared by both runners.

`analyze_frame(frame, boxes, track_ids, state, fps, cfg)` is the only function
runners call. All per-track history lives in `FlashState`, which the caller owns.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Sequence

import cv2
import numpy as np

from src.config import FlashConfig
from src.flash.blobs import blobs_bbox, roi_to_frame
from src.flash.color import (
    Box,
    blank_ignored,
    blank_other_vehicles,
    change_mask,
    emergency_color_mask,
    extract_roi,
    roof_band,
)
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


@dataclass(frozen=True)
class FrameResult:
    emergency_active: bool
    vehicles: list[VehicleResult]  # flashing vehicles only
    all_tracks: list[VehicleResult]  # every analysed track (for debug drawing)
    siren: bool = False  # siren heard on the audio track this frame (overlay only, not in JSON)


def _new_history(fps: float, cfg: FlashConfig) -> TrackHistory:
    win = max(cfg.min_samples, int(round(cfg.window_s * fps)))
    return TrackHistory(
        scores=deque(maxlen=win),
        left=deque(maxlen=win),
        right=deque(maxlen=win),
        rois=deque(maxlen=max(1, cfg.diff_lag_frames)),
    )


def _coverage(mask: np.ndarray) -> float:
    """Share of the original (full-resolution) pixels that are lit, from an area-resized mask."""
    return float(mask.mean()) / 255.0


def analyze_frame(
    frame: np.ndarray,
    boxes: Sequence[Box],
    track_ids: Sequence[int],
    state: FlashState,
    fps: float,
    cfg: FlashConfig,
    siren: bool = False,
) -> FrameResult:
    """`siren`: a siren is heard on the audio track right now. It lowers the bar for
    vehicles that already flash (fewer cycles, red allowed, confidence bonus) but never
    flags a vehicle by itself, so a video without audio behaves exactly as before."""
    idx = state.frame_idx
    red = cfg.use_red or (siren and cfg.siren_enables_red)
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
        # Test colours at full resolution, then shrink the mask: shrinking the image
        # first averages a thin (2-3 px) light bar with the roof and hides it.
        x0, y0, x1, y1 = band
        native = emergency_color_mask(frame[y0:y1, x0:x1], cfg, red=red)
        blank_ignored(native, band, frame.shape, cfg.ignore_regions)
        if cfg.exclusive_ownership:
            blank_other_vehicles(native, band, box, [b for b, t in zip(boxes, track_ids) if t != tid])
        coverage = cv2.resize(native, cfg.roi_size, interpolation=cv2.INTER_AREA)  # 0-255 = lit share
        color = np.where(coverage > 0, 255, 0).astype(np.uint8)
        half = coverage.shape[1] // 2
        hist.scores.append(_coverage(coverage))
        hist.left.append(_coverage(coverage[:, :half]))
        hist.right.append(_coverage(coverage[:, half:]))

        # Lightbar = coloured pixels that also changed recently (drops static blue).
        # rois[0] is exactly diff_lag_frames old once the deque is full.
        if cfg.diff_lag_frames > 0 and len(hist.rois) == cfg.diff_lag_frames:
            moving = change_mask(roi, hist.rois[0], cfg)
            lb_mask = cv2.bitwise_and(color, moving)
            lb = blobs_bbox(lb_mask, cfg.min_blob_area)
            if lb is not None:
                hist.lightbar_roi, hist.lightbar_frame = lb, idx
        hist.rois.append(roi)

        verdict = decide(hist.scores, hist.left, hist.right, fps, cfg, siren=siren)
        if verdict.flashing:
            hist.flash_frame, hist.flash_conf = idx, verdict.confidence
        active = hist.flash_frame is not None and idx - hist.flash_frame <= alert_hold
        confidence = verdict.confidence if verdict.flashing else (hist.flash_conf if active else 0.0)

        lightbar = None
        if hist.lightbar_roi is not None and idx - hist.lightbar_frame <= lightbar_hold:
            lightbar = roi_to_frame(hist.lightbar_roi, band, cfg.roi_size)  # mapped onto the current box

        results.append(VehicleResult(tid, tuple(box), confidence, lightbar, verdict, active))

    state.frame_idx += 1
    reported = [r for r in results if r.active]
    return FrameResult(bool(reported), reported, results, siren)


def prune(state: FlashState, max_missed_frames: int) -> None:
    """Drop history for tracks not seen recently."""
    cutoff = state.frame_idx - max_missed_frames
    for tid in [t for t, h in state.tracks.items() if h.last_frame < cutoff]:
        del state.tracks[tid]
