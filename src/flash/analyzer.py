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
from src.flash.lightbar import LightbarHint, crop_box, fresh, from_rel, fuse_confidence
from src.flash.color import (
    Box,
    blank_ignored,
    blank_other_vehicles,
    bright_mask,
    change_mask,
    emergency_color_mask,
    extract_roi,
    roof_band,
    scene_brightness,
)
from src.flash.temporal import FlashVerdict, decide


@dataclass
class TrackHistory:
    scores: deque[float]
    left: deque[float]
    right: deque[float]
    rois: deque[np.ndarray]
    # Whole-box brightness flicker (any colour) and blue seen anywhere in the box
    bright: deque[float]
    bright_left: deque[float]
    bright_right: deque[float]
    box_blue: deque[float]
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
    verdict: FlashVerdict  # blue check on the roof band
    active: bool = False  # flashing now, or within alert_hold_s of the last flash
    bright_verdict: FlashVerdict | None = None  # brightness check on the whole box
    blue_seen: bool = False  # some blue in the box within the window (confirms a bright flash)
    source: str = ""  # which check is flashing now: "blue", "bright", "blue+bright" or ""
    light_swing: float = 0.0  # max - min of the roof-band / whole-box light series (cheap "suspicious" signal)
    model_lightbar: bool = False  # lightbar_box comes from the lightbar model (not the colour blobs)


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
        bright=deque(maxlen=win),
        bright_left=deque(maxlen=win),
        bright_right=deque(maxlen=win),
        box_blue=deque(maxlen=win),
    )


def _box_masks(frame: np.ndarray, box: Box, others: Sequence[Box],
               cfg: FlashConfig, shared: dict | None = None,
               key: object = None) -> tuple[np.ndarray, np.ndarray] | None:
    """Bright (any colour) and blue coverage over the whole vehicle box, shrunk to box_size.
    shared/key: the bright mask doesn't depend on the colour pass, so the second pass over
    the same frame reuses the first one's (same frame, box and neighbours -> same mask)."""
    h, w = frame.shape[:2]
    # Lights sit in the upper part of a vehicle; lower down (doors, wheels, bumper) it is
    # mostly other vehicles' lights reflected in the paint.
    bottom = box[1] + int(round(cfg.light_max_depth * (box[3] - box[1])))
    x0, y0, x1, y1 = max(0, box[0]), max(0, box[1]), min(w, box[2]), min(h, bottom)
    if x1 - x0 < 2 or y1 - y0 < 2:
        return None
    crop, region = frame[y0:y1, x0:x1], (x0, y0, x1, y1)

    def shrink(mask: np.ndarray) -> np.ndarray:
        blank_ignored(mask, region, frame.shape, cfg.ignore_regions)
        if cfg.exclusive_ownership:
            blank_other_vehicles(mask, region, box, others,
                                 cfg.roof_band_frac if cfg.ownership_by_depth else 0.0,
                                 cfg.roof_extend_up_frac if cfg.ownership_by_depth else 0.0)
        return cv2.resize(mask, cfg.box_size, interpolation=cv2.INTER_AREA)

    bright = shared.get(("bright", key)) if shared is not None else None
    if bright is None:
        bright = shrink(bright_mask(crop, cfg))
        if shared is not None:
            shared[("bright", key)] = bright
    return bright, shrink(emergency_color_mask(crop, cfg))


def _swing(*series: deque[float]) -> float:
    return max((max(s) - min(s) for s in series if s), default=0.0)


def _assist(verdict: FlashVerdict, hint: LightbarHint | None, cfg: FlashConfig,
            lb_cfg: LightbarConfig | None) -> FlashVerdict:
    """Blend the lightbar model into a verdict that passed the temporal checks. It can only
    raise the confidence (a borderline flash on a clear lightbar then counts), never lower it."""
    if hint is None or lb_cfg is None or verdict.confidence <= 0.0:
        return verdict
    fused = fuse_confidence(verdict.confidence, hint, lb_cfg)
    return replace(verdict, confidence=fused, flashing=verdict.flashing or fused >= cfg.min_confidence)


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
    skip_ids: frozenset[int] | set[int] = frozenset(),
    scene_bright: float | None = None,
    shared: dict | None = None,
    hints: Mapping[int, LightbarHint] | None = None,
    lb_cfg: LightbarConfig | None = None,
) -> FrameResult:
    """`siren`: a siren is heard on the audio track right now. It lowers the bar for
    vehicles that already flash (fewer cycles, red allowed, confidence bonus) but never
    flags a vehicle by itself, so a video without audio behaves exactly as before.
    `hints` (with `lb_cfg`): lightbar-model answers per track id. Same rule: they help a
    vehicle whose lights already swing (fewer cycles, confidence, a tighter lightbar box)
    and never flag or drop a vehicle by themselves."""
    idx = state.frame_idx
    red = cfg.use_red or (siren and cfg.siren_enables_red)
    # The bright check targets lights blown out to white, which happens in dark scenes;
    # in daylight it mostly picks up reflections of the real lights on nearby cars.
    # ignores black letterbox bars; callers running several passes on one frame pass it in
    brightness = scene_brightness(frame) if scene_bright is None else scene_bright
    bright_on = cfg.bright_check and brightness <= cfg.bright_max_scene_brightness
    alert_hold = int(round(cfg.alert_hold_s * fps))
    lightbar_hold = int(round(cfg.lightbar_hold_s * fps))
    results: list[VehicleResult] = []
    for box, tid in zip(boxes, track_ids):
        if tid in skip_ids:  # not analysed this frame (their boxes still count for ownership)
            continue
        band = roof_band(box, frame.shape, cfg)
        if band is None:
            continue
        hist = state.tracks.get(tid) or _new_history(fps, cfg)
        state.tracks[tid] = hist
        hist.last_frame = idx

        # The roof crop is the same for every colour pass over this frame: share it
        roi = shared.get(("roi", tid, band)) if shared is not None else None
        if roi is None:
            roi = extract_roi(frame, band, cfg)
            if shared is not None:
                shared[("roi", tid, band)] = roi
        # Test colours at full resolution, then shrink the mask: shrinking the image
        # first averages a thin (2-3 px) light bar with the roof and hides it.
        x0, y0, x1, y1 = band
        others = [b for b, t in zip(boxes, track_ids) if t != tid]
        native = emergency_color_mask(frame[y0:y1, x0:x1], cfg, red=red)
        blank_ignored(native, band, frame.shape, cfg.ignore_regions)
        if cfg.exclusive_ownership:
            blank_other_vehicles(native, band, box, others,
                                 cfg.roof_band_frac if cfg.ownership_by_depth else 0.0,
                                 cfg.roof_extend_up_frac if cfg.ownership_by_depth else 0.0)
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

        hint = fresh(hints.get(tid), idx, fps, lb_cfg) if hints and lb_cfg else None
        sure = hint is not None and hint.rel_box is not None and hint.score >= lb_cfg.fast_min_score
        cap = lb_cfg.fast_min_cycles if sure else None
        verdict = _assist(decide(hist.scores, hist.left, hist.right, fps, cfg, siren=siren,
                                 min_cycles_cap=cap), hint, cfg, lb_cfg)

        # Colour-blind check over the whole box, for lights blown out to white.
        bright_verdict, blue_seen = None, False
        if bright_on:
            masks = _box_masks(frame, box, others, cfg, shared, (tid, tuple(box)))
            if masks is not None:
                bright, blue = masks
                bh = bright.shape[1] // 2
                hist.bright.append(_coverage(bright))
                hist.bright_left.append(_coverage(bright[:, :bh]))
                hist.bright_right.append(_coverage(bright[:, bh:]))
                hist.box_blue.append(_coverage(blue))
            if hist.bright:
                bcfg = replace(cfg, min_swing=cfg.bright_min_swing)
                bright_verdict = _assist(decide(hist.bright, hist.bright_left, hist.bright_right, fps,
                                                bcfg, siren=siren, min_cycles_cap=cap), hint, bcfg, lb_cfg)
                blue_seen = max(hist.box_blue) >= cfg.blue_confirm_min

        blue_flash = verdict.flashing
        bright_flash = bright_verdict is not None and bright_verdict.flashing and blue_seen
        flashing = blue_flash or bright_flash
        source = "+".join(n for n, on in (("blue", blue_flash), ("bright", bright_flash)) if on)
        conf_now = max(verdict.confidence if blue_flash else 0.0,
                       bright_verdict.confidence if bright_flash else 0.0)
        if flashing:
            hist.flash_frame, hist.flash_conf = idx, conf_now
        active = hist.flash_frame is not None and idx - hist.flash_frame <= alert_hold
        confidence = conf_now if flashing else (hist.flash_conf if active else 0.0)

        lightbar, from_model = None, False
        if lb_cfg is not None and lb_cfg.prefer_model_box and hint is not None and hint.rel_box is not None:
            crop = crop_box(box, frame.shape, lb_cfg)  # model box, relative to the crop: follows the vehicle
            lightbar, from_model = (from_rel(hint.rel_box, crop), True) if crop else (None, False)
        if lightbar is None and hist.lightbar_roi is not None and idx - hist.lightbar_frame <= lightbar_hold:
            lightbar = roi_to_frame(hist.lightbar_roi, band, cfg.roi_size)  # mapped onto the current box

        swing = _swing(hist.scores, hist.left, hist.right, hist.bright, hist.bright_left, hist.bright_right)
        results.append(VehicleResult(tid, tuple(box), confidence, lightbar, verdict, active,
                                     bright_verdict, blue_seen, source, swing, from_model))

    state.frame_idx += 1
    reported = [r for r in results if r.active]
    return FrameResult(bool(reported), reported, results, siren)


def prune(state: FlashState, max_missed_frames: int) -> None:
    """Drop history for tracks not seen recently."""
    cutoff = state.frame_idx - max_missed_frames
    for tid in [t for t, h in state.tracks.items() if h.last_frame < cutoff]:
        del state.tracks[tid]
