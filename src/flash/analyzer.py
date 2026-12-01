"""Per-frame entry point shared by both runners.

`analyze_frame(frame, boxes, track_ids, state, fps, cfg)` is the only function
runners call. All per-track history lives in `FlashState`, which the caller owns.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field, replace
from typing import Sequence

import cv2
import numpy as np

from src.config import FlashConfig
from src.flash.blobs import blobs_bbox, roi_to_frame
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
    note: str = ""  # why a flash was discarded, e.g. "reflection of #3"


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
               cfg: FlashConfig) -> tuple[np.ndarray, np.ndarray] | None:
    """Bright (any colour) and blue coverage over the vehicle box (or only its roof band when
    bright_region is "roof"), shrunk to box_size."""
    h, w = frame.shape[:2]
    if cfg.bright_region == "roof":
        band = roof_band(box, frame.shape, cfg)
        if band is None:
            return None
        x0, y0, x1, y1 = band
    else:
        # Lights sit in the upper part of a vehicle; lower down (doors, wheels, bumper) it is
        # mostly other vehicles' lights reflected in the paint.
        bottom = box[1] + int(round(cfg.light_max_depth * (box[3] - box[1])))
        x0, y0, x1, y1 = max(0, box[0]), max(0, box[1]), min(w, box[2]), min(h, bottom)
    if x1 - x0 < 2 or y1 - y0 < 2:
        return None
    crop, region = frame[y0:y1, x0:x1], (x0, y0, x1, y1)
    out = []
    for mask in (bright_mask(crop, cfg), emergency_color_mask(crop, cfg)):
        blank_ignored(mask, region, frame.shape, cfg.ignore_regions)
        if cfg.exclusive_ownership:
            blank_other_vehicles(mask, region, box, others,
                                 cfg.roof_band_frac if cfg.ownership_by_depth else 0.0,
                                 cfg.roof_extend_up_frac if cfg.ownership_by_depth else 0.0)
        out.append(cv2.resize(mask, cfg.box_size, interpolation=cv2.INTER_AREA))
    return out[0], out[1]


def _coverage(mask: np.ndarray) -> float:
    """Share of the original (full-resolution) pixels that are lit, from an area-resized mask."""
    return float(mask.mean()) / 255.0


def _padded_lit_shares(frame: np.ndarray, band: Box, box: Box, others: Sequence[Box],
                       cfg: FlashConfig, red: bool) -> tuple[float, float, float]:
    """Lit share of the roof band measured over a band grown by jitter_pad_frac of the box
    (total, left, right). Shake moves the band over the car by a few pixels; over the larger
    area blue paint stays inside and its share no longer wobbles, while a real light switching
    on/off still changes it. Left/right are split at the unpadded band's centre x.
    """
    h, w = frame.shape[:2]
    x0, y0, x1, y1 = band
    bx0, by0, bx1, by1 = box
    pad_x = int(round(cfg.jitter_pad_frac * (bx1 - bx0)))
    pad_y = int(round(cfg.jitter_pad_frac * (by1 - by0)))
    gx0, gy0 = max(0, x0 - pad_x), max(0, y0 - pad_y)
    gx1, gy1 = min(w, x1 + pad_x), min(h, y1 + pad_y)
    grown = (gx0, gy0, gx1, gy1)
    mask = emergency_color_mask(frame[gy0:gy1, gx0:gx1], cfg, red=red)
    blank_ignored(mask, grown, frame.shape, cfg.ignore_regions)
    if cfg.exclusive_ownership:
        blank_other_vehicles(mask, grown, box, others)

    band_w, band_h = x1 - x0, y1 - y0
    split = (x0 + x1) // 2  # unpadded band centre x
    lit = mask > 0
    left = float(np.count_nonzero(lit[:, : split - gx0])) / (max(1, split - x0) * band_h)
    right = float(np.count_nonzero(lit[:, split - gx0:])) / (max(1, x1 - split) * band_h)
    return float(np.count_nonzero(lit)) / (band_w * band_h), left, right


def _signal(item: list) -> tuple[np.ndarray, float] | None:
    """The light series and swing of the check that is flashing for this vehicle."""
    _, _, _, hist, verdict, bright_verdict, _, blue_flash, bright_flash, _ = item
    if blue_flash:
        return np.asarray(hist.scores, np.float32), verdict.swing
    if bright_flash and bright_verdict is not None:
        return np.asarray(hist.bright, np.float32), bright_verdict.swing
    return None


def _mark_reflections(pending: list[list], cfg: FlashConfig) -> None:
    """A reflection of a real light on a nearby car, wet road or window blinks in step with
    it but weaker. When two flashing vehicles' signals correlate >= reflection_sync_corr and
    one swings less than reflection_max_ratio x the other, drop the weaker one's flash."""
    sig = {i: _signal(it) for i, it in enumerate(pending)}
    flashing = [i for i, s in sig.items() if s is not None]
    for a in flashing:
        for b in flashing:
            if a == b:
                continue
            (sa, wa), (sb, wb) = sig[a], sig[b]  # type: ignore[misc]
            n = min(len(sa), len(sb))
            if n < cfg.min_samples or wb >= cfg.reflection_max_ratio * wa:
                continue
            x, y = sa[-n:], sb[-n:]
            if x.std() < 1e-6 or y.std() < 1e-6:
                continue
            if float(np.corrcoef(x, y)[0, 1]) >= cfg.reflection_sync_corr:
                pending[b][7] = pending[b][8] = False  # blue_flash, bright_flash
                pending[b][9] = f"reflection of #{pending[a][0]}"


def analyze_frame(
    frame: np.ndarray,
    boxes: Sequence[Box],
    track_ids: Sequence[int],
    state: FlashState,
    fps: float,
    cfg: FlashConfig,
    siren: bool = False,
    skip_ids: frozenset[int] | set[int] = frozenset(),
) -> FrameResult:
    """`siren`: a siren is heard on the audio track right now. It lowers the bar for
    vehicles that already flash (fewer cycles, red allowed, confidence bonus) but never
    flags a vehicle by itself, so a video without audio behaves exactly as before."""
    idx = state.frame_idx
    red = cfg.use_red or (siren and cfg.siren_enables_red)
    # The bright check targets lights blown out to white, which happens in dark scenes;
    # in daylight it mostly picks up reflections of the real lights on nearby cars.
    brightness = scene_brightness(frame)  # ignores black letterbox bars
    bright_on = cfg.bright_check and brightness <= cfg.bright_max_scene_brightness
    alert_hold = int(round(cfg.alert_hold_s * fps))
    lightbar_hold = int(round(cfg.lightbar_hold_s * fps))
    results: list[VehicleResult] = []
    pending: list[list] = []  # per vehicle, decided first so reflections can be compared across vehicles
    for box, tid in zip(boxes, track_ids):
        if tid in skip_ids:  # not analysed this frame (their boxes still count for ownership)
            continue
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
        others = [b for b, t in zip(boxes, track_ids) if t != tid]
        native = emergency_color_mask(frame[y0:y1, x0:x1], cfg, red=red)
        blank_ignored(native, band, frame.shape, cfg.ignore_regions)
        if cfg.exclusive_ownership:
            blank_other_vehicles(native, band, box, others,
                                 cfg.roof_band_frac if cfg.ownership_by_depth else 0.0,
                                 cfg.roof_extend_up_frac if cfg.ownership_by_depth else 0.0)
        coverage = cv2.resize(native, cfg.roi_size, interpolation=cv2.INTER_AREA)  # 0-255 = lit share
        color = np.where(coverage > 0, 255, 0).astype(np.uint8)
        if cfg.jitter_pad_frac > 0:
            lit, lit_left, lit_right = _padded_lit_shares(frame, band, box, others, cfg, red)
            hist.scores.append(lit)
            hist.left.append(lit_left)
            hist.right.append(lit_right)
        else:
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

        # Colour-blind check over the whole box, for lights blown out to white.
        bright_verdict, blue_seen = None, False
        if bright_on:
            masks = _box_masks(frame, box, others, cfg)
            if masks is not None:
                bright, blue = masks
                bh = bright.shape[1] // 2
                hist.bright.append(_coverage(bright))
                hist.bright_left.append(_coverage(bright[:, :bh]))
                hist.bright_right.append(_coverage(bright[:, bh:]))
                hist.box_blue.append(_coverage(blue))
            if hist.bright:
                bright_verdict = decide(hist.bright, hist.bright_left, hist.bright_right, fps,
                                        replace(cfg, min_swing=cfg.bright_min_swing), siren=siren)
                blue_seen = max(hist.box_blue) >= cfg.blue_confirm_min

        blue_flash = verdict.flashing
        bright_flash = bright_verdict is not None and bright_verdict.flashing and blue_seen
        pending.append([tid, box, band, hist, verdict, bright_verdict, blue_seen, blue_flash, bright_flash, ""])

    if cfg.reflection_sync_corr > 0:
        _mark_reflections(pending, cfg)

    for tid, box, band, hist, verdict, bright_verdict, blue_seen, blue_flash, bright_flash, note in pending:
        flashing = blue_flash or bright_flash
        source = "+".join(n for n, on in (("blue", blue_flash), ("bright", bright_flash)) if on)
        conf_now = max(verdict.confidence if blue_flash else 0.0,
                       bright_verdict.confidence if bright_flash else 0.0)
        if flashing:
            hist.flash_frame, hist.flash_conf = idx, conf_now
        active = hist.flash_frame is not None and idx - hist.flash_frame <= alert_hold
        confidence = conf_now if flashing else (hist.flash_conf if active else 0.0)

        lightbar = None
        if hist.lightbar_roi is not None and idx - hist.lightbar_frame <= lightbar_hold:
            lightbar = roi_to_frame(hist.lightbar_roi, band, cfg.roi_size)  # mapped onto the current box

        results.append(VehicleResult(tid, tuple(box), confidence, lightbar, verdict, active,
                                     bright_verdict, blue_seen, source, note))

    state.frame_idx += 1
    reported = [r for r in results if r.active]
    return FrameResult(bool(reported), reported, results, siren)


def prune(state: FlashState, max_missed_frames: int) -> None:
    """Drop history for tracks not seen recently."""
    cutoff = state.frame_idx - max_missed_frames
    for tid in [t for t, h in state.tracks.items() if h.last_frame < cutoff]:
        del state.tracks[tid]
