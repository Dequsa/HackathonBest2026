"""Colour masks and roof-band extraction. Pure functions, no I/O."""

from __future__ import annotations

import cv2
import numpy as np

from src.config import FlashConfig

Box = tuple[int, int, int, int]  # x_min, y_min, x_max, y_max in frame pixels


def roof_band(box: Box, frame_shape: tuple[int, ...], cfg: FlashConfig) -> Box | None:
    """Top band of a vehicle box (roof / lightbar area), clipped to the frame."""
    h_img, w_img = frame_shape[:2]
    x0, y0, x1, y1 = box
    bh = y1 - y0
    top = int(round(y0 - cfg.roof_extend_up_frac * bh))
    bottom = int(round(y0 + cfg.roof_band_frac * bh))
    rx0, ry0 = max(0, x0), max(0, top)
    rx1, ry1 = min(w_img, x1), min(h_img, bottom)
    if rx1 - rx0 < 2 or ry1 - ry0 < 2:
        return None
    return rx0, ry0, rx1, ry1


def extract_roi(frame: np.ndarray, band: Box, cfg: FlashConfig) -> np.ndarray:
    """Crop the band and resize to a fixed size so frames of one track are comparable."""
    x0, y0, x1, y1 = band
    return cv2.resize(frame[y0:y1, x0:x1], cfg.roi_size, interpolation=cv2.INTER_AREA)


def _hue_range(h: np.ndarray, lo_hi: tuple[int, int]) -> np.ndarray:
    return (h >= lo_hi[0]) & (h <= lo_hi[1])


def emergency_color_mask(roi_bgr: np.ndarray, cfg: FlashConfig) -> np.ndarray:
    """Bright, saturated blue (and optionally red) pixels, dilated. Returns uint8 0/255."""
    hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    hue_ok = _hue_range(h, cfg.blue_hue)
    if cfg.use_red:
        hue_ok |= _hue_range(h, cfg.red_hue_low) | _hue_range(h, cfg.red_hue_high)
    mask = (hue_ok & (s >= cfg.sat_min) & (v >= cfg.val_min)).astype(np.uint8) * 255
    if cfg.dilate_px > 0:
        k = 2 * cfg.dilate_px + 1
        mask = cv2.dilate(mask, np.ones((k, k), np.uint8))
    return mask


def change_mask(roi_bgr: np.ndarray, past_roi_bgr: np.ndarray, cfg: FlashConfig) -> np.ndarray:
    """Pixels whose brightness changed vs. an earlier ROI of the same track. uint8 0/255."""
    v_now = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)[..., 2]
    v_past = cv2.cvtColor(past_roi_bgr, cv2.COLOR_BGR2HSV)[..., 2]
    return (cv2.absdiff(v_now, v_past) >= cfg.diff_threshold).astype(np.uint8) * 255
