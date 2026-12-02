"""Colour masks and roof-band extraction. Pure functions, no I/O."""

from __future__ import annotations

from typing import Sequence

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


def _spot_contrast(v: np.ndarray, spot_frac: float, where: np.ndarray | None = None) -> np.ndarray:
    """White top-hat: how much brighter each pixel is than its surroundings, for spots
    smaller than spot_frac of the crop (large bright areas like paint or sky give ~0).

    where: only these pixels are needed. The top-hat is then computed on just their bounding
    box grown by 2 x the kernel radius + 1 (opening = erosion then dilation, each reaching one
    radius), so every needed value is bit-identical to the full-crop result; the rest is 0.
    The kernel size still comes from the full crop. Big speed-up: lit pixels are few."""
    k = max(3, int(round(min(v.shape) * spot_frac)) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    if where is None:
        return cv2.morphologyEx(v, cv2.MORPH_TOPHAT, kernel)
    out = np.zeros_like(v)
    ys, xs = np.nonzero(where)
    if ys.size == 0:
        return out
    m = 2 * (k // 2) + 1
    y0, y1 = max(0, int(ys.min()) - m), min(v.shape[0], int(ys.max()) + m + 1)
    x0, x1 = max(0, int(xs.min()) - m), min(v.shape[1], int(xs.max()) + m + 1)
    out[y0:y1, x0:x1] = cv2.morphologyEx(np.ascontiguousarray(v[y0:y1, x0:x1]), cv2.MORPH_TOPHAT, kernel)
    return out
    m = 2 * (k // 2) + 1
    h, w = v.shape
    # One rectangle per group of needed pixels (grown by the margin), overlapping ones merged:
    # several small lamps cost less than the one big rectangle around all of them.
    rects = [[max(0, x - m), max(0, y - m), min(w, x + bw + m), min(h, y + bh + m)]
             for x, y, bw, bh, _ in stats[1:]]
    if len(rects) > 64:  # many specks: one rectangle around all
        rects = [[min(r[0] for r in rects), min(r[1] for r in rects),
                  max(r[2] for r in rects), max(r[3] for r in rects)]]
    merged = True
    while merged:
        merged = False
        for i in range(len(rects)):
            for j in range(i + 1, len(rects)):
                a, b = rects[i], rects[j]
                if a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]:
                    rects[i] = [min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])]
                    del rects[j]
                    merged = True
                    break
            if merged:
                break
    for x0, y0, x1, y1 in rects:
        out[y0:y1, x0:x1] = cv2.morphologyEx(np.ascontiguousarray(v[y0:y1, x0:x1]), cv2.MORPH_TOPHAT, kernel)
    return out


def scene_brightness(frame: np.ndarray, black_max: int = 20) -> float:
    """Mean brightness (max of B, G, R) of the picture, ignoring black letterbox bars.

    Portrait phone videos often hold landscape footage between black bars; counting the
    bars makes a daylight scene look dark.
    """
    small = cv2.resize(frame, (64, 64), interpolation=cv2.INTER_AREA).max(axis=2)
    rows = small.max(axis=1) > black_max
    cols = small.max(axis=0) > black_max
    picture = small[rows][:, cols]
    return float(picture.mean()) if picture.size else 0.0


def emergency_color_mask(roi_bgr: np.ndarray, cfg: FlashConfig, red: bool | None = None) -> np.ndarray:
    """Pixels that look like a lit emergency light, dilated. Returns uint8 0/255.

    `red` overrides cfg.use_red (e.g. red allowed only while a siren is heard).
    Two ways to qualify:
    - strongly saturated blue (or red) and bright: lights at night or up close;
    - blue channel clearly above red and green and bright: daylight LEDs that the
      camera washes out to a pale bluish white, which fail the saturation test.
    """
    hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    hue_ok = _hue_range(h, cfg.blue_hue)
    use_red = cfg.use_red if red is None else red
    if use_red:
        hue_ok |= _hue_range(h, cfg.red_hue_low) | _hue_range(h, cfg.red_hue_high)
    lit = hue_ok & (s >= cfg.sat_min) & (v >= cfg.val_min)
    if cfg.blue_contrast_min > 0 and lit.any():
        # A lamp is a compact spot much brighter than what's around it; light from a nearby
        # emergency vehicle spilled over a white body panel is a wide, flat glow.
        red_lit = lit & ~_hue_range(h, cfg.blue_hue) if (use_red and cfg.red_chroma_contrast_min > 0) else None
        if red_lit is None or not red_lit.any():
            lit &= _spot_contrast(v, cfg.bright_spot_frac, where=lit) >= cfg.blue_contrast_min
        else:
            # Red lamps on a white body in daylight are darker than the paint around them, so
            # the brightness top-hat drops them. Judge them on redness (R - max(G, B)) instead:
            # a red lamp is a compact spot far redder than white or grey paint. Blue pixels keep
            # the brightness test (_spot_contrast is per pixel, so they are bit-identical).
            blue_lit = lit & ~red_lit
            keep = np.zeros_like(lit)
            if blue_lit.any():
                keep |= blue_lit & (_spot_contrast(v, cfg.bright_spot_frac, where=blue_lit) >= cfg.blue_contrast_min)
            r16 = roi_bgr[..., 2].astype(np.int16)
            gb = np.maximum(roi_bgr[..., 0], roi_bgr[..., 1]).astype(np.int16)
            redness = np.clip(r16 - gb, 0, 255).astype(np.uint8)
            keep |= red_lit & (_spot_contrast(redness, cfg.bright_spot_frac, where=red_lit)
                               >= cfg.red_chroma_contrast_min)
            lit = keep

    b = roi_bgr[..., 0].astype(np.int16)
    rg_max = np.maximum(roi_bgr[..., 1], roi_bgr[..., 2]).astype(np.int16)
    pale = ((b - rg_max) >= cfg.blue_excess_min) & (b >= cfg.blue_excess_val_min)
    if cfg.blue_excess_contrast_min > 0 and pale.any():
        # A lit LED stands out from what's around it; blue sky reflected in glass or paint doesn't.
        lit |= pale & (_spot_contrast(v, cfg.bright_spot_frac, where=pale) >= cfg.blue_excess_contrast_min)
    else:
        lit |= pale

    mask = lit.astype(np.uint8) * 255
    if cfg.dilate_px > 0:
        k = 2 * cfg.dilate_px + 1
        mask = cv2.dilate(mask, np.ones((k, k), np.uint8))
    return mask


def bright_mask(crop_bgr: np.ndarray, cfg: FlashConfig) -> np.ndarray:
    """Small, near-white, very bright spots: light centres clipped by overexposure. uint8 0/255.

    Overexposed LEDs clip to white and lose their colour, so this ignores hue but keeps
    only low-saturation pixels (coloured lights, including amber indicators and red
    brake lights, are left to the colour checks). A white top-hat keeps only spots much
    brighter than their surroundings and smaller than bright_spot_frac of the box, so
    large bright areas (white or yellow paint in daylight, sky) don't count.
    """
    hsv = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2HSV)
    s, v = hsv[..., 1], hsv[..., 2]
    cand = (v >= cfg.bright_val_min) & (s <= cfg.bright_sat_max)
    bright = cand & (_spot_contrast(v, cfg.bright_spot_frac, where=cand) >= cfg.bright_contrast_min)
    return bright.astype(np.uint8) * 255


def change_mask(roi_bgr: np.ndarray, past_roi_bgr: np.ndarray, cfg: FlashConfig) -> np.ndarray:
    """Pixels whose brightness changed vs. an earlier ROI of the same track. uint8 0/255."""
    v_now = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)[..., 2]
    v_past = cv2.cvtColor(past_roi_bgr, cv2.COLOR_BGR2HSV)[..., 2]
    return (cv2.absdiff(v_now, v_past) >= cfg.diff_threshold).astype(np.uint8) * 255


def blank_other_vehicles(mask: np.ndarray, band: Box, own_box: Box, other_boxes: Sequence[Box],
                         roof_frac: float = 0.0, extend_up_frac: float = 0.0) -> None:
    """Zero lit pixels in this vehicle's roof band that belong to another vehicle (in place).

    A pixel inside another vehicle's box belongs to that vehicle when it is
    - above this vehicle's own box (in the band's extension above the roof), or
    - inside this box too, and the other vehicle is nearer the camera (its box
      reaches lower in the frame), so it hides whatever is behind it, or
    - (roof_frac > 0) inside both boxes, within the other vehicle's own roof band
      (top roof_frac of its box), and relatively closer to the other box's top than
      to this one's. A box is a rectangle, not a silhouette: a vehicle behind this one
      often shows in the upper part of this box, and its light bar is its own. Its roof
      band reaches extend_up_frac of its height above its box: light bars stick out of it.
    """
    bx0, by0, bx1, by1 = band
    own_top, own_bottom = own_box[1], own_box[3]
    own_h = max(1, own_bottom - own_top)
    for ox0, oy0, ox1, oy1 in other_boxes:
        ix0, ix1 = max(bx0, ox0), min(bx1, ox1)
        if ix0 >= ix1:
            continue
        other_is_nearer = oy1 > own_bottom
        top, bottom = max(by0, oy0), min(by1, oy1 if other_is_nearer else own_top)
        if top < bottom:
            mask[top - by0 : bottom - by0, ix0 - bx0 : ix1 - bx0] = 0
        if roof_frac <= 0 or other_is_nearer:
            continue
        oh = max(1, oy1 - oy0)
        r0 = max(by0, int(round(oy0 - extend_up_frac * oh)), own_top)
        r1 = min(by1, int(round(oy0 + roof_frac * oh)))
        if r0 >= r1:
            continue
        ys = np.arange(r0, r1)
        theirs = ys[(ys - oy0) / oh < (ys - own_top) / own_h]
        if theirs.size:
            mask[theirs - by0, ix0 - bx0 : ix1 - bx0] = 0


def blank_ignored(mask: np.ndarray, band: Box, frame_shape: tuple[int, ...],
                  regions: Sequence[tuple[float, float, float, float]]) -> None:
    """Zero the parts of a band's mask that fall inside ignored screen regions (in place)."""
    h, w = frame_shape[:2]
    bx0, by0, bx1, by1 = band
    for fx0, fy0, fx1, fy1 in regions:
        ix0, iy0 = max(bx0, int(fx0 * w)), max(by0, int(fy0 * h))
        ix1, iy1 = min(bx1, int(np.ceil(fx1 * w))), min(by1, int(np.ceil(fy1 * h)))
        if ix0 < ix1 and iy0 < iy1:
            mask[iy0 - by0 : iy1 - by0, ix0 - bx0 : ix1 - bx0] = 0
