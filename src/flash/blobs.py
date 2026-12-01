"""Blob extraction -> lightbar box. Pure functions."""

from __future__ import annotations

import cv2
import numpy as np

from src.flash.color import Box


def blobs_bbox(mask: np.ndarray, min_area: int) -> Box | None:
    """Union bounding box of all connected components >= min_area (mask coords)."""
    n, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    boxes = [
        (x, y, x + w, y + h)
        for x, y, w, h, area in stats[1:]  # skip background label 0
        if area >= min_area
    ]
    if not boxes:
        return None
    xs0, ys0, xs1, ys1 = zip(*boxes)
    return min(xs0), min(ys0), max(xs1), max(ys1)


def roi_to_frame(box: Box, band: Box, roi_size: tuple[int, int]) -> Box:
    """Map a box in resized-ROI coordinates back to original frame pixels."""
    bx0, by0, bx1, by1 = band
    sx = (bx1 - bx0) / roi_size[0]
    sy = (by1 - by0) / roi_size[1]
    x0, y0, x1, y1 = box
    return (
        int(round(bx0 + x0 * sx)),
        int(round(by0 + y0 * sy)),
        int(round(bx0 + x1 * sx)),
        int(round(by0 + y1 * sy)),
    )
