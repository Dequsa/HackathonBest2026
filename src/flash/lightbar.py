"""Pure helpers for the optional lightbar model: crop geometry and evidence fusion.

The model itself runs in src/detect/lightbar.py (async, usually on the NPU). Its answers
reach the flash logic as `LightbarHint`s keyed by track id. A hint stores the lightbar
box *relative to the vehicle crop*, so it follows the vehicle when the box moves.
"""

from __future__ import annotations

from dataclasses import dataclass

from src.config import LightbarConfig
from src.flash.color import Box

RelBox = tuple[float, float, float, float]  # fractions of the crop box, 0..1


@dataclass(frozen=True)
class LightbarHint:
    rel_box: RelBox | None  # None = model looked and found no lightbar
    score: float            # best lightbar score in [0, 1]; 0 when none found
    frame_idx: int          # frame the crop was taken from
    checks: int = 1         # how many model answers so far for this track
    misses: int = 0         # ... of which found no lightbar


def crop_box(box: Box, frame_shape: tuple[int, ...], cfg: LightbarConfig) -> Box | None:
    """Vehicle box extended upwards and padded, clipped to the frame. Same at train and run time."""
    h_img, w_img = frame_shape[:2]
    x0, y0, x1, y1 = box
    bw, bh = x1 - x0, y1 - y0
    m = cfg.crop_margin_frac
    cx0 = max(0, int(round(x0 - m * bw)))
    cx1 = min(w_img, int(round(x1 + m * bw)))
    cy0 = max(0, int(round(y0 - (cfg.crop_extend_up_frac + m) * bh)))
    cy1 = min(h_img, int(round(y1 + m * bh)))
    if cx1 - cx0 < 4 or cy1 - cy0 < 4:
        return None
    return cx0, cy0, cx1, cy1


def to_rel(lb: Box, crop: Box) -> RelBox:
    """Frame-pixel lightbar box -> fractions of the crop."""
    cx0, cy0, cx1, cy1 = crop
    cw, ch = max(1, cx1 - cx0), max(1, cy1 - cy0)
    return ((lb[0] - cx0) / cw, (lb[1] - cy0) / ch, (lb[2] - cx0) / cw, (lb[3] - cy0) / ch)


def from_rel(rel: RelBox, crop: Box) -> Box:
    """Fractions of a (current) crop -> frame-pixel box."""
    cx0, cy0, cx1, cy1 = crop
    cw, ch = cx1 - cx0, cy1 - cy0
    return (
        int(round(cx0 + rel[0] * cw)),
        int(round(cy0 + rel[1] * ch)),
        int(round(cx0 + rel[2] * cw)),
        int(round(cy0 + rel[3] * ch)),
    )


def merge_hint(old: LightbarHint | None, new: LightbarHint) -> LightbarHint:
    """Accumulate check/miss counters across model answers for one track."""
    if old is None:
        return new
    return LightbarHint(
        new.rel_box,
        new.score,
        new.frame_idx,
        checks=old.checks + 1,
        misses=old.misses + (1 if new.rel_box is None else 0),
    )


def fresh(hint: LightbarHint | None, frame_idx: int, fps: float, cfg: LightbarConfig) -> LightbarHint | None:
    """Drop hints older than hint_ttl_s."""
    if hint is None or frame_idx - hint.frame_idx > cfg.hint_ttl_s * fps:
        return None
    return hint


def fuse_confidence(flash_conf: float, hint: LightbarHint | None, cfg: LightbarConfig) -> float:
    """Blend flash confidence with the model. The model assists the flash heuristic: a found
    lightbar can only raise the confidence; a miss lowers it only if no_lightbar_penalty > 0."""
    if hint is None:
        return flash_conf
    if hint.rel_box is not None:
        conf = max(flash_conf, (1.0 - cfg.fusion_weight) * flash_conf + cfg.fusion_weight * hint.score)
    elif cfg.no_lightbar_penalty > 0 and hint.misses >= cfg.min_checks_for_penalty:
        conf = flash_conf - cfg.no_lightbar_penalty
    else:
        conf = flash_conf
    return float(min(1.0, max(0.0, conf)))


def vouches(hint: LightbarHint | None, cfg: LightbarConfig) -> bool:
    """The model has seen a lightbar on this track often and surely enough to vouch for it
    when CLIP cannot judge the vehicle (p unknown or 'mid'). Never used to veto anything."""
    if hint is None or hint.rel_box is None or hint.score < cfg.vouch_min_score:
        return False
    return hint.checks - hint.misses >= cfg.vouch_min_hits
