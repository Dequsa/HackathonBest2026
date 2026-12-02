"""Turn one frame's flash analysis into a human-readable explanation for the UI.

Read-only: uses the FrameResult and FlashState the pipeline already produced, plus the
roof-band crop, so the UI can show *why* a vehicle is (not) flagged instead of just a box.
"""

from __future__ import annotations

import base64
from typing import Any

import cv2
import numpy as np

from src.config import FlashConfig
from src.flash import FlashState, FrameResult, VehicleResult
from src.flash.color import bright_mask, emergency_color_mask, extract_roi, roof_band

TRACE_LEN = 90
THUMB_H = 84


def pick_focus(result: FrameResult) -> VehicleResult | None:
    """The vehicle worth explaining: the strongest active one, else the most 'flashy' track."""
    if result.vehicles:
        return max(result.vehicles, key=lambda v: v.confidence)
    if result.all_tracks:
        return max(result.all_tracks, key=lambda v: v.verdict.swing)
    return None


def _check(name: str, value: float, need: str, ok: bool, unit: str = "") -> dict[str, Any]:
    return {"name": name, "value": round(float(value), 2), "need": need, "ok": bool(ok), "unit": unit}


def _reason(v: VehicleResult, cfg: FlashConfig, siren: bool) -> str:
    d = v.verdict
    need_cycles = min(cfg.min_cycles, cfg.siren_min_cycles) if siren else cfg.min_cycles
    if v.active:
        how = "lights alternate left/right" if d.lr_corr <= cfg.antiphase_corr else "light pulses in rhythm"
        return f"Flashing: {d.cycles:.1f} cycles at {d.hz:.1f} Hz, {how}."
    if d.swing < cfg.min_swing:
        return "Not flashing: the roof light barely changes, so it is static (sky, sign, parked lights)."
    if d.cycles < need_cycles:
        return f"Waiting: only {d.cycles:.1f} flash cycles seen, need {need_cycles:g} before alerting."
    if not (cfg.min_hz <= d.hz <= cfg.max_hz):
        return f"Rejected: {d.hz:.1f} Hz is outside the {cfg.min_hz:g}-{cfg.max_hz:g} Hz emergency rhythm."
    if d.lr_corr >= cfg.hazard_sync_corr:
        return "Rejected: both sides pulse in sync, which looks like hazard lights."
    return "Not confident enough yet."


def _b64(img: np.ndarray) -> str | None:
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 80])
    return base64.b64encode(buf.tobytes()).decode() if ok else None


def _fit(img: np.ndarray) -> np.ndarray:
    h, w = img.shape[:2]
    return cv2.resize(img, (max(1, int(w * THUMB_H / max(h, 1))), THUMB_H), interpolation=cv2.INTER_NEAREST)


def _views(frame: np.ndarray, v: VehicleResult, cfg: FlashConfig) -> dict[str, str | None]:
    """What each stage sees for this vehicle: roof crop, blue-light mask, brightness mask."""
    out: dict[str, str | None] = {"roof": None, "blue": None, "bright": None}
    band = roof_band(v.box, frame.shape, cfg)
    if band is not None:
        roi = extract_roi(frame, band, cfg)
        if roi.size:
            mask = np.zeros_like(roi)
            mask[emergency_color_mask(roi, cfg) > 0] = (255, 255, 0)  # cyan on black, as in debug_ui
            out["roof"], out["blue"] = _b64(_fit(roi)), _b64(_fit(mask))
    x0, y0, x1, y1 = v.box
    crop = frame[max(0, y0):y1, max(0, x0):x1]
    if crop.size:
        crop = cv2.resize(crop, (cfg.roi_size[0] * 2, cfg.roi_size[1] * 2), interpolation=cv2.INTER_AREA)
        tint = crop.copy()
        tint[bright_mask(crop, cfg) > 0] = (255, 0, 255)  # magenta, as debug_ui's bright layer
        out["bright"] = _b64(_fit(tint))
    return out


def _stages(result: FrameResult, v: VehicleResult | None, clip_p: float | None, cfg: FlashConfig) -> list[dict]:
    """The pipeline as a strip of stages; `on` marks the ones backing the current alert."""
    bv = v.bright_verdict if v else None
    return [
        {"name": "YOLO", "info": f"{len(result.all_tracks)} vehicles", "on": bool(result.all_tracks)},
        {"name": "Tracker", "info": f"#{v.track_id}" if v else "-", "on": v is not None},
        {"name": "Blue mask", "info": f"{v.verdict.cycles:.1f} cyc" if v else "-",
         "on": bool(v and v.source in ("blue", "blue+bright"))},
        {"name": "Brightness", "info": f"{bv.cycles:.1f} cyc" if bv else "-",
         "on": bool(v and v.source in ("bright", "blue+bright"))},
        {"name": "CLIP", "info": "-" if clip_p is None else f"p={clip_p:.2f}", "on": bool(clip_p is not None and clip_p >= 0.5)},
        {"name": "Siren", "info": "heard" if result.siren else "-", "on": result.siren},
        {"name": "Decision", "info": "ALERT" if result.emergency_active else "clear", "on": result.emergency_active},
    ]


def explain(frame: np.ndarray, result: FrameResult, state: FlashState, cfg: FlashConfig,
            clip_p: dict[int, float] | None = None) -> dict[str, Any]:
    """Call before drawing on `frame`, so the crop is the clean image."""
    tracks = [{"id": v.track_id, "active": v.active, "swing": round(v.verdict.swing, 3)}
              for v in sorted(result.all_tracks, key=lambda v: -v.verdict.swing)[:6]]
    v = pick_focus(result)
    p = None if (v is None or clip_p is None) else clip_p.get(v.track_id)
    out: dict[str, Any] = {"siren": result.siren, "tracks": tracks, "focus": None,
                           "stages": _stages(result, v, p, cfg)}
    if v is None:
        return out
    d, hist = v.verdict, state.tracks.get(v.track_id)
    need_cycles = min(cfg.min_cycles, cfg.siren_min_cycles) if result.siren else cfg.min_cycles
    out["focus"] = {
        "id": v.track_id, "active": v.active, "source": v.source, "confidence": round(v.confidence, 2),
        "reason": _reason(v, cfg, result.siren),
        "checks": [
            _check("Brightness swing", d.swing, f"≥ {cfg.min_swing:g}", d.swing >= cfg.min_swing),
            _check("Flash cycles", d.cycles, f"≥ {need_cycles:g}", d.cycles >= need_cycles),
            _check("Rhythm", d.hz, f"{cfg.min_hz:g}–{cfg.max_hz:g}", cfg.min_hz <= d.hz <= cfg.max_hz, "Hz"),
            _check("Left/right sync", d.lr_corr, f"≤ {cfg.antiphase_corr:g} = alternating",
                   d.lr_corr < cfg.hazard_sync_corr),
        ],
        "trace": [round(float(x), 4) for x in list(hist.scores)[-TRACE_LEN:]] if hist else [],
        "left": [round(float(x), 4) for x in list(hist.left)[-TRACE_LEN:]] if hist else [],
        "right": [round(float(x), 4) for x in list(hist.right)[-TRACE_LEN:]] if hist else [],
        "views": _views(frame, v, cfg),
        "clip_p": None if p is None else round(float(p), 2),
        "bright": None if v.bright_verdict is None else {
            "swing": round(v.bright_verdict.swing, 3), "cycles": round(v.bright_verdict.cycles, 1),
            "hz": round(v.bright_verdict.hz, 1), "flashing": v.bright_verdict.flashing},
        "blue_seen": v.blue_seen,
    }
    return out
