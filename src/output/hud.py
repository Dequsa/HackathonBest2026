"""Video overlay (HUD): everything the jury scores, drawn on every output frame.

Top bar     EMERGENCY ACTIVE / CLEAR, whole-pipeline FPS, frame number and time,
            time to first alert (TTAL), siren, which Intel device runs which model.
Per vehicle red box + "EMERGENCY <confidence>" (the JSON value) + the reason:
            flash rate (Hz), on/off cycles, left/right correlation, light source, CLIP p.
            Blue box = lightbar_box_2d, tagged "model" (our lightbar net) or "pixels".
Suspects    vehicles CLIP has looked at but that do not alert: thin box + p in the tier colour.
Bottom bar  the exact JSONL record written for this frame.

Drawing only: the JSONL, the decisions and the FPS measurement do not depend on it.
Works on BGR and BGRx frames (the DL Streamer callback draws into BGRx).
"""

from __future__ import annotations

import json
from typing import Any, Callable

import cv2
import numpy as np

from src.flash import FrameResult, VehicleResult

FONT = cv2.FONT_HERSHEY_SIMPLEX
RED = (40, 40, 255)
GREEN = (80, 220, 80)
BLUE = (255, 140, 0)
ORANGE = (0, 165, 255)
GREY = (170, 170, 170)
WHITE = (255, 255, 255)
YELLOW = (0, 230, 255)
TIER_COLORS = {"high": RED, "mid": ORANGE, "low": GREY}


def _bar(frame: np.ndarray, y0: int, y1: int) -> None:
    """Darken a full-width strip (to 1/4) so the text stays readable; in place, integer only."""
    y0, y1 = max(0, y0), min(frame.shape[0], y1)
    if y1 > y0:
        strip = frame[y0:y1]
        np.right_shift(strip, 2, out=strip)


def _text(frame: np.ndarray, text: str, org: tuple[int, int], scale: float, color: tuple[int, int, int],
          thick: int = 1, bg: bool = False) -> int:
    """Draw text (optionally on a dark box); returns the x after it."""
    (tw, th), base = cv2.getTextSize(text, FONT, scale, thick)
    x, y = org
    if bg:
        cv2.rectangle(frame, (x - 2, y - th - 3), (x + tw + 2, y + base), (20, 20, 20), -1)
    cv2.putText(frame, text, (x, y), FONT, scale, color, thick, cv2.LINE_8)  # LINE_AA cost ms on the laptop
    return x + tw


def _why(v: VehicleResult) -> str:
    """Why this vehicle alerts: the flash numbers of the check that fired."""
    verdict = v.verdict if v.verdict.flashing or v.bright_verdict is None else v.bright_verdict
    parts = [f"{verdict.hz:.1f} Hz", f"{verdict.cycles:.1f} cyc"]
    if verdict.lr_corr == verdict.lr_corr:  # not NaN
        parts.append(f"L/R {verdict.lr_corr:+.2f}")
    if v.source:
        parts.append(v.source)
    return "  ".join(parts)


class Hud:
    def __init__(self, src_fps: float, devices: str = "",
                 p_of: Callable[[int], float | None] | None = None,
                 tier_of: Callable[[float | None], str | None] | None = None,
                 show_json: bool = True, draw_suspects: bool = True) -> None:
        """p_of / tier_of: CLIP p_emergency per track id and its tier (EmergencyDecider);
        None when the classifier is off."""
        self.src_fps = src_fps or 30.0
        self.devices = devices
        self.p_of, self.tier_of = p_of, tier_of
        self.show_json, self.draw_suspects = show_json, draw_suspects
        self.frame_idx = 0
        self.first_alert: int | None = None

    def draw(self, frame: np.ndarray, result: FrameResult, record: dict[str, Any] | None,
             fps: float | None, draw_all_tracks: bool = False) -> None:
        idx = self.frame_idx
        self.frame_idx += 1
        if result.emergency_active and self.first_alert is None:
            self.first_alert = idx
        h, w = frame.shape[:2]
        s = max(0.4, min(1.4, min(h, w) / 720))  # text scale follows the frame size (portrait too)
        line = int(26 * s)
        thick = max(1, int(2 * s))

        # Bottom bar first (its height keeps the labels above it): this frame's JSONL record.
        json_lines: list[str] = []
        if self.show_json and record is not None:
            js = "JSON " + json.dumps(record, separators=(",", ":"))
            per_line = max(20, int((w - 12) / max(1, cv2.getTextSize("0", FONT, 0.4 * s, 1)[0][0])))
            json_lines = [js[i:i + per_line] for i in range(0, len(js), per_line)][:3]
            if len(js) > 3 * per_line:
                json_lines[-1] = json_lines[-1][:-3] + "..."
        bottom = h - len(json_lines) * int(18 * s) - (int(6 * s) if json_lines else 0)

        alerting = {v.track_id for v in result.vehicles}
        for v in result.all_tracks:
            if v.track_id in alerting:
                continue
            p = self.p_of(v.track_id) if self.p_of else None
            t = self.tier_of(p) if (self.tier_of and p is not None) else None
            if self.draw_suspects and t in ("mid", "high"):  # 'low' = plain cars: no label, less clutter
                cv2.rectangle(frame, v.box[:2], v.box[2:], TIER_COLORS[t], 1)
                _text(frame, f"CLIP {p:.2f}", (v.box[0] + 2, min(bottom - 4, v.box[3] + int(16 * s))),
                      0.45 * s, TIER_COLORS[t], 1, bg=True)
            elif draw_all_tracks:
                cv2.rectangle(frame, v.box[:2], v.box[2:], GREY, 1)

        for v in result.vehicles:
            x0, y0, x1, y1 = v.box
            cv2.rectangle(frame, (x0, y0), (x1, y1), RED, max(2, int(3 * s)))
            p = self.p_of(v.track_id) if self.p_of else None
            title = f"EMERGENCY {v.confidence:.2f}" + (f"  CLIP {p:.2f}" if p is not None else "")
            why = _why(v)
            tw = max(cv2.getTextSize(title, FONT, 0.55 * s, thick)[0][0], cv2.getTextSize(why, FONT, 0.45 * s, 1)[0][0])
            tx = max(2, min(x0, w - tw - 4))
            top = y0 if v.lightbar_box is None else min(y0, v.lightbar_box[1])  # above a bar that sticks out
            ty = top - int(8 * s) - line if top > 4 * line else min(y1 + line, bottom - int(24 * s))
            _text(frame, title, (tx, ty), 0.55 * s, RED, thick, bg=True)
            _text(frame, why, (tx, ty + int(20 * s)), 0.45 * s, WHITE, 1, bg=True)
            if v.lightbar_box is not None:
                lx0, ly0, lx1, ly1 = v.lightbar_box
                cv2.rectangle(frame, (lx0, ly0), (lx1, ly1), BLUE, max(2, int(2 * s)))
                tag = "lightbar: model" if v.model_lightbar else "lightbar: pixels"
                gw = cv2.getTextSize(tag, FONT, 0.4 * s, 1)[0][0]
                gx = lx1 + 4 if lx1 + 4 + gw < w else max(2, lx0 - gw - 4)
                _text(frame, tag, (gx, max(int(12 * s), ly0 + int(12 * s))), 0.4 * s, BLUE, 1, bg=True)

        # Top bar: status, FPS, time, TTAL, siren, devices; items wrap to a new line at the edge.
        items: list[tuple[str, float, tuple[int, int, int], int]] = [
            ("EMERGENCY ACTIVE" if result.emergency_active else "CLEAR", 0.75 * s,
             RED if result.emergency_active else GREEN, thick)]
        if result.emergency_active:
            n = len(result.vehicles)
            items.append((f"{n} vehicle{'s' if n != 1 else ''}", 0.6 * s, RED, 1))
        if fps is not None:
            items.append((f"Pipeline FPS {fps:.1f}", 0.6 * s, YELLOW, thick))
        items.append((f"frame {idx}  {idx / self.src_fps:.2f} s", 0.5 * s, WHITE, 1))
        items.append(("first alert: -" if self.first_alert is None else
                      f"first alert {self.first_alert / self.src_fps:.2f} s (frame {self.first_alert})",
                      0.5 * s, GREY if self.first_alert is None else ORANGE, 1))
        if result.siren:
            items.append(("SIREN HEARD", 0.5 * s, BLUE, thick))
        if self.devices:
            items.append((self.devices, 0.45 * s, GREY, 1))
        gap = int(14 * s)
        placed, x, y = [], 10, line
        for text, scale, color, t in items:
            tw = cv2.getTextSize(text, FONT, scale, t)[0][0]
            if x > 10 and x + tw > w - 6:
                x, y = 10, y + line
            placed.append((text, (x, y), scale, color, t))
            x += tw + gap
        _bar(frame, 0, y + int(10 * s))
        for text, org, scale, color, t in placed:
            _text(frame, text, org, scale, color, t)

        if json_lines:
            _bar(frame, bottom, h)
            color = GREEN if record and record.get("emergency_active") else GREY
            for i, part in enumerate(json_lines):
                _text(frame, part, (6, bottom + int(14 * s) + i * int(18 * s)), 0.4 * s, color, 1)


def make_hud(cfg: Any, src_fps: float, decider: Any = None, lightbar: Any = None, siren: bool = False,
             detector_device: str | None = None) -> Hud:
    """The HUD every runner draws: CLIP p from the decider (if any), devices from the config."""
    p_of = tier_of = None
    if decider is not None:
        from src.classify.decision import tier

        p_of = decider.p_emergency
        tier_of = lambda p: tier(p, cfg.classifier)  # noqa: E731
    return Hud(src_fps, devices_label(cfg, detector_device, lightbar, siren), p_of, tier_of,
               show_json=cfg.output.show_json, draw_suspects=cfg.classifier.show_scores)


def devices_label(cfg: Any, detector_device: str | None = None, lightbar: Any = None,
                  siren: bool = False) -> str:
    """'YOLO GPU  CLIP NPU  lightbar NPU  siren CPU': config after the runner's overrides;
    lightbar = the loaded stage (its real device after a CPU fallback); siren = audio is in use."""
    parts = [f"YOLO {detector_device or cfg.detector.device}"]
    if cfg.classifier.enabled:
        parts.append(f"CLIP {cfg.classifier.device}")
    if lightbar is not None:
        parts.append(f"lightbar {lightbar.cfg.device}")
    if siren:
        parts.append(f"siren {cfg.siren.device}")
    return "  ".join(parts)
