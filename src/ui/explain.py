"""Why a vehicle alerts (or not): every stage's numbers next to its threshold, for the web UI.

Read-only: looks at the decider's / flash state's per-track memory after a frame was decided and
turns it into plain data. Mirrors the rules of src/classify/decision.py (decide_vehicle) and
src/flash/temporal.py (decide); it never changes a decision.

Per track: the vehicle box and roof band, the blue roof-light check, the whole-box brightness
check, the red + blue pass, CLIP (zero-shot, probe, reads, tier), the lightbar model, the siren,
the rule that decided, the confidence formula, and the light series of the last window
(roof total, left half, right half, whole-box brightness) for a sparkline.
"""

from __future__ import annotations

from typing import Any

from src.classify.decision import tier
from src.flash.color import roof_band
from src.flash.lightbar import vouches

MAX_TRACKS = 8  # alerting vehicles first, then CLIP suspects


def _r(x: float | None, n: int = 3) -> float | None:
    return None if x is None or x != x else round(float(x), n)


def _series(d: Any) -> list[float]:
    return [round(float(x), 4) for x in d] if d is not None else []


def verdict_checks(vd: Any, fcfg: Any, siren: bool) -> dict[str, Any] | None:
    """One flash verdict (src/flash/temporal.py) against the config limits."""
    if vd is None:
        return None
    min_cycles = min(fcfg.min_cycles, fcfg.siren_min_cycles) if siren else fcfg.min_cycles
    corr = _r(vd.lr_corr, 2)
    if corr is None:
        pattern = "one light / no left-right data"
    elif corr <= fcfg.antiphase_corr:
        pattern = f"left/right alternate (corr {corr:+.2f} <= {fcfg.antiphase_corr}): +{fcfg.antiphase_bonus} confidence"
    elif corr >= fcfg.hazard_sync_corr:
        pattern = (f"left/right in sync like hazards (corr {corr:+.2f} >= {fcfg.hazard_sync_corr}): "
                   f"-{fcfg.hazard_sync_penalty} confidence")
    else:
        pattern = f"left/right neither alternating nor in sync (corr {corr:+.2f})"
    return {
        "flashing": bool(vd.flashing), "confidence": _r(vd.confidence, 2),
        "checks": [
            {"name": "swing (on/off contrast)", "value": _r(vd.swing), "limit": f">= {fcfg.min_swing}",
             "ok": bool(vd.swing >= fcfg.min_swing)},
            {"name": "on/off cycles in the window", "value": _r(vd.cycles, 1),
             "limit": f">= {min_cycles}" + (" (siren)" if siren else ""), "ok": bool(vd.cycles >= min_cycles)},
            {"name": "flash rate", "value": _r(vd.hz, 1), "unit": "Hz",
             "limit": f"{fcfg.min_hz}..{fcfg.max_hz} Hz", "ok": bool(fcfg.min_hz <= vd.hz <= fcfg.max_hz)},
            {"name": "flash confidence", "value": _r(vd.confidence, 2), "limit": f">= {fcfg.min_confidence}",
             "ok": bool(vd.confidence >= fcfg.min_confidence)},
        ],
        "pattern": pattern,
    }


def _rule(reported: Any, blue: Any, red: Any, p: float | None, cc: Any, hint: Any, lb: Any) -> str:
    """Which branch of decide_vehicle (src/classify/decision.py) applies, in words."""
    t = tier(p, cc)
    vouched = lb is not None and vouches(hint, lb) and blue.active
    if t is None:
        if not blue.active:
            return "not flashing blue, and CLIP has not judged it yet"
        if cc.unknown_alerts:
            return "CLIP has not judged it yet (box too small / just became a suspect): blue flashing alone alerts"
        if vouched and lb.vouch_unknown:
            return "CLIP has not judged it yet, but the lightbar model has seen a lightbar on it often enough: it vouches"
        return "CLIP has not judged it yet: no alert until it does (classifier.unknown_alerts is off)"
    if t == "high":
        if red is not None and red.active:
            return f"CLIP is sure it is an emergency vehicle (p >= {cc.high}): red + blue lights count"
        if blue.active:
            return f"CLIP is sure it is an emergency vehicle (p >= {cc.high}): its blue lights flash"
        return f"CLIP says emergency vehicle (p >= {cc.high}), but no light flashes right now"
    if t == "low":
        return f"CLIP says plain vehicle (p < {cc.low}): never alerts, even if lights flash"
    if not cc.mid_alerts:
        if vouched and lb.vouch_mid:
            return f"CLIP is unsure ({cc.low} <= p < {cc.high}); the lightbar model vouched for it"
        return f"CLIP is unsure ({cc.low} <= p < {cc.high}): no alert (classifier.mid_alerts is off)"
    if reported is not None:
        return f"CLIP is unsure ({cc.low} <= p < {cc.high}): blue flashing with confidence >= {cc.mid_min_flash_conf} alerts"
    return f"CLIP is unsure and the blue flash confidence is below {cc.mid_min_flash_conf}"


def _box(b: Any) -> list[int] | None:
    return None if b is None else [int(x) for x in b]


def explain(result: Any, cfg: Any, frame_shape: tuple[int, ...], frame_idx: int, decider: Any = None,
            state: Any = None, hints: dict | None = None) -> dict[str, dict[str, Any]]:
    """{track id: detail} for the alerting vehicles and the CLIP suspects of this frame.
    decider: EmergencyDecider (classifier on) or None with `state`: FlashState (flash only)."""
    tracks = {v.track_id: v for v in result.all_tracks}
    alerting = {v.track_id: v for v in result.vehicles}
    p_of = decider.p_emergency if decider is not None else (lambda _t: None)
    cc = cfg.classifier
    ids = list(alerting)
    if decider is not None:
        ids += [t for t in tracks if t not in alerting and tier(p_of(t), cc) in ("mid", "high")]
    flash_state = decider.blue_state if decider is not None else state
    fcfg = decider.blue_cfg if decider is not None else cfg.flash
    red_by_id = getattr(decider, "last_red", {}) if decider is not None else {}
    lb = cfg.lightbar if hints is not None else None
    siren = bool(getattr(result, "siren", False))

    out: dict[str, dict[str, Any]] = {}
    for tid in ids[:MAX_TRACKS]:
        blue = tracks.get(tid)
        if blue is None:
            continue
        reported = alerting.get(tid)
        shown = reported or blue
        red = red_by_id.get(tid)
        p = p_of(tid)
        hint = (hints or {}).get(tid)
        h = flash_state.tracks.get(tid) if flash_state is not None else None
        d: dict[str, Any] = {
            "id": int(tid), "alerting": reported is not None,
            "confidence": _r(reported.confidence, 3) if reported is not None else None,
            "box": _box(blue.box), "roof_band": _box(roof_band(blue.box, frame_shape, fcfg)),
            "lightbar": _box(shown.lightbar_box), "lightbar_src": "model" if shown.model_lightbar else "pixels",
            "source": shown.source,
            "blue": verdict_checks(blue.verdict, fcfg, siren),
            "bright": verdict_checks(blue.bright_verdict, fcfg, siren),
            "blue_seen": bool(blue.blue_seen),
            "red": verdict_checks(red.verdict, decider.red_cfg, siren) if red is not None else None,
            "siren": siren,
            "rule": _rule(reported, blue, red, p, cc, hint, lb) if decider is not None else
                    ("flash logic only (classifier off): the flashing verdict decides" if reported is not None
                     else "not flashing"),
        }
        if decider is not None:
            d["clip"] = {"p": _r(p, 2), "zero_shot": _r(decider.p.get(tid), 2), "probe": _r(decider.p_probe.get(tid), 2),
                         "reads": int(decider.reads.get(tid, 0)), "tier": tier(p, cc), "high": cc.high, "low": cc.low,
                         "min_reads_high": cc.min_reads_high, "probe_blend": cc.probe_blend}
        if hint is not None and lb is not None:
            d["lightbar_model"] = {"found": hint.rel_box is not None, "score": _r(hint.score, 2),
                                   "checks": int(hint.checks), "misses": int(hint.misses),
                                   "age_frames": int(frame_idx - hint.frame_idx),
                                   "vouches": bool(vouches(hint, lb)), "min_score": lb.vouch_min_score,
                                   "min_hits": lb.vouch_min_hits}
        if reported is not None:
            src = red if (red is not None and red.active and tier(p, cc) == "high") else blue
            formula = f"flash {src.confidence:.2f}" + (f" x CLIP {p:.2f}" if p is not None else "")
            base = min(1.0, src.confidence * p) if p is not None else src.confidence
            if siren and not cfg.siren.affects_decision and cfg.siren.confidence_bonus > 0:
                formula += f" + siren {cfg.siren.confidence_bonus:.2f}"  # src/audio/listener.py show_siren
                base = min(1.0, base + cfg.siren.confidence_bonus)
            if abs(base - reported.confidence) > 0.005:  # a filter or the lightbar model adjusted it
                formula += " (adjusted)"
            d["formula"] = f"{formula} = {reported.confidence:.2f}"
        # The light curve of the colour check that sees more: blue only, or red + blue (red pass)
        red_h = decider.red_state.tracks.get(tid) if (red is not None and decider.red_state is not None) else None
        use_red = red_h is not None and red.verdict.swing > blue.verdict.swing
        lights = red_h if use_red else h
        if lights is not None:
            d["series_of"] = "red + blue" if use_red else "blue"
            d["series"] = {"roof": _series(lights.scores), "left": _series(lights.left),
                           "right": _series(lights.right), "bright": _series(h.bright if h is not None else None)}
        out[str(tid)] = d
    return out
