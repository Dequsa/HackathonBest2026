"""Temporal flashing decision over a short window of per-frame light scores."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from src.config import FlashConfig


@dataclass(frozen=True)
class FlashVerdict:
    flashing: bool
    confidence: float
    swing: float
    cycles: float
    hz: float
    lr_corr: float
    sharpness: float = 0.0  # mean size of the biggest frame-to-frame steps / swing (1 = instant on/off)
    off_ratio: float = 0.0  # 10th percentile / 90th percentile: 0 = goes dark, high = never off


def count_transitions(series: Sequence[float], on_frac: float, off_frac: float,
                      pct: float = 0.0) -> int:
    """On/off edges, with hysteresis between off_frac and on_frac of the window range.

    pct > 0: the range runs from the (100 - pct)th to the pct-th percentile instead of
    min..max, so one very strong flash doesn't lift the 'on' level above all the others."""
    arr = np.asarray(series, dtype=np.float32)
    if pct > 0:
        lo, hi = float(np.percentile(arr, 100 - pct)), float(np.percentile(arr, pct))
    else:
        lo, hi = float(arr.min()), float(arr.max())
    span = hi - lo
    if span <= 0:
        return 0
    on_t, off_t = lo + on_frac * span, lo + off_frac * span
    state: bool | None = None
    edges = 0
    for x in arr:
        if x >= on_t:
            new = True
        elif x <= off_t:
            new = False
        else:
            continue
        if state is not None and new != state:
            edges += 1
        state = new
    return edges


def lr_correlation(left: Sequence[float], right: Sequence[float]) -> float:
    """Pearson correlation of left/right halves. -1 = anti-phase (good), +1 = in sync (hazards)."""
    l = np.asarray(left, dtype=np.float32)
    r = np.asarray(right, dtype=np.float32)
    if len(l) < 3 or l.std() < 1e-6 or r.std() < 1e-6:
        return 0.0
    return float(np.corrcoef(l, r)[0, 1])


def step_sharpness(arr: np.ndarray, transitions: int) -> float:
    """How abruptly the signal switches: the mean of its `transitions` largest frame-to-frame
    jumps, as a share of its full swing. A real LED goes on/off within a frame or two (~1);
    a sky or paint reflection drifts in and out as the car moves (small)."""
    swing = float(arr.max() - arr.min())
    if swing <= 0 or len(arr) < 2:
        return 0.0
    steps = np.sort(np.abs(np.diff(arr)))[::-1][: max(1, transitions)]
    return float(min(1.0, steps.mean() / swing))


def off_ratio(arr: np.ndarray) -> float:
    """10th percentile / 90th percentile of the light series. A real strobe goes dark between
    flashes, so this is ~0; shaken blue paint never turns off, so the ratio stays high
    (e.g. 0.020/0.028 = 0.7)."""
    if arr.size == 0:
        return 0.0
    low = float(np.percentile(arr, 10))
    high = float(np.percentile(arr, 90))
    return low / high if high > 0 else 0.0


def decide(
    scores: Sequence[float],
    left: Sequence[float],
    right: Sequence[float],
    fps: float,
    cfg: FlashConfig,
    siren: bool = False,
) -> FlashVerdict:
    """Flashing verdict for one track. `siren` (heard on the audio track) lowers the
    required cycle count and adds a confidence bonus; it cannot make a still light flash."""
    n = len(scores)
    min_cycles = min(cfg.min_cycles, cfg.siren_min_cycles) if siren else cfg.min_cycles
    if n < cfg.min_samples:
        return FlashVerdict(False, 0.0, 0.0, 0.0, 0.0, 0.0)

    # Alternating left/right lights keep the total roughly constant, so also look at
    # each half on its own and use whichever series swings the most.
    candidates = [np.asarray(s, dtype=np.float32) for s in (scores, left, right) if len(s) == n]
    arr = max(candidates, key=lambda a: float(a.max() - a.min()))
    swing = float(arr.max() - arr.min())
    cycles = count_transitions(arr, cfg.hysteresis_on, cfg.hysteresis_off, cfg.hysteresis_pct) / 2.0
    duration = n / fps
    hz = cycles / duration if duration > 0 else 0.0
    corr = lr_correlation(left, right)
    sharp = step_sharpness(arr, int(round(2 * cycles)))
    off = off_ratio(arr)

    if cfg.min_step_sharpness > 0 and sharp < cfg.min_step_sharpness:
        return FlashVerdict(False, 0.0, swing, cycles, hz, corr, sharp, off)  # drifting, not switching
    if swing < cfg.min_swing or cycles < min_cycles or not (cfg.min_hz <= hz <= cfg.max_hz):
        return FlashVerdict(False, 0.0, swing, cycles, hz, corr, sharp, off)

    # A real light goes (nearly) dark between flashes; shaken paint stays lit at all times.
    if cfg.max_off_ratio > 0 and (float(np.percentile(arr, 90)) <= 0
                                  or off > cfg.max_off_ratio):
        return FlashVerdict(False, 0.0, swing, cycles, hz, corr, sharp, off)

    # Base confidence: half from swing strength, half from cycle count (each saturates at 1).
    swing_part = min(1.0, swing / (cfg.swing_saturation * cfg.min_swing))
    cycle_part = min(1.0, cycles / (min_cycles + 1))
    conf = 0.5 * swing_part + 0.5 * cycle_part
    if corr <= cfg.antiphase_corr:
        conf += cfg.antiphase_bonus
    elif corr >= cfg.hazard_sync_corr:
        conf -= cfg.hazard_sync_penalty
    if siren:
        conf += cfg.siren_conf_bonus
    conf = float(np.clip(conf, 0.0, 1.0))
    return FlashVerdict(conf >= cfg.min_confidence, conf, swing, cycles, hz, corr, sharp, off)
