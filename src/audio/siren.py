"""Turn noisy per-window siren scores into a stable 'siren heard' flag. Pure logic, no I/O."""

from __future__ import annotations

from dataclasses import dataclass

from src.config import SirenConfig


@dataclass
class SirenState:
    heard: bool = False
    score: float = 0.0             # latest raw score (for overlay/debug)
    last_strong_t: float | None = None  # time of the last score >= on_threshold


def update_siren(state: SirenState, score: float, t: float, cfg: SirenConfig) -> bool:
    """Feed one classifier score taken at time t (seconds). Returns the new 'heard' flag.

    Hysteresis + hold: sirens fade in and out (wail troughs, traffic noise, the vehicle
    passing), so one weak window must not drop the flag. It turns on at on_threshold and
    turns off only once the score is below off_threshold and hold_s has passed since
    the last strong score.
    """
    state.score = score
    if score >= cfg.on_threshold:
        state.heard, state.last_strong_t = True, t
    elif state.heard:
        held = state.last_strong_t is not None and t - state.last_strong_t <= cfg.hold_s
        state.heard = score >= cfg.off_threshold or held
    return state.heard
