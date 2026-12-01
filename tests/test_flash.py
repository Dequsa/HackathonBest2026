"""Synthetic-frame tests for the pure flash logic."""

from __future__ import annotations

import numpy as np
import pytest

from src.config import FlashConfig
from src.flash import FlashState, analyze_frame
from src.flash.temporal import count_transitions

FPS = 30.0
W, H = 640, 360
CAR = (200, 150, 440, 300)  # x0, y0, x1, y1
BLUE = (255, 60, 0)  # BGR, saturated bright blue
DIM = (90, 60, 50)


def make_frame(lit: bool, side: str = "both") -> np.ndarray:
    frame = np.full((H, W, 3), 40, np.uint8)
    x0, y0, x1, _ = CAR
    frame[y0:, x0:x1] = (70, 70, 70)  # car body
    left, right = (x0 + 30, y0 + 5, x0 + 110, y0 + 20), (x1 - 110, y0 + 5, x1 - 30, y0 + 20)
    for name, (a, b, c, d) in (("left", left), ("right", right)):
        on = lit and side in ("both", name)
        frame[b:d, a:c] = BLUE if on else DIM
    return frame


def run(frames: list[np.ndarray], cfg: FlashConfig) -> list:
    state = FlashState()
    return [analyze_frame(f, [CAR], [1], state, FPS, cfg) for f in frames]


def blink(hz: float, seconds: float, alternate: bool = False) -> list[np.ndarray]:
    period = FPS / hz
    out = []
    for i in range(int(seconds * FPS)):
        phase_on = (i % period) < period / 2
        if alternate:
            out.append(make_frame(True, "left" if phase_on else "right"))
        else:
            out.append(make_frame(phase_on))
    return out


@pytest.fixture
def cfg() -> FlashConfig:
    return FlashConfig()


def test_blinking_blue_is_detected(cfg: FlashConfig) -> None:
    results = run(blink(hz=3, seconds=2), cfg)
    assert results[-1].emergency_active
    v = results[-1].vehicles[0]
    assert 0.0 <= v.confidence <= 1.0
    assert v.lightbar_box is not None
    lx0, ly0, lx1, ly1 = v.lightbar_box
    assert CAR[0] <= lx0 < lx1 <= CAR[2] and ly0 < ly1


def test_alert_within_one_second(cfg: FlashConfig) -> None:
    results = run(blink(hz=3, seconds=2), cfg)
    first = next(i for i, r in enumerate(results) if r.emergency_active)
    assert first <= FPS


def test_alternating_left_right_is_detected(cfg: FlashConfig) -> None:
    results = run(blink(hz=3, seconds=2, alternate=True), cfg)
    assert results[-1].emergency_active
    assert results[-1].vehicles[0].verdict.lr_corr < 0


def test_steady_blue_is_ignored(cfg: FlashConfig) -> None:
    results = run([make_frame(True)] * 60, cfg)
    assert not any(r.emergency_active for r in results)


def test_no_lights_is_ignored(cfg: FlashConfig) -> None:
    results = run([make_frame(False)] * 60, cfg)
    assert not any(r.emergency_active for r in results)
    assert all(r.vehicles == [] for r in results)


def test_too_fast_flicker_is_ignored(cfg: FlashConfig) -> None:
    results = run(blink(hz=15, seconds=2), cfg)
    assert not results[-1].emergency_active


def test_count_transitions() -> None:
    assert count_transitions([0, 1, 0, 1, 0], 0.6, 0.4) == 4
    assert count_transitions([0.5] * 10, 0.6, 0.4) == 0
