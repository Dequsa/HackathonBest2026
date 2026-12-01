"""Stable lightbar box: accumulation over a flash cycle + smoothing."""

from __future__ import annotations

import numpy as np

from src.config import FlashConfig
from src.flash import FlashState, analyze_frame
from src.flash.lightbar_box import LightbarAccumulator
from tests.test_flash import CAR, FPS, blink

W, H = 96, 32
LEFT = (10, 5, 30, 12)
RIGHT = (66, 5, 86, 12)


def lit(*boxes: tuple[int, int, int, int]) -> np.ndarray:
    m = np.zeros((H, W), np.uint8)
    for x0, y0, x1, y1 in boxes:
        m[y0:y1, x0:x1] = 255
    return m


def test_alternating_lamps_give_whole_bar() -> None:
    acc = LightbarAccumulator(window=30, min_hits=2, smooth=1.0)
    box = None
    for i in range(20):
        box = acc.update(lit(LEFT) if (i // 3) % 2 == 0 else lit(RIGHT))
    assert box == (LEFT[0], LEFT[1], RIGHT[2], RIGHT[3])


def test_box_survives_dark_phase() -> None:
    acc = LightbarAccumulator(window=30, min_hits=2, smooth=1.0)
    for _ in range(4):
        acc.update(lit(LEFT, RIGHT))
    for _ in range(5):  # lamps off for a few frames
        assert acc.update(lit()) == (LEFT[0], LEFT[1], RIGHT[2], RIGHT[3])


def test_one_off_glint_is_ignored() -> None:
    acc = LightbarAccumulator(window=30, min_hits=2, smooth=1.0)
    for _ in range(4):
        acc.update(lit(LEFT))
    acc.update(lit(LEFT, (80, 25, 90, 30)))  # single-frame reflection far away
    assert acc.box == (LEFT[0], LEFT[1], LEFT[2], LEFT[3])


def test_box_clears_after_window_without_light() -> None:
    acc = LightbarAccumulator(window=5, min_hits=2, smooth=1.0)
    for _ in range(3):
        acc.update(lit(LEFT))
    for _ in range(5):
        acc.update(lit())
    assert acc.box is None


def test_smoothing_limits_jumps() -> None:
    acc = LightbarAccumulator(window=2, min_hits=1, smooth=0.25)
    acc.update(lit((10, 5, 30, 12)))
    acc.update(lit((10, 5, 30, 12)))
    acc.update(lit((40, 5, 60, 12)))
    acc.update(lit((40, 5, 60, 12)))
    x0 = acc.box[0]
    assert 10 < x0 < 40  # moved towards the new position, but not all the way


def _lightbar_boxes(cfg: FlashConfig) -> np.ndarray:
    state = FlashState()
    boxes = []
    for f in blink(hz=3, seconds=2, alternate=True):
        r = analyze_frame(f, [CAR], [1], state, FPS, cfg)
        if r.vehicles and r.vehicles[0].lightbar_box is not None:
            boxes.append(r.vehicles[0].lightbar_box)
    return np.array(boxes, float)


def test_accumulated_box_is_wider_and_steadier_than_per_frame() -> None:
    old = _lightbar_boxes(FlashConfig(lightbar_accum_s=0.0))
    new = _lightbar_boxes(FlashConfig())
    assert len(old) and len(new)
    width = lambda b: b[:, 2] - b[:, 0]  # noqa: E731
    centre = lambda b: (b[:, 0] + b[:, 2]) / 2  # noqa: E731
    assert np.median(width(new)) > np.median(width(old))  # both lamps, not just the lit one
    assert np.std(centre(new)) < np.std(centre(old)) / 4  # doesn't jump between the lamps
