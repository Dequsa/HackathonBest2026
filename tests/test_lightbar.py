"""Lightbar model: crop geometry, evidence fusion, and the async stage with a fake OpenVINO model."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import openvino as ov
import openvino.opset13 as ops
import pytest

from src.config import FlashConfig, LightbarConfig
from src.flash import FlashState, VehicleResult, analyze_frame
from src.flash.lightbar import (
    LightbarHint,
    crop_box,
    from_rel,
    fuse_confidence,
    merge_hint,
    required_cycles,
    to_rel,
)
from src.flash.temporal import FlashVerdict
from tests.test_flash import CAR, FPS, blink

LB = LightbarConfig()


# --- pure helpers -----------------------------------------------------------------------------

def test_crop_extends_up_and_clips_to_frame() -> None:
    crop = crop_box((100, 100, 300, 200), (240, 320, 3), LB)
    assert crop is not None
    x0, y0, x1, y1 = crop
    assert y0 < 100 and x0 < 100 and x1 == 310 and y1 == 205
    assert crop_box((0, 0, 3, 3), (240, 320, 3), LB) is None


def test_rel_roundtrip_follows_moving_vehicle() -> None:
    crop = (100, 50, 300, 250)
    lb = (150, 60, 250, 80)
    rel = to_rel(lb, crop)
    assert from_rel(rel, crop) == lb
    moved = (120, 50, 320, 250)
    assert from_rel(rel, moved) == (170, 60, 270, 80)


def test_confident_lightbar_needs_fewer_cycles() -> None:
    sure = LightbarHint((0.2, 0.1, 0.8, 0.2), 0.9, 0)
    unsure = LightbarHint((0.2, 0.1, 0.8, 0.2), 0.4, 0)
    assert required_cycles(sure, 2, LB) == LB.fast_min_cycles
    assert required_cycles(unsure, 2, LB) == 2
    assert required_cycles(None, 2, LB) == 2


def test_fusion_is_soft() -> None:
    found = LightbarHint((0.2, 0.1, 0.8, 0.2), 1.0, 0)
    assert fuse_confidence(0.6, found, LB) > 0.6
    one_miss = LightbarHint(None, 0.0, 0, checks=1, misses=1)
    assert fuse_confidence(0.6, one_miss, LB) == 0.6
    two_miss = merge_hint(one_miss, LightbarHint(None, 0.0, 5, misses=1))
    assert two_miss.checks == 2 and two_miss.misses == 2
    penal = replace(LB, no_lightbar_penalty=0.3)  # optional knob, off by default
    assert fuse_confidence(0.6, two_miss, penal) == pytest.approx(0.3)
    assert fuse_confidence(0.1, two_miss, penal) == 0.0


def test_model_never_lowers_flash_confidence_by_default() -> None:
    """Assist only: neither an unsure lightbar nor repeated misses lower the flash verdict."""
    assert LightbarConfig().no_lightbar_penalty == 0.0
    weak = LightbarHint((0.2, 0.1, 0.8, 0.2), 0.2, 0)
    assert fuse_confidence(0.9, weak, LB) == pytest.approx(0.9)
    two_miss = merge_hint(LightbarHint(None, 0.0, 0, checks=1, misses=1), LightbarHint(None, 0.0, 5, misses=1))
    assert fuse_confidence(0.6, two_miss, LB) == pytest.approx(0.6)


# --- analyzer integration ---------------------------------------------------------------------

def _first_alert(hint_rel: tuple[float, float, float, float] | None, score: float) -> tuple[int, list]:
    cfg = FlashConfig()
    state = FlashState()
    results = []
    for i, f in enumerate(blink(hz=3, seconds=2)):
        hints = {1: LightbarHint(hint_rel, score, i)} if hint_rel else None
        results.append(analyze_frame(f, [CAR], [1], state, FPS, cfg, hints, LB))
    first = next(i for i, r in enumerate(results) if r.emergency_active)
    return first, results


def test_confident_lightbar_alerts_earlier_and_sets_box() -> None:
    base, _ = _first_alert(None, 0.0)
    rel = (0.1, 0.1, 0.9, 0.25)
    fast, results = _first_alert(rel, 0.95)
    assert fast < base
    v = results[-1].vehicles[0]
    assert v.lightbar_box == from_rel(rel, crop_box(CAR, (360, 640, 3), LB))


def test_stale_hint_is_ignored() -> None:
    cfg = FlashConfig()
    state = FlashState()
    old = {1: LightbarHint((0.1, 0.1, 0.9, 0.25), 0.95, frame_idx=-1000)}
    a = [analyze_frame(f, [CAR], [1], state, FPS, cfg, old, LB) for f in blink(hz=3, seconds=2)]
    state2 = FlashState()
    b = [analyze_frame(f, [CAR], [1], state2, FPS, cfg) for f in blink(hz=3, seconds=2)]
    assert [r.emergency_active for r in a] == [r.emergency_active for r in b]


# --- async stage with a fake model ------------------------------------------------------------

def _fake_model(path: Path, size: int, box: tuple[float, float, float, float], score: float) -> None:
    """[1,3,S,S] -> [1,5,N] YOLO-like head that always predicts `box` (cx,cy,w,h) with `score`."""
    n = 8
    preds = np.zeros((1, 5, n), np.float32)
    preds[0, :4, :] = np.array(box, np.float32)[:, None]
    preds[0, 4, 0] = score
    x = ops.parameter([1, 3, size, size], np.float32, name="images")
    zero = ops.multiply(ops.reduce_mean(x, ops.constant(np.array([0, 1, 2, 3], np.int64)), keep_dims=False),
                        ops.constant(np.float32(0)))
    out = ops.add(ops.constant(preds), zero)
    ov.save_model(ov.Model([out], [x], "fake_lightbar"), str(path))


def _track(box: tuple[int, int, int, int], swing: float) -> VehicleResult:
    return VehicleResult(1, box, 0.0, None, FlashVerdict(False, 0, 0, 0, 0, 0), False, swing)


def test_stage_returns_relative_box(tmp_path: Path) -> None:
    from src.detect.lightbar import LightbarStage

    size = 224
    xml = tmp_path / "lightbar.xml"
    _fake_model(xml, size, (112, 80, 100, 20), 0.9)
    cfg = replace(LB, model_xml=str(xml), device="CPU", cache_dir="", input_size=size,
                  crop_extend_up_frac=0.0, crop_margin_frac=0.0)
    stage = LightbarStage(cfg)
    frame = np.zeros((300, 300, 3), np.uint8)
    vehicle = (10, 10, 234, 234)  # crop is exactly 224x224 -> no letterbox scaling

    stage.submit(frame, [_track(vehicle, swing=0.0)], 0)
    assert stage.submitted == 0  # not suspicious -> no NPU work
    stage.submit(frame, [_track(vehicle, swing=0.1)], 0)
    stage.submit(frame, [_track(vehicle, swing=0.1)], 1)  # too soon for the same track
    stage.close()
    assert stage.submitted == 1

    hint = stage.hints()[1]
    assert hint.rel_box == pytest.approx((62 / 224, 70 / 224, 162 / 224, 90 / 224), abs=1e-4)
    assert hint.score == pytest.approx(0.9, abs=1e-3)  # device may run in reduced precision
    stage.prune([])
    assert stage.hints() == {}


def test_stage_reports_miss_below_threshold(tmp_path: Path) -> None:
    from src.detect.lightbar import LightbarStage

    xml = tmp_path / "lightbar.xml"
    _fake_model(xml, 224, (112, 80, 100, 20), 0.1)
    cfg = replace(LB, model_xml=str(xml), device="CPU", cache_dir="")
    stage = LightbarStage(cfg)
    stage.submit(np.zeros((300, 300, 3), np.uint8), [_track((50, 50, 200, 200), 0.1)], 0)
    stage.close()
    hint = stage.hints()[1]
    assert hint.rel_box is None and hint.misses == 1
