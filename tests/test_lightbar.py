"""Lightbar model (assist only): crop geometry, fusion, analyzer + CLIP-decision integration,
and the async stage with a fake OpenVINO model."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import openvino as ov
import openvino.opset13 as ops
import pytest

from src.classify.decision import EmergencyDecider, decide_vehicle
from src.config import ClassifierConfig, Config, FlashConfig, LightbarConfig
from src.flash import FlashState, VehicleResult, analyze_frame
from src.flash.lightbar import LightbarHint, crop_box, from_rel, fuse_confidence, merge_hint, to_rel, vouches
from src.flash.temporal import FlashVerdict
from tests.test_flash import CAR, FPS, blink

LB = LightbarConfig()
SURE = (0.1, 0.1, 0.9, 0.25)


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
    assert from_rel(rel, (120, 50, 320, 250)) == (170, 60, 270, 80)


def test_model_never_lowers_flash_confidence_by_default() -> None:
    assert LB.no_lightbar_penalty == 0.0
    assert fuse_confidence(0.6, LightbarHint(SURE, 1.0, 0), LB) > 0.6          # sure lightbar: up
    assert fuse_confidence(0.9, LightbarHint(SURE, 0.2, 0), LB) == pytest.approx(0.9)  # unsure: unchanged
    two_miss = merge_hint(LightbarHint(None, 0.0, 0, checks=1, misses=1), LightbarHint(None, 0.0, 5, misses=1))
    assert fuse_confidence(0.6, two_miss, LB) == pytest.approx(0.6)            # misses: unchanged
    assert fuse_confidence(0.6, two_miss, replace(LB, no_lightbar_penalty=0.3)) == pytest.approx(0.3)  # opt-in knob


def test_vouching_needs_repeated_sure_sightings() -> None:
    once = LightbarHint(SURE, 0.9, 0)
    assert not vouches(once, LB)
    twice = merge_hint(once, LightbarHint(SURE, 0.9, 5))
    assert vouches(twice, LB)
    assert not vouches(merge_hint(once, LightbarHint(SURE, 0.3, 5)), LB)    # last answer unsure
    assert not vouches(merge_hint(twice, LightbarHint(None, 0.0, 10, misses=1)), LB)  # lost it now


# --- analyzer -------------------------------------------------------------------------------

def _run(hint_rel, score):
    state, results = FlashState(), []
    for i, f in enumerate(blink(hz=3, seconds=2)):
        hints = {1: LightbarHint(hint_rel, score, i)} if hint_rel else None
        results.append(analyze_frame(f, [CAR], [1], state, FPS, FlashConfig(), hints=hints, lb_cfg=LB))
    return next(i for i, r in enumerate(results) if r.emergency_active), results


def test_sure_lightbar_alerts_earlier_and_gives_the_box() -> None:
    base, _ = _run(None, 0.0)
    fast, results = _run(SURE, 0.95)
    assert fast < base
    v = results[-1].vehicles[0]
    assert v.model_lightbar and v.lightbar_box == from_rel(SURE, crop_box(CAR, (360, 640, 3), LB))


def test_stale_or_missing_hint_changes_nothing() -> None:
    old = {1: LightbarHint(SURE, 0.95, frame_idx=-1000)}
    miss = {1: LightbarHint(None, 0.0, 0, checks=3, misses=3)}
    plain = [analyze_frame(f, [CAR], [1], s, FPS, FlashConfig()).emergency_active
             for s in [FlashState()] for f in blink(hz=3, seconds=2)]
    for hints in (old, miss):
        got = [analyze_frame(f, [CAR], [1], s, FPS, FlashConfig(), hints=hints, lb_cfg=LB).emergency_active
               for s in [FlashState()] for f in blink(hz=3, seconds=2)]
        assert got == plain


# --- CLIP decision: vouching ----------------------------------------------------------------

def _veh(active: bool = True) -> VehicleResult:
    return VehicleResult(1, CAR, 0.8, None, FlashVerdict(active, 0.8, 0.3, 3, 3, 0), active)


def test_lightbar_vouches_only_where_clip_cannot_judge() -> None:
    cc = ClassifierConfig(unknown_alerts=False, mid_alerts=False)
    seen = merge_hint(LightbarHint(SURE, 0.9, 0), LightbarHint(SURE, 0.9, 5))
    v = _veh()
    assert decide_vehicle(None, v, None, cc) is None                     # unknown: blocked ...
    assert decide_vehicle(None, v, None, cc, seen, LB) is not None       # ... unless the model vouches
    assert decide_vehicle(0.3, v, None, cc, seen, LB) is not None        # 'mid' too
    assert decide_vehicle(0.05, v, None, cc, seen, LB) is None           # CLIP says 'not one': stays out
    assert decide_vehicle(None, _veh(active=False), None, cc, seen, LB) is None  # no flash, no alert
    off = replace(LB, vouch_unknown=False, vouch_mid=False)
    assert decide_vehicle(None, v, None, cc, seen, off) is None


def test_decider_passes_hints_and_alerts_on_vouched_unknown_vehicle() -> None:
    class Unknown:
        def __call__(self, frame, boxes):
            return [None] * len(boxes)

    cfg = Config(classifier=replace(ClassifierConfig(), unknown_alerts=False))
    frames = blink(hz=3, seconds=2)
    plain = EmergencyDecider(cfg, FPS, classifier=Unknown())
    assert not any(plain.step(f, [CAR], [1]).emergency_active for f in frames)
    d = EmergencyDecider(cfg, FPS, classifier=Unknown())
    out = []
    for i, f in enumerate(frames):
        hint = merge_hint(LightbarHint(SURE, 0.9, i, checks=1), LightbarHint(SURE, 0.9, i))
        out.append(d.step(f, [CAR], [1], hints={1: hint}))
    assert any(r.emergency_active for r in out)
    assert next(r for r in out if r.emergency_active).vehicles[0].model_lightbar


# --- async stage with a fake model ------------------------------------------------------------

def _fake_model(path: Path, size: int, box: tuple[float, float, float, float], score: float) -> None:
    """[1,3,S,S] -> [1,5,N] YOLO-like head that always predicts `box` (cx,cy,w,h) with `score`."""
    preds = np.zeros((1, 5, 8), np.float32)
    preds[0, :4, :] = np.array(box, np.float32)[:, None]
    preds[0, 4, 0] = score
    x = ops.parameter([1, 3, size, size], np.float32, name="images")
    zero = ops.multiply(ops.reduce_mean(x, ops.constant(np.array([0, 1, 2, 3], np.int64)), keep_dims=False),
                        ops.constant(np.float32(0)))
    ov.save_model(ov.Model([ops.add(ops.constant(preds), zero)], [x], "fake_lightbar"), str(path))


def _track(box: tuple[int, int, int, int], swing: float) -> VehicleResult:
    return VehicleResult(1, box, 0.0, None, FlashVerdict(False, 0, 0, 0, 0, 0), False, light_swing=swing)


def test_stage_returns_relative_box(tmp_path: Path) -> None:
    from src.detect.lightbar import LightbarStage

    xml = tmp_path / "lightbar.xml"
    _fake_model(xml, 224, (112, 80, 100, 20), 0.9)
    cfg = replace(LB, model_xml=str(xml), device="CPU", cache_dir="", crop_extend_up_frac=0.0, crop_margin_frac=0.0)
    stage = LightbarStage(cfg)
    frame = np.zeros((300, 300, 3), np.uint8)
    vehicle = (10, 10, 234, 234)  # crop is exactly 224x224 -> no letterbox scaling
    stage.submit(frame, [_track(vehicle, swing=0.0)], 0)
    assert stage.submitted == 0  # lights not swinging -> no NPU work
    stage.submit(frame, [_track(vehicle, swing=0.1)], 0)
    stage.submit(frame, [_track(vehicle, swing=0.1)], 1)  # too soon for the same track
    stage.close()
    assert stage.submitted == 1
    hint = stage.hints()[1]
    assert hint.rel_box == pytest.approx((62 / 224, 70 / 224, 162 / 224, 90 / 224), abs=1e-4)
    assert hint.score == pytest.approx(0.9, abs=1e-3)
    stage.prune([])
    assert stage.hints() == {}


def test_open_stage_falls_back_to_cpu_and_handles_missing_model(tmp_path: Path) -> None:
    from src.detect.lightbar import open_lightbar_stage

    assert open_lightbar_stage(replace(LB, enabled=False))[0] is None
    stage, msg = open_lightbar_stage(replace(LB, enabled=True, model_xml=str(tmp_path / "nope.xml")))
    assert stage is None and "not found" in msg
    xml = tmp_path / "lightbar.xml"
    _fake_model(xml, 224, (112, 80, 100, 20), 0.9)
    stage, msg = open_lightbar_stage(replace(LB, enabled=True, model_xml=str(xml), device="NO_SUCH_DEVICE", cache_dir=""))
    assert stage is not None and "on CPU" in msg
    stage.close()


def test_committed_model_loads() -> None:
    from src.detect.lightbar import open_lightbar_stage

    if not Path(LB.model_xml).exists():
        pytest.skip("lightbar model not exported")
    stage, msg = open_lightbar_stage(replace(LB, enabled=True, device="CPU", cache_dir=""))
    assert stage is not None
    stage.close()


def _two_cars_blinking(car1, car2, hz: float = 3, seconds: float = 2) -> list[np.ndarray]:
    frames = []
    for i in range(int(seconds * FPS)):
        f = np.zeros((360, 640, 3), np.uint8)
        if (i * hz / FPS) % 1.0 < 0.5:
            for x0, y0, x1, _ in (car1, car2):
                f[y0 + 4:y0 + 20, x0 + 40:x1 - 40] = (255, 60, 0)  # blue lightbar on the roof
        frames.append(f)
    return frames


def test_vouched_vehicle_never_changes_regular_alerts() -> None:
    """London: an early vouched alert put the ambulance under the spill filter, which then blocked
    it for a second. Vouched alerts may only add themselves; regular ones stay exactly the same."""
    car1, car2 = (40, 150, 240, 300), (420, 150, 620, 300)

    class Split:  # CLIP: sure of car 1, can't judge car 2
        def __call__(self, frame, boxes):
            return [0.9 if b == car1 else None for b in boxes]

    cfg = Config(classifier=replace(ClassifierConfig(), unknown_alerts=False))
    frames = _two_cars_blinking(car1, car2)

    def alerts(with_hints: bool) -> list[set[int]]:
        d, out = EmergencyDecider(cfg, FPS, classifier=Split()), []
        for i, f in enumerate(frames):
            hints = {2: merge_hint(LightbarHint(SURE, 0.9, i), LightbarHint(SURE, 0.9, i))} if with_hints else None
            out.append({v.track_id for v in d.step(f, [car1, car2], [1, 2], hints=hints).vehicles})
        return out

    plain, helped = alerts(False), alerts(True)
    assert any(1 in a for a in plain) and not any(2 in a for a in plain)
    assert [1 in a for a in helped] == [1 in a for a in plain]   # regular alert untouched
    assert any(2 in a for a in helped)                           # the vouched car is added

