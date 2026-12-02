"""Video overlay (src/output/hud.py): draws on BGR and BGRx, never touches the JSON record."""

from __future__ import annotations

import copy

import numpy as np

from src.flash import FrameResult, VehicleResult
from src.flash.temporal import FlashVerdict
from src.output import Hud, build_record, validate_record


def _vehicle(track_id: int, box, lightbar=None, model=False) -> VehicleResult:
    verdict = FlashVerdict(flashing=True, confidence=0.8, swing=0.05, cycles=2.5, hz=3.2, lr_corr=-0.6)
    return VehicleResult(track_id=track_id, box=box, confidence=0.81, lightbar_box=lightbar, verdict=verdict,
                         active=True, source="blue", model_lightbar=model)


def _result(active: bool) -> FrameResult:
    v = _vehicle(1, (100, 80, 300, 200), lightbar=(140, 70, 260, 90), model=True)
    other = _vehicle(2, (400, 100, 500, 180))
    return FrameResult(emergency_active=active, vehicles=[v] if active else [], all_tracks=[v, other], siren=True)


def test_draws_on_bgr_and_bgrx_and_keeps_the_record() -> None:
    for channels in (3, 4):
        frame = np.full((360, 640, channels), 128, np.uint8)
        hud = Hud(30.0, "YOLO GPU  CLIP NPU", p_of=lambda tid: 0.9 if tid == 1 else 0.3,
                  tier_of=lambda p: "high" if p >= 0.5 else "mid")
        result = _result(True)
        record = build_record(result)
        before = copy.deepcopy(record)
        hud.draw(frame, result, record, fps=31.4)
        assert frame.shape == (360, 640, channels)
        assert (frame != 128).any()
        assert record == before
        validate_record(record, 640, 360)


def test_first_alert_is_remembered() -> None:
    hud = Hud(30.0)
    frame = np.zeros((360, 640, 3), np.uint8)
    for _ in range(5):
        hud.draw(frame, _result(False), {"emergency_active": False, "vehicles": []}, fps=None)
    assert hud.first_alert is None
    hud.draw(frame, _result(True), None, fps=None)
    hud.draw(frame, _result(False), None, fps=None)
    assert hud.first_alert == 5
    assert hud.frame_idx == 7


def test_tiny_frame_and_box_at_the_edge() -> None:
    frame = np.zeros((120, 160, 3), np.uint8)
    result = FrameResult(emergency_active=True, vehicles=[_vehicle(1, (0, 0, 159, 119), lightbar=(0, 0, 159, 10))],
                         all_tracks=[])
    Hud(25.0).draw(frame, result, build_record(result), fps=12.0)
