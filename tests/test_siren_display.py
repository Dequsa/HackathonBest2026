"""Siren with siren.affects_decision off: shown on the video, +confidence_bonus to vehicles that
already alert, never a new or a lost alert."""

from __future__ import annotations

from dataclasses import replace

from src.audio.listener import show_siren, siren_for_decision
from src.config import load_config
from src.flash import FrameResult, VehicleResult
from src.flash.temporal import FlashVerdict

CFG = load_config("config.yaml")


def _v(tid: int, conf: float) -> VehicleResult:
    verdict = FlashVerdict(flashing=True, confidence=conf, swing=0.05, cycles=2.0, hz=3.0, lr_corr=-0.5)
    return VehicleResult(track_id=tid, box=(10, 10, 60, 50), confidence=conf, lightbar_box=None, verdict=verdict,
                         active=True)


def test_default_config_keeps_siren_out_of_the_decision() -> None:
    assert CFG.siren.affects_decision is False
    assert siren_for_decision(True, CFG) is False
    on = replace(CFG, siren=replace(CFG.siren, affects_decision=True))
    assert siren_for_decision(True, on) is True


def test_heard_siren_only_raises_confidence_of_alerting_vehicles() -> None:
    result = FrameResult(emergency_active=True, vehicles=[_v(1, 0.7), _v(2, 0.98)], all_tracks=[])
    shown = show_siren(result, True, CFG)
    assert shown.siren is True
    assert shown.emergency_active is True
    assert [v.track_id for v in shown.vehicles] == [1, 2]
    assert [v.box for v in shown.vehicles] == [v.box for v in result.vehicles]
    assert shown.vehicles[0].confidence == 0.7 + CFG.siren.confidence_bonus
    assert shown.vehicles[1].confidence == 1.0  # capped


def test_no_siren_or_no_alert_changes_nothing() -> None:
    result = FrameResult(emergency_active=True, vehicles=[_v(1, 0.7)], all_tracks=[])
    assert show_siren(result, False, CFG) == result
    empty = FrameResult(emergency_active=False, vehicles=[], all_tracks=[])
    shown = show_siren(empty, True, CFG)
    assert shown.emergency_active is False and shown.vehicles == [] and shown.siren is True
