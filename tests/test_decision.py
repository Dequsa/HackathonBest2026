"""Alert decision = flashing lights x p_emergency, on synthetic frames with a fake classifier."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from src.classify.decision import EmergencyDecider, decide_vehicle, tier
from src.config import ClassifierConfig, Config
from src.flash import VehicleResult
from src.flash.temporal import FlashVerdict

FPS = 30.0
W, H = 640, 360
CAR = (200, 150, 440, 300)
BLUE = (255, 60, 0)  # BGR
RED = (0, 0, 255)
DIM = (90, 60, 50)


def frame(color: tuple[int, int, int] | None) -> np.ndarray:
    f = np.full((H, W, 3), 40, np.uint8)
    x0, y0, x1, _ = CAR
    f[y0:, x0:x1] = (70, 70, 70)
    f[y0 + 5 : y0 + 20, x0 + 30 : x1 - 30] = color if color is not None else DIM
    return f


def blink(color: tuple[int, int, int], hz: float = 3, seconds: float = 2) -> list[np.ndarray]:
    period = FPS / hz
    return [frame(color if (i % period) < period / 2 else None) for i in range(int(seconds * FPS))]


class FakeClassifier:
    def __init__(self, p: float | None) -> None:
        self.p, self.calls = p, 0

    def __call__(self, frame: np.ndarray, boxes: list) -> list[float | None]:
        self.calls += 1
        return [self.p] * len(boxes)


def run(frames: list[np.ndarray], p: float | None, **cc: object) -> tuple[list, FakeClassifier]:
    cfg = Config()
    cfg = replace(cfg, classifier=replace(cfg.classifier, enabled=True, **cc))
    clf = FakeClassifier(p)
    d = EmergencyDecider(cfg, FPS, classifier=clf)
    return [d.step(f, [CAR], [1]) for f in frames], clf


def test_emergency_vehicle_blue_flashing_alerts() -> None:
    res, clf = run(blink(BLUE), p=0.9)
    assert res[-1].emergency_active
    assert 0.0 <= res[-1].vehicles[0].confidence <= 1.0
    assert clf.calls >= 1


def test_ordinary_vehicle_blue_flashing_is_suppressed() -> None:
    res, _ = run(blink(BLUE), p=0.05)
    assert not any(r.emergency_active for r in res)
    assert all(r.vehicles == [] for r in res)


def test_red_flashing_alerts_only_for_emergency_vehicle() -> None:
    high, _ = run(blink(RED), p=0.9)
    mid, _ = run(blink(RED), p=0.35)
    unknown, _ = run(blink(RED), p=None)
    assert high[-1].emergency_active
    assert not any(r.emergency_active for r in mid)
    assert not any(r.emergency_active for r in unknown)


def test_red_disabled_by_config() -> None:
    res, _ = run(blink(RED), p=0.9, red_for_emergency=False)
    assert not any(r.emergency_active for r in res)


def test_siren_reaches_the_classifier_path() -> None:
    cfg = Config()
    cfg = replace(cfg, classifier=replace(cfg.classifier, enabled=True))
    d = EmergencyDecider(cfg, FPS, classifier=FakeClassifier(0.9))
    frames = blink(BLUE)
    assert d.step(frames[0], [CAR], [1], siren=True).siren  # overlay + flash logic see it
    assert not d.step(frames[1], [CAR], [1]).siren


def test_unknown_vehicle_does_not_alert_by_default() -> None:
    res, _ = run(blink(BLUE), p=None)
    assert not any(r.emergency_active for r in res)


def test_unknown_vehicle_old_blue_behaviour_when_enabled() -> None:
    res, _ = run(blink(BLUE), p=None, unknown_alerts=True)
    assert res[-1].emergency_active


def test_uncertain_vehicle_does_not_alert_by_default() -> None:
    res, _ = run(blink(BLUE), p=0.35)
    assert not any(r.emergency_active for r in res)


def test_steady_lights_are_not_classified_or_alerted() -> None:
    res, clf = run([frame(BLUE)] * 60, p=0.9)
    assert not any(r.emergency_active for r in res)
    assert clf.calls == 0  # no swing -> not a suspect -> CLIP never runs


def test_classifier_runs_every_interval_not_every_frame() -> None:
    _, clf = run(blink(BLUE, seconds=3), p=0.9, interval_frames=10)
    assert 1 <= clf.calls <= 3 * FPS / 10 + 1


def _vr(active: bool, conf: float) -> VehicleResult:
    return VehicleResult(1, (0, 0, 10, 10), conf, None, FlashVerdict(active, conf, 0.1, 2, 3, 0), active)


@pytest.mark.parametrize(
    ("p", "blue_conf", "red_active", "expected"),
    [
        (0.9, 0.8, False, True),   # high, blue flashing
        (0.9, 0.0, True, True),    # high, red only
        (0.3, 0.8, True, True),    # mid, blue strong enough
        (0.3, 0.6, True, False),   # mid, blue too weak; red ignored
        (0.1, 0.9, True, False),   # low
    ],
)
def test_decide_vehicle_table(p: float, blue_conf: float, red_active: bool, expected: bool) -> None:
    cc = ClassifierConfig(high=0.5, low=0.2, mid_min_flash_conf=0.7, mid_alerts=True)
    blue = _vr(blue_conf > 0, blue_conf)
    red = _vr(red_active, 0.8 if red_active else 0.0)
    out = decide_vehicle(p, blue, red, cc)
    assert (out is not None) == expected
    if out is not None:
        assert out.confidence <= max(blue.confidence, red.confidence) * p + 1e-9


def test_lit_neighbour_of_emergency_vehicle_is_dropped() -> None:
    cfg = replace(Config(), classifier=replace(Config().classifier, enabled=True))
    d = EmergencyDecider(cfg, FPS, classifier=FakeClassifier(None))
    amb, nxt, far = (100, 100, 200, 180), (210, 110, 300, 180), (500, 100, 600, 180)
    d.p = {1: 0.9, 2: 0.3, 3: 0.3}
    vs = [replace(_vr(True, 0.8), track_id=t, box=b) for t, b in ((1, amb), (2, nxt), (3, far))]
    kept = {v.track_id for v in d._drop_lit_neighbours(vs)}
    assert kept == {1, 3}  # the car right next to the ambulance loses its alert, the far one not


def test_tier_boundaries() -> None:
    cc = ClassifierConfig(high=0.5, low=0.2)
    assert tier(None, cc) is None
    assert tier(0.5, cc) == "high"
    assert tier(0.2, cc) == "mid"
    assert tier(0.19, cc) == "low"


def _veh(tid: int, box: tuple, lightbar: tuple | None = None) -> VehicleResult:
    return VehicleResult(tid, box, 0.8, lightbar, FlashVerdict(True, 0.8, 0.1, 3, 3, 0.0), True)


def _decider(p: dict[int, float]) -> EmergencyDecider:
    cfg = Config()
    cfg = replace(cfg, classifier=replace(cfg.classifier, enabled=True))
    d = EmergencyDecider(cfg, FPS, classifier=FakeClassifier(None))
    d.p.update(p)
    return d


def test_nested_partial_box_dropped_for_surer_outer() -> None:
    van, wheel = _veh(1, (0, 0, 400, 200)), _veh(2, (300, 120, 380, 190))
    out = _decider({1: 0.97, 2: 0.58})._resolve_nested([van, wheel], [van, wheel])
    assert [v.track_id for v in out] == [1]


def test_nested_tie_keeps_inner_vehicle_behind() -> None:
    front, police = _veh(1, (0, 0, 600, 300)), _veh(2, (150, 0, 350, 90))
    out = _decider({1: 0.62, 2: 0.62})._resolve_nested([front, police], [front, police])
    assert [v.track_id for v in out] == [2]


def test_roof_box_swapped_for_unreported_outer_car() -> None:
    roof = _veh(2, (100, 0, 200, 30))
    car = replace(_veh(1, (50, 0, 300, 150)), active=False)
    out = _decider({1: 0.92, 2: 0.52})._resolve_nested([roof], [car, roof])
    assert [(v.track_id, v.box) for v in out] == [(1, car.box)]


def test_borrowed_lightbar_dropped() -> None:
    police = _veh(1, (300, 50, 450, 150), lightbar=(320, 50, 430, 70))
    van = _veh(2, (100, 40, 320, 200), lightbar=(330, 55, 420, 70))  # its "light bar" is on the police car
    out = _decider({1: 0.82, 2: 0.85})._drop_borrowed_lightbars([police, van])
    assert [v.track_id for v in out] == [1]


def test_weaker_synced_flasher_is_dropped_as_reflection() -> None:
    cfg = Config()
    cfg = replace(cfg, classifier=replace(cfg.classifier, enabled=True, reflection_sync_corr=0.8,
                                          reflection_max_ratio=0.5))
    d = EmergencyDecider(cfg, FPS, classifier=FakeClassifier(None))
    d.p.update({1: 0.9, 2: 0.6})
    wave = np.array([1.0, 0.0] * 10, np.float32)
    for tid, amp in ((1, 0.5), (2, 0.1)):  # 2 flashes in step with 1, at a fifth of the swing
        h = d.blue_state.tracks.setdefault(tid, type("H", (), {})())
        h.scores, h.bright = list(wave * amp), []
    police = replace(_veh(1, (0, 0, 100, 60)), source="blue")
    car = replace(_veh(2, (120, 0, 220, 60)), source="blue")
    out = d._drop_reflections([police, car], [police, car])
    assert [v.track_id for v in out] == [1]


def test_next_to_dominant_weak_dropped_strong_kept() -> None:
    police = _veh(1, (100, 0, 200, 80))
    van = _veh(2, (205, 0, 320, 90))     # touching, p 0.81 -> 0.46 < high: dropped
    second = _veh(3, (0, 0, 95, 80))     # touching, p 0.90 -> 0.55: real, kept
    d = _decider({1: 0.92, 2: 0.81, 3: 0.90})
    d.cc = replace(d.cc, dominant_penalty=0.35, dominant_gap=0.25)
    kept = {v.track_id for v in d._suppress_next_to_dominant([police, van, second])}
    assert kept == {1, 3}


class FakeAsyncClassifier(FakeClassifier):
    """Like the real CLIP classifier's submit / ready / collect: result one frame later."""

    def submit(self, frame: np.ndarray, boxes: list) -> list:
        self.calls += 1
        return [[self.p, 0] for _ in boxes]

    @staticmethod
    def ready(job: list) -> bool:
        for j in job:
            j[1] += 1
        return all(j[1] >= 2 for j in job)

    def collect(self, job: list) -> list:
        return [j[0] for j in job]


def test_async_clip_still_alerts() -> None:
    cfg = Config()
    cfg = replace(cfg, classifier=replace(cfg.classifier, enabled=True, async_clip=True))
    d = EmergencyDecider(cfg, FPS, classifier=FakeAsyncClassifier(0.9))
    res = [d.step(f, [CAR], [1]) for f in blink(BLUE)]
    assert res[-1].emergency_active


def _siren_run(p: float | None, heard: bool, **siren: object) -> list:
    """Light switches on once (swing, so CLIP runs) and stays on: no flash rhythm."""
    cfg = Config()
    cfg = replace(cfg, classifier=replace(cfg.classifier, enabled=True), siren=replace(cfg.siren, **siren))
    d = EmergencyDecider(cfg, FPS, classifier=FakeClassifier(p))
    frames = [frame(None)] * 10 + [frame(BLUE)] * 50
    return [d.step(f, [CAR], [1], siren_heard=heard) for f in frames]


def test_siren_and_clip_high_alert_without_confirmed_flashing() -> None:
    assert not any(r.emergency_active for r in _siren_run(0.9, heard=False))
    res = _siren_run(0.9, heard=True)
    assert res[-1].emergency_active
    v = res[-1].vehicles[0]
    assert v.source == "siren+CLIP" and 0.0 <= v.confidence <= 1.0


def test_siren_with_clip_mid_or_rule_off_does_not_alert() -> None:
    assert not any(r.emergency_active for r in _siren_run(0.4, heard=True))
    assert not any(r.emergency_active for r in _siren_run(0.9, heard=True, clip_high_alert=False))
