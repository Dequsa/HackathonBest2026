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


class FakeReader:
    def __init__(self, word: str | None) -> None:
        self.word, self.calls = word, 0

    def __call__(self, frame: np.ndarray, box: tuple) -> str | None:
        self.calls += 1
        return self.word


def run(frames: list[np.ndarray], p: float | None, reader: FakeReader | None = None,
        **cc: object) -> tuple[list, FakeClassifier]:
    cfg = Config()
    cfg = replace(cfg, classifier=replace(cfg.classifier, enabled=True, **cc),
                  ocr=replace(cfg.ocr, enabled=reader is not None))
    clf = FakeClassifier(p)
    d = EmergencyDecider(cfg, FPS, classifier=clf, reader=reader)
    return [d.step(f, [CAR], [1]) for f in frames], clf


def test_ocr_word_rescues_vehicle_clip_rated_low() -> None:
    reader = FakeReader("POLICE")
    res, _ = run(blink(BLUE), p=0.05, reader=reader)
    assert res[-1].emergency_active
    assert reader.calls == 1  # sticky once found


def test_ocr_word_enables_red_lights() -> None:
    res, _ = run(blink(RED), p=None, reader=FakeReader("AMBULANCE"))
    assert res[-1].emergency_active


def test_ocr_without_word_changes_nothing() -> None:
    reader = FakeReader(None)
    res, _ = run(blink(BLUE, seconds=3), p=0.05, reader=reader)
    assert not any(r.emergency_active for r in res)
    assert 1 <= reader.calls <= Config().ocr.max_attempts  # gives up after max_attempts reads


def test_ocr_skipped_when_clip_already_sure() -> None:
    reader = FakeReader("POLICE")
    run(blink(BLUE), p=0.9, reader=reader)
    assert reader.calls == 0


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
    cfg = replace(cfg, classifier=replace(cfg.classifier, enabled=True), ocr=replace(cfg.ocr, enabled=False))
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
    d = EmergencyDecider(cfg, FPS, classifier=FakeClassifier(None), reader=None)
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
