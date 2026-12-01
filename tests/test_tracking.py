from src.config import TrackerConfig
from src.tracking import IouTracker

CAR = (100, 100, 200, 180)


def test_track_coasts_through_short_detector_dropout() -> None:
    cfg = TrackerConfig(coast_frames=3, max_missed_frames=10)
    tr = IouTracker(cfg)
    _, ids = tr.update([CAR])
    for _ in range(cfg.coast_frames):  # detector misses the car
        boxes, still = tr.update([])
        assert still == ids and boxes == [CAR]
    _, back = tr.update([CAR])  # reacquired: same ID, so flash history is kept
    assert back == ids


def test_track_stops_reporting_after_coast_window() -> None:
    cfg = TrackerConfig(coast_frames=2, max_missed_frames=10)
    tr = IouTracker(cfg)
    tr.update([CAR])
    for _ in range(cfg.coast_frames + 1):
        boxes, ids = tr.update([])
    assert boxes == [] and ids == []
