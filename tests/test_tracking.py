from dataclasses import replace

from src.config import TrackerConfig
from src.tracking import IouTracker

CAR = (100, 100, 200, 180)
OLD = TrackerConfig(kalman=False, reassoc_dist=0.0, coast_frames=6, short_coast_frames=6, max_missed_frames=15)


def moved(box: tuple[int, int, int, int], dx: int, dy: int = 0) -> tuple[int, int, int, int]:
    return box[0] + dx, box[1] + dy, box[2] + dx, box[3] + dy


def confirm(tr: IouTracker, box: tuple[int, int, int, int], n: int) -> list[int]:
    ids: list[int] = []
    for _ in range(n):
        _, ids = tr.update([box])
    return ids


def test_track_coasts_through_short_detector_dropout() -> None:
    cfg = TrackerConfig(coast_frames=3, max_missed_frames=10)
    tr = IouTracker(cfg)
    ids = confirm(tr, CAR, cfg.min_hits_to_coast)
    for _ in range(cfg.coast_frames):  # detector misses the (parked) car
        boxes, still = tr.update([])
        assert still == ids and boxes == [CAR]
    _, back = tr.update([CAR])  # reacquired: same ID, so flash history is kept
    assert back == ids


def test_track_stops_reporting_after_coast_window() -> None:
    cfg = TrackerConfig(coast_frames=2, max_missed_frames=10)
    tr = IouTracker(cfg)
    confirm(tr, CAR, cfg.min_hits_to_coast)
    for _ in range(cfg.coast_frames + 1):
        boxes, ids = tr.update([])
    assert boxes == [] and ids == []


def test_hidden_moving_vehicle_keeps_moving_and_its_id() -> None:
    """A tree hides a vehicle driving 8 px/frame for 20 frames; it comes back with the same ID."""
    tr = IouTracker(TrackerConfig())
    speed, seen, hidden = 8, 10, 20
    ids = []
    for f in range(seen):
        _, ids = tr.update([moved(CAR, speed * f)])
    for f in range(seen, seen + hidden):
        boxes, still = tr.update([])  # occluded
        assert still == ids
        truth = moved(CAR, speed * f)
        assert abs((boxes[0][0] + boxes[0][2]) / 2 - (truth[0] + truth[2]) / 2) < 12  # follows the car
    _, back = tr.update([moved(CAR, speed * (seen + hidden))])
    assert back == ids


def test_old_tracker_loses_that_vehicle() -> None:
    tr = IouTracker(OLD)
    speed, seen, hidden = 8, 10, 20
    ids = []
    for f in range(seen):
        _, ids = tr.update([moved(CAR, speed * f)])
    for _ in range(hidden):
        tr.update([])
    _, back = tr.update([moved(CAR, speed * (seen + hidden))])
    assert back != ids  # new ID: flash history and alert start from zero


def test_one_off_detection_coasts_only_briefly() -> None:
    cfg = TrackerConfig()
    tr = IouTracker(cfg)
    tr.update([CAR])  # seen once (unconfirmed): could be a false box
    for _ in range(cfg.short_coast_frames):
        boxes, ids = tr.update([])
        assert ids  # short dropouts of a new vehicle are still bridged (no TTAL loss)
    boxes, ids = tr.update([])
    assert boxes == [] and ids == []  # but no 1 s ghost box


def test_predicted_box_stays_in_frame_and_track_ends_when_it_leaves() -> None:
    w, h = 640, 360
    tr = IouTracker(TrackerConfig(), frame_size=(w, h))
    box = (440, 100, 540, 180)
    for f in range(5):
        tr.update([moved(box, 20 * f)])  # heading right, out of the frame
    alive = True
    for _ in range(TrackerConfig().coast_frames):
        boxes, ids = tr.update([])
        for x0, y0, x1, y1 in boxes:
            assert 0 <= x0 <= x1 <= w - 1 and 0 <= y0 <= y1 <= h - 1
        alive = bool(ids)
    assert not alive and not tr._tracks  # gone once fully outside, before the coast window ends


def test_predict_moves_box_between_detector_runs() -> None:
    tr = IouTracker(TrackerConfig())
    for f in range(6):
        tr.update([moved(CAR, 10 * f)])
    boxes, _ = tr.predict()  # detector skipped this frame (inference_interval > 1)
    assert boxes[0][0] > moved(CAR, 50)[0]


def test_reappearing_off_prediction_is_rematched_by_centre_distance() -> None:
    tall = (100, 100, 160, 220)  # 60 x 120 px
    cfg = TrackerConfig()
    tr = IouTracker(cfg)
    ids = confirm(tr, tall, cfg.min_hits_to_coast)
    tr.update([])
    _, back = tr.update([moved(tall, 40)])  # IoU 0.2 < iou_match, centre 0.33 box away
    assert back == ids
    _, other = IouTracker(replace(cfg, reassoc_dist=0.0)).update([tall])
    assert other  # sanity: tracker without the 2nd pass still works


FAR = (500, 300, 600, 380)  # no overlap with CAR, well beyond the re-association gate


def test_cut_drops_tracks_and_new_shot_gets_new_ids() -> None:
    tr = IouTracker(TrackerConfig(cut_max_response=0.1))
    old = confirm(tr, CAR, 5)
    boxes, ids = tr.update([FAR], cut=True)
    assert boxes == [FAR]
    assert len(ids) == 1 and ids != old  # new ID, and the old track is gone (not coasting)


def test_cut_with_overlapping_detection_keeps_the_id() -> None:
    tr = IouTracker(TrackerConfig(cut_max_response=0.1))
    old = confirm(tr, CAR, 5)
    _, ids = tr.update([moved(CAR, 2)], cut=True)
    assert ids == old


def test_no_cut_flag_keeps_old_behaviour() -> None:
    tr = IouTracker(TrackerConfig())
    old = confirm(tr, CAR, 5)
    _, ids = tr.update([FAR])
    assert set(old) <= set(ids)  # old track still reported (coasting), far box is a new track
    assert len(ids) == 2
