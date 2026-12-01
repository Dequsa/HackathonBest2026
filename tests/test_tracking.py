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
    """A tree hides a vehicle driving 8 px/frame for 20 frames; it comes back with the same ID.
    While hidden its box is reported only for coast_frames (no floating box over the tree)."""
    cfg = TrackerConfig()
    tr = IouTracker(cfg)
    speed, seen, hidden = 8, 10, 20
    ids = []
    for f in range(seen):
        _, ids = tr.update([moved(CAR, speed * f)])
    for k, f in enumerate(range(seen, seen + hidden)):
        boxes, still = tr.update([])  # occluded
        assert still == (ids if k < cfg.coast_frames else [])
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
    cfg = TrackerConfig(coast_frames=30, max_missed_frames=45, kalman_coast_vel_decay=1.0)  # long coast
    tr = IouTracker(cfg, frame_size=(w, h))
    box = (440, 100, 540, 180)
    for f in range(5):
        tr.update([moved(box, 20 * f)])  # heading right, out of the frame
    alive = True
    for _ in range(cfg.coast_frames):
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


def test_lost_vehicle_is_hidden_but_keeps_its_id() -> None:
    """No floating boxes: a lost track is reported only briefly, yet gets its ID back."""
    cfg = TrackerConfig()
    tr = IouTracker(cfg)
    ids = confirm(tr, CAR, cfg.min_hits_to_coast + 2)
    for _ in range(cfg.coast_frames):
        boxes, _ = tr.update([])
        assert len(boxes) == 1  # bridges a few missed detections
    for _ in range(10):
        boxes, _ = tr.update([])
        assert boxes == []      # then hidden: not drawn, not in JSON, not analysed
    _, again = tr.update([CAR])
    assert again == ids        # same vehicle back -> same ID (flash history / alert survive)


def test_coasting_box_does_not_fly_off() -> None:
    """The camera moves too, so an unobserved track must not keep its old velocity."""
    def drift(decay: float) -> float:
        cfg = TrackerConfig(kalman_coast_vel_decay=decay, coast_frames=30, max_missed_frames=40)
        tr = IouTracker(cfg)
        for k in range(10):                 # car moving 8 px / frame
            tr.update([moved(CAR, 8 * k)])
        last = moved(CAR, 72)
        for _ in range(20):
            tr.update([])
        box = tr._tracks[next(iter(tr._tracks))].box
        return abs((box[0] + box[2]) / 2 - (last[0] + last[2]) / 2)

    assert drift(0.85) < drift(1.0) / 2
