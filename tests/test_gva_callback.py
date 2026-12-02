"""DL Streamer callback without GStreamer: fake gstgva frames (regions + writable BGRx data)."""

from __future__ import annotations

import json
from contextlib import contextmanager
from pathlib import Path

import cv2
import numpy as np
import pytest

from src.runners.dls import build_pipeline
from src.runners.gva_callback import EmergencyCallback

ROOT = Path(__file__).resolve().parents[1]
FPS = 30.0
W, H = 640, 360
CAR = (200, 150, 440, 300)


class Rect:
    def __init__(self, box):
        self.x, self.y, self.w, self.h = box[0], box[1], box[2] - box[0], box[3] - box[1]


class Roi:
    def __init__(self, box, label="car", oid=7):
        self._box, self._label, self._oid = box, label, oid

    def label(self):
        return self._label

    def rect(self):
        return Rect(self._box)

    def object_id(self):
        return self._oid

    def label_id(self):
        return {"car": 2, "person": 0}.get(self._label, 2)


class UnlabelledRoi(Roi):
    """IR without label names: gvadetect gives label '' and only the class id."""

    def label(self):
        return ""


class Frame:
    def __init__(self, bgrx, rois):
        self.img, self.rois = bgrx, rois

    def regions(self):
        return self.rois

    @contextmanager
    def data(self):
        yield self.img


def bgrx(lit: bool) -> np.ndarray:
    f = np.full((H, W, 3), 40, np.uint8)
    x0, y0, x1, _ = CAR
    f[y0:, x0:x1] = (70, 70, 70)
    f[y0 + 5 : y0 + 20, x0 + 30 : x1 - 30] = (255, 60, 0) if lit else (90, 60, 50)
    return cv2.cvtColor(f, cv2.COLOR_BGR2BGRA)


def config(tmp_path: Path, classifier: bool) -> str:
    text = (ROOT / "config.yaml").read_text(encoding="utf-8")
    text = text.replace("classifier:\n  enabled: true", f"classifier:\n  enabled: {str(classifier).lower()}")
    text = text.replace("siren:\n  enabled: true", "siren:\n  enabled: false")
    text = text.replace("model_dir: models/clip_b32", f"model_dir: {(ROOT / 'models/clip_b32').as_posix()}")
    p = tmp_path / "config.yaml"
    p.write_text(text, encoding="utf-8")
    return str(p)


def run(cb: EmergencyCallback, n: int = 60, drop: range = range(0)) -> list[np.ndarray]:
    frames = []
    for i in range(n):
        rois = [] if i in drop else [Roi(CAR), Roi((10, 10, 40, 40), label="person", oid=9)]
        fr = Frame(bgrx((i // 5) % 2 == 0), rois)
        cb.process_frame(fr)
        frames.append(fr.img)
    cb.writer.close()
    return frames


def test_flash_only_alerts_writes_jsonl_and_draws(tmp_path: Path) -> None:
    out = tmp_path / "x.jsonl"
    cb = EmergencyCallback(config(tmp_path, classifier=False), str(out), FPS, tracker="ours")
    frames = run(cb)
    recs = [json.loads(line) for line in out.read_text().splitlines()]
    assert len(recs) == 60
    assert recs[-1]["emergency_active"]
    x0, y0, x1, y1 = recs[-1]["vehicles"][0]["box_2d"]
    assert (x0, y0) == CAR[:2] and 0 <= x1 <= W and 0 <= y1 <= H
    assert frames[-1][:, :, :3].max() == 255  # overlay drawn into the BGRx buffer


def test_our_tracker_bridges_missing_detections(tmp_path: Path) -> None:
    out = tmp_path / "x.jsonl"
    cb = EmergencyCallback(config(tmp_path, classifier=False), str(out), FPS, tracker="ours")
    run(cb, n=60, drop=range(40, 45))  # gvadetect misses the car for 5 frames
    recs = [json.loads(line) for line in out.read_text().splitlines()]
    assert all(r["emergency_active"] for r in recs[40:45])  # coasted: alert kept


def test_vehicles_recognised_by_class_id_without_labels(tmp_path: Path) -> None:
    cb = EmergencyCallback(config(tmp_path, classifier=False), str(tmp_path / "x.jsonl"), FPS)
    fr = Frame(bgrx(True), [UnlabelledRoi(CAR), UnlabelledRoi((0, 0, 9, 9), label="person")])
    fr.rois[1].label_id = lambda: 0  # person
    boxes, _ = cb._vehicles(fr)
    assert boxes == [CAR]
    cb.writer.close()


@pytest.mark.skipif(not (ROOT / "models/clip_b32/image_encoder.xml").exists(), reason="CLIP not exported")
def test_classifier_path_vetoes_plain_box(tmp_path: Path) -> None:
    out = tmp_path / "x.jsonl"
    cb = EmergencyCallback(config(tmp_path, classifier=True), str(out), FPS, tracker="ours")
    assert cb.decider is not None
    run(cb)
    recs = [json.loads(line) for line in out.read_text().splitlines()]
    assert not any(r["emergency_active"] for r in recs)  # a grey box is no emergency vehicle


def test_pipeline_tracker_modes(tmp_path: Path) -> None:
    cfg = str(ROOT / "config.yaml")
    ours = build_pipeline(Path("c.mp4"), tmp_path, Path(cfg), 30.0, tracker="ours")
    assert "gvatrack" not in ours and "inference-interval=1 " in ours and "gvawatermark" not in ours
    assert '"tracker": "ours"' in ours and '"video": "c.mp4"' in ours
    intel = build_pipeline(Path("c.mp4"), tmp_path, Path(cfg), 30.0, tracker="gvatrack", watermark=True)
    assert "gvatrack" in intel and "gvawatermark" in intel


def test_lightbar_model_runs_in_the_callback_even_without_npu_or_writable_cache(tmp_path: Path) -> None:
    """Intel laptop / Docker: lightbar.device NPU (may be missing -> CPU) and a cache dir the
    'dlstreamer' user can't create must not break the pipeline."""
    blocker = tmp_path / "not_a_dir"
    blocker.write_text("x")
    text = Path(config(tmp_path, classifier=False)).read_text(encoding="utf-8")
    text = text.replace("model_xml: models/lightbar_int8_openvino_model/lightbar.xml",
                        f"model_xml: {(ROOT / 'models/lightbar_int8_openvino_model/lightbar.xml').as_posix()}")
    cfg = tmp_path / "lb.yaml"
    cfg.write_text(text, encoding="utf-8")
    out = tmp_path / "x.jsonl"
    cb = EmergencyCallback(str(cfg), str(out), FPS, tracker="ours",
                           overrides={"lightbar.device": "NPU", "lightbar.cache_dir": str(blocker / "cache")})
    assert cb.lightbar is not None
    run(cb)
    cb.lightbar.close()
    recs = [json.loads(line) for line in out.read_text().splitlines()]
    assert len(recs) == 60 and recs[-1]["emergency_active"]
    assert cb.lightbar.submitted > 0  # crops of the flashing car went to the model
