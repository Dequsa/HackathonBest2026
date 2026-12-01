"""The DL Streamer callback, driven by a stand-in for gstgva.VideoFrame (no DL Streamer needed)."""

from __future__ import annotations

import json
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import yaml

from src.output import validate_record
from src.runners.gva_callback import EmergencyCallback
from tests.test_flash import CAR, H, W, blink

ROOT = Path(__file__).resolve().parents[1]


class FakeRegion:
    def __init__(self, box: tuple[int, int, int, int], label: str) -> None:
        self.box, self._label = box, label

    def label(self) -> str:
        return self._label

    def rect(self) -> SimpleNamespace:
        x0, y0, x1, y1 = self.box
        return SimpleNamespace(x=x0, y=y0, w=x1 - x0, h=y1 - y0)


class FakeFrame:
    def __init__(self, bgr: np.ndarray, regions: list[FakeRegion]) -> None:
        self.bgrx = np.dstack([bgr, np.zeros(bgr.shape[:2], np.uint8)])
        self._regions = regions

    def regions(self) -> list[FakeRegion]:
        return self._regions

    @contextmanager
    def data(self, flag: object = None):
        self.flags = getattr(self, "flags", []) + [flag]
        if flag is not None and getattr(self, "refuse_write", False):
            raise RuntimeError("Couldn't map VASurface buffer for writing")
        yield self.bgrx


def make_config(tmp_path: Path, interval: int) -> Path:
    raw = yaml.safe_load((ROOT / "config.yaml").read_text())
    raw["classifier"]["enabled"] = False  # CLIP weights aren't part of the unit tests
    raw["detector"]["inference_interval"] = interval
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(raw))
    return path


def run(tmp_path: Path, interval: int = 1) -> tuple[list[dict], FakeFrame]:
    out = tmp_path / "out.jsonl"
    cb = EmergencyCallback(str(make_config(tmp_path, interval)), str(out), fps=30.0)
    for i, bgr in enumerate(blink(hz=3, seconds=2)):
        detected = i % interval == 0  # gvadetect leaves skipped frames without regions
        regions = [FakeRegion(CAR, "car"), FakeRegion((0, 0, 50, 50), "person")] if detected else []
        frame = FakeFrame(bgr, regions)
        assert cb.process_frame(frame)
    cb.close()
    return [json.loads(line) for line in out.read_text().splitlines()], frame


def test_callback_alerts_writes_schema_and_draws(tmp_path: Path) -> None:
    records, last = run(tmp_path)
    assert len(records) == 60
    for r in records:
        validate_record(r, W, H)
    assert records[-1]["emergency_active"] and records[-1]["vehicles"][0]["box_2d"] == list(CAR)
    x0, y0 = CAR[:2]
    assert tuple(last.bgrx[y0 + 100, x0, :3]) == (0, 0, 255)  # red box drawn on the output frame


def test_callback_keeps_the_vehicle_between_detector_runs(tmp_path: Path) -> None:
    records, _ = run(tmp_path, interval=3)
    assert records[-1]["emergency_active"]  # skipped frames are filled by the tracker


def _one_frame(tmp_path: Path, refuse_write: bool) -> tuple[EmergencyCallback, FakeFrame]:
    cb = EmergencyCallback(str(make_config(tmp_path, 1)), str(tmp_path / "o.jsonl"), fps=30.0)
    cb.map_flags = "READ|WRITE"  # stand-in for Gst.MapFlags (no GStreamer in the unit tests)
    frame = FakeFrame(blink(hz=3, seconds=1)[0], [FakeRegion(CAR, "car")])
    frame.refuse_write = refuse_write
    assert cb.process_frame(frame)
    cb.close()
    return cb, frame


def test_callback_maps_frames_for_writing(tmp_path: Path) -> None:
    """READ-only maps of iGPU (vapostproc) frames are copies: the overlay would be lost."""
    cb, frame = _one_frame(tmp_path, refuse_write=False)
    assert frame.flags == ["READ|WRITE"] and cb.map_flags == "READ|WRITE"


def test_callback_falls_back_when_write_map_is_refused(tmp_path: Path) -> None:
    cb, frame = _one_frame(tmp_path, refuse_write=True)
    assert frame.flags == ["READ|WRITE", None] and cb.map_flags is None  # warned once, then READ
