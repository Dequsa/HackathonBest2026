from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from src.config import load_config
from src.detect.yolo import decode, letterbox
from src.flash import FrameResult, VehicleResult
from src.flash.temporal import FlashVerdict
from src.output import build_record, validate_record

ROOT = Path(__file__).resolve().parents[1]
VERDICT = FlashVerdict(True, 0.9, 0.2, 3, 3.0, -0.8)


def test_inactive_has_empty_vehicles() -> None:
    rec = build_record(FrameResult(False, [], []))
    assert rec == {"emergency_active": False, "vehicles": []}
    validate_record(rec, 640, 360)


def test_active_record_matches_schema() -> None:
    v = VehicleResult(1, (10, 20, 110, 120), 0.87, (30, 20, 90, 30), VERDICT)
    rec = build_record(FrameResult(True, [v], [v]))
    validate_record(rec, 640, 360)
    assert rec["vehicles"][0] == {
        "confidence": 0.87,
        "box_2d": [10, 20, 110, 120],
        "lightbar_box_2d": [30, 20, 90, 30],
    }


def test_validate_rejects_out_of_frame_box() -> None:
    rec = {"emergency_active": True, "vehicles": [{"confidence": 0.5, "box_2d": [0, 0, 700, 10]}]}
    with pytest.raises(ValueError):
        validate_record(rec, 640, 360)


def test_validate_rejects_vehicles_when_inactive() -> None:
    rec = {"emergency_active": False, "vehicles": [{"confidence": 0.5, "box_2d": [0, 0, 1, 1]}]}
    with pytest.raises(ValueError):
        validate_record(rec, 640, 360)


def test_config_yaml_loads() -> None:
    cfg = load_config(ROOT / "config.yaml")
    assert cfg.flash.blue_hue == (100, 130)


def test_yolo_decode_rescales_to_original_frame() -> None:
    cfg = load_config(ROOT / "config.yaml").detector
    frame = np.zeros((720, 1280, 3), np.uint8)
    _, scale, pad = letterbox(frame, cfg.input_size)  # 0.5, (0, 140)
    out = np.zeros((1, 84, 1), np.float32)
    # A car box centred at (640, 360) of size 200x100 in original pixels -> model space
    out[0, :4, 0] = [640 * scale + pad[0], 360 * scale + pad[1], 200 * scale, 100 * scale]
    out[0, 4 + 2, 0] = 0.9  # class 2 = car
    dets = decode(out, scale, pad, frame.shape, cfg)
    assert len(dets) == 1
    assert dets[0].box == (540, 310, 740, 410)
