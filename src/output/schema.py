"""Required per-frame JSON schema: build and validate records."""

from __future__ import annotations

from typing import Any

from src.flash import FrameResult


def build_record(result: FrameResult) -> dict[str, Any]:
    """FrameResult -> required schema. `vehicles` is empty whenever inactive."""
    if not result.emergency_active:
        return {"emergency_active": False, "vehicles": []}
    vehicles = []
    for v in result.vehicles:
        item: dict[str, Any] = {
            "confidence": round(float(v.confidence), 4),
            "box_2d": [int(c) for c in v.box],
        }
        if v.lightbar_box is not None:
            item["lightbar_box_2d"] = [int(c) for c in v.lightbar_box]
        vehicles.append(item)
    return {"emergency_active": True, "vehicles": vehicles}


def _check_box(box: Any, width: int, height: int, name: str) -> None:
    if not (isinstance(box, list) and len(box) == 4 and all(isinstance(c, int) for c in box)):
        raise ValueError(f"{name} must be 4 ints, got {box!r}")
    x0, y0, x1, y1 = box
    if not (0 <= x0 <= x1 <= width and 0 <= y0 <= y1 <= height):
        raise ValueError(f"{name} {box} outside frame {width}x{height}")


def validate_record(rec: dict[str, Any], width: int, height: int) -> None:
    """Raise ValueError if a record breaks the required schema."""
    if set(rec) != {"emergency_active", "vehicles"}:
        raise ValueError(f"unexpected top-level keys: {sorted(rec)}")
    if not isinstance(rec["emergency_active"], bool):
        raise ValueError("emergency_active must be bool")
    if not rec["emergency_active"] and rec["vehicles"]:
        raise ValueError("vehicles must be empty when emergency_active is false")
    for v in rec["vehicles"]:
        if not 0.0 <= float(v["confidence"]) <= 1.0:
            raise ValueError(f"confidence out of range: {v['confidence']}")
        _check_box(v["box_2d"], width, height, "box_2d")
        if "lightbar_box_2d" in v:
            _check_box(v["lightbar_box_2d"], width, height, "lightbar_box_2d")
