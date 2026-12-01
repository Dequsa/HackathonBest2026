"""JSONL metadata writer and video annotation."""

from __future__ import annotations

import json
from pathlib import Path
from types import TracebackType
from typing import Any

import cv2
import numpy as np

from src.flash import FrameResult

RED = (0, 0, 255)
BLUE = (255, 128, 0)
GREY = (160, 160, 160)
WHITE = (255, 255, 255)


class JsonlWriter:
    """One JSON object per line; line N = frame N."""

    def __init__(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        # Line-buffered: every frame reaches disk even if the process ends abruptly
        # (gst-launch does not finalise the embedded Python of gvapython).
        self._f = open(path, "w", encoding="utf-8", buffering=1)

    def write(self, record: dict[str, Any]) -> None:
        self._f.write(json.dumps(record, separators=(",", ":")) + "\n")

    def close(self) -> None:
        if not self._f.closed:
            self._f.close()

    def __enter__(self) -> JsonlWriter:
        return self

    def __exit__(self, *exc: type[BaseException] | BaseException | TracebackType | None) -> None:
        self.close()


def annotate(frame: np.ndarray, result: FrameResult, fps: float | None, draw_all_tracks: bool) -> None:
    """Draw boxes, lightbars and the FPS overlay in place."""
    if draw_all_tracks:
        for v in result.all_tracks:
            if not v.active:
                cv2.rectangle(frame, v.box[:2], v.box[2:], GREY, 1)
    for v in result.vehicles:
        cv2.rectangle(frame, v.box[:2], v.box[2:], RED, 2)
        cv2.putText(frame, f"EMERGENCY {v.confidence:.2f}", (v.box[0], max(15, v.box[1] - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, RED, 2)
        if v.lightbar_box is not None:
            cv2.rectangle(frame, v.lightbar_box[:2], v.lightbar_box[2:], BLUE, 2)

    banner = "EMERGENCY ACTIVE" if result.emergency_active else "clear"
    cv2.putText(frame, banner, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                RED if result.emergency_active else WHITE, 2)
    if fps is not None:
        cv2.putText(frame, f"Pipeline FPS: {fps:.1f}", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, WHITE, 2)
    if result.siren:
        cv2.putText(frame, "SIREN HEARD", (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.7, BLUE, 2)
