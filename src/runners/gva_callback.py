"""gvapython entry point for the DL Streamer runner (Intel Linux only).

Loaded by:  gvapython module=src/runners/gva_callback.py class=EmergencyCallback
            kwarg={"config": "config.yaml", "jsonl": "out/x.jsonl", "fps": 30}
Frames must arrive as BGRx (set caps before gvapython).
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repo root, for `src.*`

import cv2  # noqa: E402

from src.config import load_config  # noqa: E402
from src.flash import FlashState, analyze_frame, prune  # noqa: E402
from src.fps import FpsMeter  # noqa: E402
from src.output import JsonlWriter, build_record  # noqa: E402

VEHICLE_LABELS = {"car", "bus", "truck"}


class EmergencyCallback:
    def __init__(self, config: str = "config.yaml", jsonl: str = "out/out.jsonl", fps: float = 30.0) -> None:
        self.cfg = load_config(config)
        self.fps = float(fps)
        self.state = FlashState()
        self.writer = JsonlWriter(jsonl)
        self.meter = FpsMeter()
        self.pipeline_fps: float | None = None

    def process_frame(self, frame) -> bool:  # frame: gstgva.VideoFrame
        boxes, ids = [], []
        for roi in frame.regions():
            if roi.label() not in VEHICLE_LABELS:
                continue
            r = roi.rect()
            boxes.append((r.x, r.y, r.x + r.w, r.y + r.h))
            ids.append(roi.object_id() or id(roi))

        with frame.data() as data:  # writable BGRx view of the original frame
            bgr = cv2.cvtColor(data, cv2.COLOR_BGRA2BGR)
            result = analyze_frame(bgr, boxes, ids, self.state, self.fps, self.cfg.flash)
            prune(self.state, self.cfg.tracker.max_missed_frames)
            self.writer.write(build_record(result))

            for v in result.vehicles:
                if v.lightbar_box is not None:
                    x0, y0, x1, y1 = v.lightbar_box
                    cv2.rectangle(data, (x0, y0), (x1, y1), (255, 128, 0, 255), 2)
            if self.cfg.output.fps_overlay and self.pipeline_fps is not None:
                cv2.putText(data, f"Pipeline FPS: {self.pipeline_fps:.1f}", (10, 60),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255, 255), 2)
            banner = "EMERGENCY ACTIVE" if result.emergency_active else "clear"
            cv2.putText(data, banner, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                        (0, 0, 255, 255) if result.emergency_active else (255, 255, 255, 255), 2)

        # In a streaming pipeline, steady-state callback rate == end-to-end throughput.
        self.pipeline_fps = self.meter.tick()
        return True

    def __del__(self) -> None:
        self.writer.close()
