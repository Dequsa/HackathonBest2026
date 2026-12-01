"""gvapython entry point for the DL Streamer runner (Intel Linux only).

Loaded by:  gvapython module=src/runners/gva_callback.py class=EmergencyCallback
            kwarg={"config": "config.yaml", "jsonl": "out/x.jsonl", "fps": 30, "video": "clips/x.mp4"}
Frames must arrive as BGRx (set caps before gvapython). gvadetect supplies the raw vehicle
detections; tracking, flash logic, CLIP/OCR decision, siren and drawing are the same code the
dev runner uses, so both runners behave the same.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repo root, for `src.*`

import cv2  # noqa: E402

from src.audio.listener import open_siren_listener  # noqa: E402
from src.config import load_config  # noqa: E402
from src.flash import FlashState, analyze_frame, prune  # noqa: E402
from src.fps import FpsMeter  # noqa: E402
from src.output import JsonlWriter, annotate, build_record  # noqa: E402
from src.tracking import IouTracker  # noqa: E402

VEHICLE_LABELS = {"car", "bus", "truck"}


class EmergencyCallback:
    def __init__(
        self, config: str = "config.yaml", jsonl: str = "out/out.jsonl", fps: float = 30.0, video: str = ""
    ) -> None:
        self.cfg = load_config(config)
        self.fps = float(fps)
        self.writer = JsonlWriter(jsonl)
        self.meter = FpsMeter()
        self.pipeline_fps: float | None = None
        self.tracker: IouTracker | None = None  # created on the first frame (needs its size)
        self.state = FlashState()
        self.idx = 0
        self.decider = None
        if self.cfg.classifier.enabled:
            from src.classify.decision import EmergencyDecider

            self.decider = EmergencyDecider(self.cfg, self.fps)
        self.listener = None
        if video:
            self.listener, status = open_siren_listener(video, self.cfg)
            print(status)

    def process_frame(self, frame) -> bool:  # frame: gstgva.VideoFrame
        detections = []
        for roi in frame.regions():
            if roi.label() in VEHICLE_LABELS:
                r = roi.rect()
                detections.append((r.x, r.y, r.x + r.w, r.y + r.h))

        with frame.data() as data:  # writable BGRx view of the original frame
            bgr = cv2.cvtColor(data, cv2.COLOR_BGRA2BGR)  # clean copy for the analysis
            if self.tracker is None:
                self.tracker = IouTracker(self.cfg.tracker, frame_size=(bgr.shape[1], bgr.shape[0]))
            # gvadetect runs on frames 0, N, 2N...; the tracker predicts in between.
            if self.idx % self.cfg.detector.inference_interval == 0:
                boxes, ids = self.tracker.update(detections)
            else:
                boxes, ids = self.tracker.predict()

            siren = self.listener.heard_at((self.idx + 1) / self.fps) if self.listener else False
            if self.decider is not None:
                result = self.decider.step(bgr, boxes, ids, siren=siren)
            else:
                result = analyze_frame(bgr, boxes, ids, self.state, self.fps, self.cfg.flash, siren=siren)
                prune(self.state, self.cfg.tracker.max_missed_frames)
            self.writer.write(build_record(result))

            fps = self.pipeline_fps if self.cfg.output.fps_overlay else None
            annotate(data, result, fps, self.cfg.output.draw_all_tracks)
            if self.decider is not None:
                self.decider.draw(data)

        # In a streaming pipeline, steady-state callback rate == end-to-end throughput.
        self.pipeline_fps = self.meter.tick()
        self.idx += 1
        return True

    def close(self) -> None:
        self.writer.close()
        if self.listener is not None:
            self.listener.close()
            self.listener = None

    def __del__(self) -> None:
        if hasattr(self, "listener"):
            self.close()
