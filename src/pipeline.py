"""Per-frame logic shared by every runner: track -> siren -> flash (x CLIP) -> result -> overlay.

The runners only supply frames and vehicle detections:
  - dev runner (OpenCV + OpenVINO): YoloDetector boxes
  - DL Streamer runner (gvapython): gvadetect regions, optionally already tracked by gvatrack

    pipe = EmergencyPipeline(cfg, fps, (w, h), video)
    result = pipe.step(frame_bgr, detections)   # detections=None on frames the detector skipped
    pipe.draw(frame, result, pipeline_fps)
"""

from __future__ import annotations

from pathlib import Path
from typing import Protocol, Sequence

import numpy as np

from src.audio.listener import SirenListener, open_siren_listener
from src.config import Config
from src.flash import FlashState, FrameResult, analyze_frame, prune
from src.flash.color import Box
from src.output import annotate
from src.scenecut import SceneCut
from src.tracking import IouTracker


class SirenSource(Protocol):
    def heard_at(self, t: float) -> bool: ...


class EmergencyPipeline:
    def __init__(self, cfg: Config, fps: float, frame_size: tuple[int, int],
                 video: str | Path | None = None, siren: SirenSource | None = None) -> None:
        """siren: live source (DL Streamer audio branch). Without it, `video` is decoded with
        ffmpeg for the siren (dev runner); with neither, no siren."""
        self.cfg, self.fps = cfg, fps
        self.tracker = IouTracker(cfg.tracker, frame_size=frame_size)  # keeps predicted boxes in frame
        self.cuts = SceneCut(cfg.tracker)  # hard cuts in edited videos -> fresh track IDs
        self._cut_pending = False
        self.state = FlashState()
        self.decider = None
        if cfg.classifier.enabled:  # flash x CLIP "is it an emergency vehicle?" (src/classify/decision.py)
            from src.classify.decision import EmergencyDecider

            self.decider = EmergencyDecider(cfg, fps)
        self.listener: SirenListener | None = None
        self.siren: SirenSource | None = siren
        self.siren_status = "siren: off (no audio source)"
        if siren is not None:
            self.siren_status = "siren: on (live audio branch)"
        elif video is not None:
            self.listener, self.siren_status = open_siren_listener(video, cfg)
            self.siren = self.listener
        self.frame_idx = 0
        self.alert_frames = 0
        self.siren_frames = 0
        self.first_alert: int | None = None

    def step(self, frame: np.ndarray, detections: Sequence[Box] | None = None,
             tracked: tuple[Sequence[Box], Sequence[int]] | None = None) -> FrameResult:
        """One frame (BGR, original resolution).

        detections: vehicle boxes from this frame's detector run, or None if the detector
                     skipped this frame (the Kalman tracker predicts the boxes instead).
        tracked:     (boxes, track_ids) from an external tracker (gvatrack); skips ours.
        """
        if tracked is None:
            self._cut_pending |= self.cuts.step(frame)  # held until the detector's next run
        if tracked is not None:
            boxes, ids = list(tracked[0]), list(tracked[1])
        elif detections is not None:
            boxes, ids = self.tracker.update(list(detections), cut=self._cut_pending)
            self._cut_pending = False
        else:
            boxes, ids = self.tracker.predict()

        # Audio up to the end of this frame -> is a siren heard? (False without audio)
        siren = self.siren.heard_at((self.frame_idx + 1) / self.fps) if self.siren else False

        # Exactly one flash analysis per frame: the classifier path runs its own (blue and red).
        if self.decider is not None:
            result = self.decider.step(frame, boxes, ids, siren=siren)
        else:
            result = analyze_frame(frame, boxes, ids, self.state, self.fps, self.cfg.flash, siren=siren)
            prune(self.state, self.cfg.tracker.max_missed_frames)

        self.siren_frames += siren
        if result.emergency_active:
            self.alert_frames += 1
            if self.first_alert is None:
                self.first_alert = self.frame_idx
        self.frame_idx += 1
        return result

    def draw(self, frame: np.ndarray, result: FrameResult, pipeline_fps: float | None) -> None:
        """Boxes, lightbars, banner, FPS, siren and CLIP scores, in place (BGR or BGRx)."""
        annotate(frame, result, pipeline_fps if self.cfg.output.fps_overlay else None,
                 self.cfg.output.draw_all_tracks)
        if self.decider is not None:
            self.decider.draw(frame)

    def summary(self, pipeline_fps: float | None) -> str:
        return (f"frames={self.frame_idx} alert_frames={self.alert_frames} "
                f"first_alert_frame={self.first_alert} siren_frames={self.siren_frames} "
                f"last_fps={pipeline_fps or 0:.1f}")

    def close(self) -> None:
        if self.listener is not None:
            self.listener.close()
            self.listener = None
            self.siren = None
