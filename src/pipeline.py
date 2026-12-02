"""Per-frame logic of the dev runner as one object, for the local web UI (src/ui/server.py).

    pipe = EmergencyPipeline(cfg, fps, (w, h), video)
    result = pipe.step(frame_bgr, detections)   # detections=None on frames the detector skipped
    pipe.draw(frame, result, pipeline_fps)
    pipe.close()

Same steps, in the same order, as src/runners/dev.py: our tracker -> siren -> flash x CLIP
(EmergencyDecider) with the lightbar model's hints -> lightbar crops submitted -> HUD.
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np

from src.audio.listener import open_siren_listener, show_siren, siren_for_decision
from src.config import Config
from src.detect.lightbar import open_lightbar_stage
from src.flash import FlashState, FrameResult, analyze_frame, prune
from src.flash.color import Box
from src.output import build_record, make_hud
from src.tracking import IouTracker


class EmergencyPipeline:
    def __init__(self, cfg: Config, fps: float, frame_size: tuple[int, int],
                 video: str | Path | None = None) -> None:
        self.cfg, self.fps = cfg, fps
        self.tracker = IouTracker(cfg.tracker, frame_size=frame_size)
        self.state = FlashState()
        self.decider = None
        if cfg.classifier.enabled:
            from src.classify.decision import EmergencyDecider

            self.decider = EmergencyDecider(cfg, fps)
        self.listener, self.siren_status = (open_siren_listener(video, cfg) if video is not None
                                            else (None, "siren: off (no audio source)"))
        self.lightbar, self.lightbar_status = open_lightbar_stage(cfg.lightbar)
        self.hud = make_hud(cfg, fps, self.decider, self.lightbar, siren=self.listener is not None)
        self.frame_idx = 0
        self.alert_frames = 0
        self.first_alert: int | None = None

    def step(self, frame: np.ndarray, detections: Sequence[Box] | None = None) -> FrameResult:
        """One BGR frame at original resolution; detections=None -> the tracker predicts."""
        if detections is not None:
            boxes, ids = self.tracker.update(list(detections))
        else:
            boxes, ids = self.tracker.predict()
        heard = self.listener.heard_at((self.frame_idx + 1) / self.fps) if self.listener else False
        siren = siren_for_decision(heard, self.cfg)  # False unless siren.affects_decision
        hints = self.lightbar.hints() if self.lightbar else None
        if self.decider is not None:
            result = self.decider.step(frame, boxes, ids, siren=siren, hints=hints)
        else:
            result = analyze_frame(frame, boxes, ids, self.state, self.fps, self.cfg.flash, siren=siren,
                                   hints=hints, lb_cfg=self.cfg.lightbar if self.lightbar else None)
            prune(self.state, self.cfg.tracker.max_missed_frames)
        result = show_siren(result, heard, self.cfg)  # "SIREN HEARD" on the video (+ small confidence bonus)
        if self.lightbar:
            self.lightbar.submit(frame, result.all_tracks, self.frame_idx)
            self.lightbar.prune(self.decider.blue_state.tracks if self.decider is not None
                                else self.state.tracks)
        if result.emergency_active:
            self.alert_frames += 1
            if self.first_alert is None:
                self.first_alert = self.frame_idx
        self.frame_idx += 1
        return result

    def draw(self, frame: np.ndarray, result: FrameResult, pipeline_fps: float | None) -> None:
        self.hud.draw(frame, result, build_record(result),
                      pipeline_fps if self.cfg.output.fps_overlay else None, self.cfg.output.draw_all_tracks)

    def close(self) -> None:
        if self.listener is not None:
            self.listener.close()
            self.listener = None
        if self.lightbar is not None:
            self.lightbar.close()
            self.lightbar = None
