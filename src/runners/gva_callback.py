"""gvapython entry point for the DL Streamer runner (Intel Linux only).

Loaded by:  gvapython module=src/runners/gva_callback.py class=EmergencyCallback
            kwarg={"config": "config.yaml", "jsonl": "out/x.jsonl", "fps": 30,
                   "video": "clips/x.mp4", "tracker": "ours", "live": "127.0.0.1:9000"}
Frames must arrive as BGRx (set caps before gvapython).

Same decision logic as the dev runner: DL Streamer does decode, YOLO (gvadetect) and encode on
the Intel GPU; this callback runs, per frame, on the CPU:
  vehicle boxes from gvadetect -> track IDs (gvatrack's, or our Kalman tracker with tracker="ours")
  -> siren from the audio track (if any) -> EmergencyDecider (flash x CLIP, red lights, neighbours)
     or the plain flash logic when classifier.enabled is false
  -> JSONL record + the same annotation as the dev runner, drawn into the frame
  -> (live="host:port") the annotated frame + its info streamed to the web UI (src/ui/server.py).
"""

from __future__ import annotations

import sys
import time
from dataclasses import replace
from pathlib import Path

try:  # repo root, for `src.*`; gvapython executes this file without defining __file__
    _ROOT = Path(__file__).resolve().parents[2]
except NameError:
    _ROOT = Path.cwd()  # dls.py runs gst-launch from the repo root
sys.path.insert(0, str(_ROOT))

import cv2  # noqa: E402

from src.audio.listener import show_siren, siren_for_decision  # noqa: E402
from src.config import load_config  # noqa: E402
from src.flash import FlashState, analyze_frame, prune  # noqa: E402
from src.fps import FpsMeter, Pacer  # noqa: E402
from src.output import JsonlWriter, build_record, make_hud  # noqa: E402
from src.tracking import IouTracker  # noqa: E402

VEHICLE_LABELS = {"car", "bus", "truck"}


def _apply_overrides(cfg, overrides: dict):
    """{"section.key": value} on top of config.yaml, e.g. {"classifier.device": "NPU"} from
    the runner's --clip-device: lets src/runners/dls.py split the models across devices."""
    for key, value in overrides.items():
        section, name = key.split(".", 1)
        cfg = replace(cfg, **{section: replace(getattr(cfg, section), **{name: value})})
    return cfg


class EmergencyCallback:
    def __init__(self, config: str = "config.yaml", jsonl: str = "out/out.jsonl", fps: float = 30.0,
                 video: str = "", tracker: str = "gvatrack", overrides: dict | None = None,
                 live: str = "", realtime: bool = False) -> None:
        self.cfg = _apply_overrides(load_config(config), overrides or {})
        self.fps = float(fps)
        self.state = FlashState()
        self.writer = JsonlWriter(jsonl)
        self.meter = FpsMeter()
        self.pipeline_fps: float | None = None
        self.idx = 0
        self._t = [0.0, 0.0, 0.0, 0]  # prep / decide / draw seconds, vehicles (for _timing)
        self._seen: set[tuple[str, int]] = set()
        self.use_our_tracker = tracker == "ours"
        self.tracker: IouTracker | None = None  # created on the first frame (needs the frame size)

        self.decider = None
        if self.cfg.classifier.enabled:
            from src.classify.decision import EmergencyDecider

            self.decider = EmergencyDecider(self.cfg, self.fps)

        from src.detect.lightbar import open_lightbar_stage  # noqa: E402  (assist model, NPU)

        self.lightbar, lb_status = open_lightbar_stage(self.cfg.lightbar)
        print(lb_status, flush=True)

        self.listener = None
        if video:
            from src.audio.listener import open_siren_listener

            self.listener, status = open_siren_listener(video, self.cfg)
            print(status, flush=True)

        self.hud = make_hud(self.cfg, self.fps, self.decider, self.lightbar, siren=self.listener is not None)

        self.pacer = Pacer(self.fps) if realtime else None  # live-camera speed (dls.py --realtime)
        self.live = None
        if live:  # web UI: shrink + JPEG in a background thread, never blocks this callback
            from src.ui.explain import explain
            from src.ui.feed import LiveFeed, frame_info

            self.live, self._frame_info, self._explain = LiveFeed(live), frame_info, explain

    def _is_vehicle(self, roi) -> bool:
        """By label name, or by COCO class id when the IR carries no label names."""
        label = roi.label() or ""
        try:
            label_id = int(roi.label_id())
        except Exception:  # older gstgva without label_id()
            label_id = -1
        if (label, label_id) not in self._seen:  # log what gvadetect delivers (first frames)
            self._seen.add((label, label_id))
            print(f"[gva] detection label={label!r} label_id={label_id}", file=sys.stderr, flush=True)
        if label:
            return label in VEHICLE_LABELS
        return label_id in self.cfg.detector.class_ids

    def _vehicles(self, frame) -> tuple[list[tuple[int, int, int, int]], list[int]]:
        boxes, ids = [], []
        for roi in frame.regions():
            if not self._is_vehicle(roi):
                continue
            r = roi.rect()
            boxes.append((int(r.x), int(r.y), int(r.x + r.w), int(r.y + r.h)))
            ids.append(roi.object_id() or id(roi))
        return boxes, ids

    def process_frame(self, frame) -> bool:  # frame: gstgva.VideoFrame
        if self.pacer:  # --realtime: frame N not before N / fps seconds after the first one
            self.pacer.wait(self.idx)
        t0 = time.perf_counter()
        boxes, ids = self._vehicles(frame)
        with frame.data() as data:  # writable BGRx view of the original frame
            h, w = data.shape[:2]
            if self.use_our_tracker:  # Kalman tracker on gvadetect's boxes (gvatrack left out)
                if self.tracker is None:
                    self.tracker = IouTracker(self.cfg.tracker, frame_size=(w, h))
                boxes, ids = self.tracker.update(boxes)
            heard = self.listener.heard_at((self.idx + 1) / self.fps) if self.listener else False
            siren = siren_for_decision(heard, self.cfg)  # False unless siren.affects_decision

            bgr = cv2.cvtColor(data, cv2.COLOR_BGRA2BGR)
            t1 = time.perf_counter()
            hints = self.lightbar.hints() if self.lightbar else None
            if self.decider is not None:
                result = self.decider.step(bgr, boxes, ids, siren=siren, hints=hints, siren_heard=heard)
            else:
                result = analyze_frame(bgr, boxes, ids, self.state, self.fps, self.cfg.flash, siren=siren,
                                       hints=hints, lb_cfg=self.cfg.lightbar if self.lightbar else None)
                prune(self.state, self.cfg.tracker.max_missed_frames)
            result = show_siren(result, heard, self.cfg)  # "SIREN HEARD" on the video (+ small confidence bonus)
            if self.lightbar:  # async on the NPU, answers arrive a frame or two later
                self.lightbar.submit(bgr, result.all_tracks, self.idx)
                self.lightbar.prune(self.decider.blue_state.tracks if self.decider is not None
                                    else self.state.tracks)
            t2 = time.perf_counter()
            record = build_record(result)
            self.writer.write(record)

            # Same overlay as the dev runner (src/output/hud.py): status, FPS, TTAL, devices,
            # alert boxes with their reason, lightbars, CLIP p, this frame's JSON.
            self.hud.draw(data, result, record, self.pipeline_fps if self.cfg.output.fps_overlay else None,
                          self.cfg.output.draw_all_tracks)
            if self.live is not None:
                details = self._explain(result, self.cfg, data.shape, self.idx, self.decider,
                                        self.state, hints)
                self.live.publish(data, self._frame_info(self.idx, self.fps, self.pipeline_fps, result,
                                                         record, self.hud, details))

        # In a streaming pipeline, steady-state callback rate == end-to-end throughput.
        self.pipeline_fps = self.meter.tick()
        self.idx += 1
        self._timing(t0, t1, t2, time.perf_counter(), len(boxes))
        return True

    def _timing(self, t0: float, t1: float, t2: float, t3: float, n: int) -> None:
        """Where the CPU time of the callback goes; printed every 150 frames. If 'total' is
        close to 1000 / pipeline FPS, the Python callback is the bottleneck, not the iGPU/NPU."""
        acc = self._t
        acc[0] += t1 - t0; acc[1] += t2 - t1; acc[2] += t3 - t2; acc[3] += n
        if self.idx % 150 == 0:
            k = 1000.0 / 150
            print(f"[callback] frames {self.idx - 149}-{self.idx}: prep {acc[0] * k:.1f} ms  "
                  f"decide {acc[1] * k:.1f} ms  draw+json {acc[2] * k:.1f} ms  "
                  f"total {(acc[0] + acc[1] + acc[2]) * k:.1f} ms/frame  vehicles {acc[3] / 150:.1f}  "
                  f"pipeline {self.pipeline_fps or 0:.1f} FPS", flush=True)
            self._t = [0.0, 0.0, 0.0, 0]

    def __del__(self) -> None:
        self.writer.close()
        if getattr(self, "live", None) is not None:
            self.live.close({"frames": self.idx, "first_alert": self.hud.first_alert})
        if getattr(self, "lightbar", None):
            self.lightbar.close()
        if self.listener:
            self.listener.close()
