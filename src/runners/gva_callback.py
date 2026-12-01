"""gvapython entry point for the DL Streamer runner (src/runners/dls.py).

Loaded by:  gvapython module=src/runners/gva_callback.py class=EmergencyCallback
            kwarg={"config": "config.yaml", "jsonl": "out/x.jsonl", "fps": 30, "video": "in.mp4"}
Frames must arrive as BGRx (dls.py sets the caps before gvapython). All detection logic is the
shared src.pipeline.EmergencyPipeline, the same one the dev runner uses.
"""

from __future__ import annotations

import sys
from contextlib import ExitStack
from pathlib import Path

# Repo root on sys.path for `src.*`. gvapython may load this file without setting __file__;
# then the root is already importable (cwd = repo root, as dls.py / the Docker image use).
if "__file__" in globals():
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import cv2  # noqa: E402

from src.config import load_config  # noqa: E402
from src.fps import FpsMeter  # noqa: E402
from src.output import JsonlWriter, build_record, validate_record  # noqa: E402
from src.pipeline import EmergencyPipeline  # noqa: E402

VEHICLE_LABELS = {"car", "bus", "truck"}


def _write_flags():
    """Gst.MapFlags READ|WRITE for frame.data(), or None outside GStreamer (tests, dls_sim)."""
    try:
        import gi

        gi.require_version("Gst", "1.0")
        from gi.repository import Gst
    except (ImportError, ValueError):
        return None
    return Gst.MapFlags.READ | Gst.MapFlags.WRITE


class EmergencyCallback:
    def __init__(self, config: str = "config.yaml", jsonl: str = "out/out.jsonl", fps: float = 30.0,
                 video: str | None = None, validate: bool = True, live_audio: bool = False) -> None:
        """live_audio: the pipeline has the gvaaudiodetect branch; read the siren from it.
        Otherwise the siren comes from decoding `video` with ffmpeg (or is off)."""
        self.cfg = load_config(config)
        self.fps = float(fps)
        self.video = video
        self.live_audio = live_audio
        self.validate = validate
        self.interval = max(1, self.cfg.detector.inference_interval)
        self.use_gvatrack = self.cfg.dls.tracker == "gvatrack"
        self.writer = JsonlWriter(jsonl)
        self.meter = FpsMeter()
        self.pipeline_fps: float | None = None
        self.pipe: EmergencyPipeline | None = None  # built on the first frame (needs its size)
        self.size = (0, 0)
        self.siren_heard = False
        self.map_flags = _write_flags()

    def _start(self, width: int, height: int) -> EmergencyPipeline:
        self.size = (width, height)
        if self.live_audio:
            from src.audio.live import BOARD

            pipe = EmergencyPipeline(self.cfg, self.fps, self.size, siren=BOARD)
        else:
            pipe = EmergencyPipeline(self.cfg, self.fps, self.size, self.video)
        print(pipe.siren_status, file=sys.stderr, flush=True)
        return pipe

    def process_frame(self, frame) -> bool:  # frame: gstgva.VideoFrame
        boxes, ids = [], []
        for roi in frame.regions():
            if roi.label() not in VEHICLE_LABELS:
                continue
            r = roi.rect()  # original-frame pixels
            boxes.append((int(r.x), int(r.y), int(r.x + r.w), int(r.y + r.h)))
            ids.append(roi.object_id() if self.use_gvatrack else None)

        with ExitStack() as stack:
            data = self._pixels(stack, frame)  # BGRx view of the original frame, mapped for writing
            if self.pipe is None:  # frame size from the pixels themselves
                self.pipe = self._start(data.shape[1], data.shape[0])
            bgr = cv2.cvtColor(data, cv2.COLOR_BGRA2BGR)
            if self.use_gvatrack:
                keep = [i for i, t in enumerate(ids) if t is not None]
                result = self.pipe.step(bgr, tracked=([boxes[i] for i in keep], [ids[i] for i in keep]))
            else:
                # gvadetect runs on every `interval`-th frame; in between our Kalman tracker predicts.
                ran = (self.pipe.frame_idx % self.interval) == 0
                result = self.pipe.step(bgr, boxes if ran else None)

            record = build_record(result)
            if self.validate:
                validate_record(record, *self.size)
            self.writer.write(record)
            self.pipe.draw(data, result, self.pipeline_fps)

        if not self.live_audio and result.siren != self.siren_heard:  # (audio branch logs its own)
            self.siren_heard = result.siren
            t = self.pipe.frame_idx / self.fps
            print(f"siren {'heard' if result.siren else 'gone'} at {t:.1f} s", file=sys.stderr, flush=True)

        # In a streaming pipeline, steady-state callback rate == end-to-end throughput.
        self.pipeline_fps = self.meter.tick()
        return True

    def _pixels(self, stack: ExitStack, frame):
        """Map the frame READ|WRITE so the overlay reaches the encoder. frame.data() maps READ by
        default; for frames in iGPU memory (vapostproc) that is a temporary copy and the drawing
        is thrown away. If a write map is refused, fall back to READ once and say so."""
        if self.map_flags is not None:
            try:
                return stack.enter_context(frame.data(self.map_flags))
            except Exception as e:  # e.g. "Couldn't map VASurface buffer for writing"
                print(f"[dls] can't map frames for writing ({e}); the overlay may be missing. "
                      "Set dls.convert: videoconvert in config.yaml.", file=sys.stderr, flush=True)
                self.map_flags = None
        return stack.enter_context(frame.data())

    def close(self) -> None:
        """Flush outputs and stop the audio decoder (if any). Safe to call twice."""
        self.writer.close()
        if self.pipe is not None:
            self.pipe.close()
