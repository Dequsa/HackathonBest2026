"""DL Streamer runner (Intel Ubuntu box only).

    python -m src.runners.dls clips/input.mp4 --out out/ [--print] [--tracker ours|gvatrack] [--watermark]

GPU: decode (decodebin3 / VA-API), YOLO (gvadetect), encode (vah264enc). CPU: the gvapython
callback (src/runners/gva_callback.py) with the same decision logic as the dev runner.
"""

from __future__ import annotations

import argparse
import json
import shlex
import subprocess
from pathlib import Path

import cv2

from src.config import load_config

CALLBACK = Path(__file__).with_name("gva_callback.py")


def build_pipeline(video: Path, out_dir: Path, config: Path, fps: float,
                   tracker: str = "ours", watermark: bool = False, device: str | None = None) -> str:
    """tracker="ours": our Kalman tracker in the callback (gvadetect must run every frame,
    since the callback can't tell skipped frames from frames without vehicles).
    tracker="gvatrack": Intel's tracker, honours detector.inference_interval.
    watermark: also draw every gvadetect box (debug); the callback draws the alerts itself."""
    cfg = load_config(config)
    d = cfg.detector
    interval = 1 if tracker == "ours" else d.inference_interval
    out_video = out_dir / f"{video.stem}_annotated.mp4"
    kwarg = json.dumps({"config": str(config), "jsonl": str(out_dir / f"{video.stem}.jsonl"), "fps": fps,
                        "video": str(video), "tracker": tracker})
    return " ! ".join([
        f"filesrc location={shlex.quote(str(video))}",
        "decodebin3",
        f"gvadetect model={d.model_xml} device={device or d.device} inference-interval={interval} "
        f"threshold={d.conf_threshold}",
        *(["gvatrack tracking-type=short-term-imageless"] if tracker == "gvatrack" else []),
        "videoconvert",
        "video/x-raw,format=BGRx",
        f"gvapython module={CALLBACK} class=EmergencyCallback kwarg={shlex.quote(kwarg)}",
        "gvafpscounter",
        *(["gvawatermark"] if watermark else []),
        "videoconvert",
        "vah264enc",
        "h264parse",
        "mp4mux",
        f"filesink location={shlex.quote(str(out_video))}",
    ])


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Emergency vehicle detection (DL Streamer runner)")
    p.add_argument("video", type=Path)
    p.add_argument("--out", type=Path, default=Path("out"))
    p.add_argument("--config", type=Path, default=Path("config.yaml"))
    p.add_argument("--print", action="store_true", help="print the gst-launch pipeline and exit")
    p.add_argument("--tracker", choices=("ours", "gvatrack"), default="ours",
                   help="ours = Kalman tracker in the callback (default, as the dev runner); gvatrack = Intel's")
    p.add_argument("--watermark", action="store_true", help="also draw every detection (gvawatermark)")
    p.add_argument("--device", default=None, help="override detector.device for gvadetect (GPU/NPU/CPU)")
    a = p.parse_args(argv)

    cap = cv2.VideoCapture(str(a.video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    cap.release()

    a.out.mkdir(parents=True, exist_ok=True)
    pipeline = build_pipeline(a.video, a.out, a.config, fps, a.tracker, a.watermark, a.device)
    if a.print:
        print(f"gst-launch-1.0 -e {pipeline}")
        return 0
    return subprocess.call(["gst-launch-1.0", "-e", *shlex.split(pipeline)])


if __name__ == "__main__":
    raise SystemExit(main())
