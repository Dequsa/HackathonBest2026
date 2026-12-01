"""DL Streamer runner (Intel Ubuntu box only).

    python -m src.runners.dls clips/input.mp4 --out out/ [--print]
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


def build_pipeline(video: Path, out_dir: Path, config: Path, fps: float) -> str:
    cfg = load_config(config)
    d = cfg.detector
    out_video = out_dir / f"{video.stem}_annotated.mp4"
    kwarg = json.dumps({"config": str(config), "jsonl": str(out_dir / f"{video.stem}.jsonl"), "fps": fps,
                        "video": str(video)})
    # No gvatrack / gvawatermark: the callback tracks and draws with the dev runner's code.
    return " ! ".join([
        f"filesrc location={shlex.quote(str(video))}",
        "decodebin3",
        f"gvadetect model={d.model_xml} device={d.device} inference-interval={d.inference_interval} "
        f"threshold={d.conf_threshold}",
        "videoconvert",
        "video/x-raw,format=BGRx",
        f"gvapython module={CALLBACK} class=EmergencyCallback kwarg={shlex.quote(kwarg)}",
        "gvafpscounter",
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
    a = p.parse_args(argv)

    cap = cv2.VideoCapture(str(a.video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    cap.release()

    a.out.mkdir(parents=True, exist_ok=True)
    pipeline = build_pipeline(a.video, a.out, a.config, fps)
    if a.print:
        print(f"gst-launch-1.0 -e {pipeline}")
        return 0
    return subprocess.call(["gst-launch-1.0", "-e", *shlex.split(pipeline)])


if __name__ == "__main__":
    raise SystemExit(main())
