"""Dev runner: OpenCV decode/encode + OpenVINO on CPU. Works on macOS.

    python -m src.runners.dev clips/input.mp4 --out out/
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from pathlib import Path

import cv2

from src.config import load_config
from src.detect.yolo import YoloDetector
from src.fps import FpsMeter
from src.output import JsonlWriter, build_record, validate_record
from src.pipeline import EmergencyPipeline


WINDOW = "emergency detection (q: quit, space: pause)"


def run(video: Path, out_dir: Path, config_path: Path, device: str | None, validate: bool,
        ignore_regions: tuple[tuple[float, float, float, float], ...] = (), show: bool = False,
        show_width: int = 960) -> int:
    cfg = load_config(config_path)
    if ignore_regions:
        cfg = replace(cfg, flash=replace(cfg.flash, ignore_regions=cfg.flash.ignore_regions + ignore_regions))
    det_cfg = cfg.detector if device is None else replace(cfg.detector, device=device)

    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        print(f"Cannot open {video}", file=sys.stderr)
        return 1
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    out_dir.mkdir(parents=True, exist_ok=True)
    out_video = out_dir / f"{video.stem}_annotated.mp4"
    out_json = out_dir / f"{video.stem}.jsonl"
    writer = cv2.VideoWriter(str(out_video), cv2.VideoWriter_fourcc(*"mp4v"), src_fps, (w, h))

    detector = YoloDetector(det_cfg)
    pipe = EmergencyPipeline(cfg, src_fps, (w, h), video)
    print(pipe.siren_status)
    meter = FpsMeter()
    fps: float | None = None

    with JsonlWriter(out_json) as jw:
        idx = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            dets = [d.box for d in detector(frame)] if idx % det_cfg.inference_interval == 0 else None
            result = pipe.step(frame, dets)

            record = build_record(result)
            if validate:
                validate_record(record, w, h)
            jw.write(record)

            pipe.draw(frame, result, fps)
            writer.write(frame)
            fps = meter.tick()  # measured after encode -> whole pipeline
            idx += 1
            if show:  # live view of the annotated frames; q / Esc stops, space pauses
                if idx == 1:  # resizable window, scaled to show_width (drag its corner to change)
                    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
                    cv2.resizeWindow(WINDOW, show_width, int(h * show_width / w))
                cv2.imshow(WINDOW, frame)
                key = cv2.waitKey(1) & 0xFF
                if key == ord(" "):
                    key = cv2.waitKey(0) & 0xFF
                if key in (ord("q"), 27):
                    break

    if show:
        cv2.destroyAllWindows()
    cap.release()
    writer.release()
    pipe.close()
    print(pipe.summary(fps))
    print(f"video: {out_video}\njsonl: {out_json}")
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Emergency vehicle detection (dev runner)")
    p.add_argument("video", type=Path, help="input MP4")
    p.add_argument("--out", type=Path, default=Path("out"))
    p.add_argument("--config", type=Path, default=Path("config.yaml"))
    p.add_argument("--device", default=None, help="override detector.device (CPU/GPU/NPU/AUTO)")
    p.add_argument("--no-validate", action="store_true", help="skip per-frame schema validation")
    p.add_argument("--ignore-region", action="append", default=[], metavar="X0,Y0,X1,Y1",
                   help="screen area to ignore, as fractions of the frame (repeatable), "
                        "e.g. 0.86,0,1,0.11 for a top-right logo")
    p.add_argument("--show", action="store_true", help="live window with the annotated frames")
    p.add_argument("--show-width", type=int, default=960, help="width of the live window in px")
    a = p.parse_args(argv)
    regions = tuple(tuple(float(x) for x in r.split(",")) for r in a.ignore_region)
    if any(len(r) != 4 for r in regions):
        p.error("--ignore-region needs four comma-separated numbers")
    return run(a.video, a.out, a.config, a.device, not a.no_validate, regions, a.show, a.show_width)


if __name__ == "__main__":
    raise SystemExit(main())
