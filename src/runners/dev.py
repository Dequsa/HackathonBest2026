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
from src.detect.lightbar import LightbarStage
from src.detect.yolo import YoloDetector
from src.flash import FlashState, analyze_frame, prune
from src.fps import FpsMeter
from src.output import JsonlWriter, annotate, build_record, validate_record
from src.tracking import IouTracker


def run(
    video: Path,
    out_dir: Path,
    config_path: Path,
    device: str | None,
    validate: bool,
    lightbar_device: str | None = None,
) -> int:
    cfg = load_config(config_path)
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
    lb_cfg = cfg.lightbar if lightbar_device is None else replace(cfg.lightbar, enabled=True, device=lightbar_device)
    lightbar = None
    if lb_cfg.enabled:
        if Path(lb_cfg.model_xml).exists():
            lightbar = LightbarStage(lb_cfg)
            print(f"lightbar model on {lb_cfg.device}: {lb_cfg.model_xml}")
        else:
            print(f"lightbar model not found ({lb_cfg.model_xml}), running without it", file=sys.stderr)
    tracker = IouTracker(cfg.tracker)
    state = FlashState()
    meter = FpsMeter()
    fps: float | None = None
    first_alert: int | None = None
    alerts = 0

    with JsonlWriter(out_json) as jw:
        idx = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if idx % det_cfg.inference_interval == 0:
                boxes, ids = tracker.update([d.box for d in detector(frame)])
            else:
                boxes, ids = tracker.predict()

            hints = lightbar.hints() if lightbar else None
            result = analyze_frame(frame, boxes, ids, state, src_fps, cfg.flash, hints, lb_cfg)
            prune(state, cfg.tracker.max_missed_frames)
            if lightbar:
                lightbar.submit(frame, result.all_tracks, idx)  # async: NPU works while we encode
                lightbar.prune(state.tracks)

            record = build_record(result)
            if validate:
                validate_record(record, w, h)
            jw.write(record)
            if result.emergency_active:
                alerts += 1
                first_alert = idx if first_alert is None else first_alert

            annotate(frame, result, fps if cfg.output.fps_overlay else None, cfg.output.draw_all_tracks)
            writer.write(frame)
            fps = meter.tick()  # measured after encode -> whole pipeline
            idx += 1

    cap.release()
    writer.release()
    if lightbar:
        lightbar.close()
        print(f"lightbar: crops_sent={lightbar.submitted} skipped_busy={lightbar.skipped_busy}")
    print(f"frames={idx} alert_frames={alerts} first_alert_frame={first_alert} last_fps={fps or 0:.1f}")
    print(f"video: {out_video}\njsonl: {out_json}")
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Emergency vehicle detection (dev runner)")
    p.add_argument("video", type=Path, help="input MP4")
    p.add_argument("--out", type=Path, default=Path("out"))
    p.add_argument("--config", type=Path, default=Path("config.yaml"))
    p.add_argument("--device", default=None, help="override detector.device (CPU/GPU/NPU/AUTO)")
    p.add_argument("--no-validate", action="store_true", help="skip per-frame schema validation")
    p.add_argument("--lightbar-device", default=None,
                   help="enable the lightbar model on this device (NPU/GPU/CPU), overriding config")
    a = p.parse_args(argv)
    return run(a.video, a.out, a.config, a.device, not a.no_validate, a.lightbar_device)


if __name__ == "__main__":
    raise SystemExit(main())
