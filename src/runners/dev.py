"""Dev runner: OpenCV decode/encode + OpenVINO on CPU. Works on macOS.

    python -m src.runners.dev clips/input.mp4 --out out/
    python -m src.runners.dev clips/input.mp4 --realtime --live 127.0.0.1:9000   # for src/ui/server.py
"""

from __future__ import annotations

import argparse
import signal
import sys
import threading
from dataclasses import replace
from pathlib import Path

import cv2

from src.audio.listener import open_siren_listener, show_siren, siren_for_decision
from src.config import load_config
from src.detect.lightbar import open_lightbar_stage
from src.detect.yolo import YoloDetector
from src.flash import FlashState, analyze_frame, prune
from src.fps import FpsMeter, Pacer
from src.output import JsonlWriter, build_record, make_hud, validate_record
from src.tracking import IouTracker


WINDOW = "emergency detection (q: quit, space: pause)"


def run(video: Path, out_dir: Path, config_path: Path, device: str | None, validate: bool,
        ignore_regions: tuple[tuple[float, float, float, float], ...] = (), show: bool = False,
        show_width: int = 960, realtime: bool = False, live: str = "") -> int:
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

    listener, siren_status = open_siren_listener(video, cfg)
    print(siren_status)
    siren_frames = 0

    lightbar, lb_status = open_lightbar_stage(cfg.lightbar)  # assist model on vehicle crops (NPU)
    print(lb_status)

    tracker = IouTracker(cfg.tracker, frame_size=(w, h))  # keeps predicted boxes inside the frame
    state = FlashState()
    decider = None
    if cfg.classifier.enabled:  # flash x CLIP "is it an emergency vehicle?" (src/classify/decision.py)
        from src.classify.decision import EmergencyDecider

        decider = EmergencyDecider(cfg, src_fps)
    hud = make_hud(cfg, src_fps, decider, lightbar, siren=listener is not None, detector_device=det_cfg.device)
    feed = None
    if live:  # web UI (src/ui/server.py): annotated frames + info, sent from a background thread
        from src.ui.explain import explain
        from src.ui.feed import LiveFeed, frame_info

        feed = LiveFeed(live)
    meter = FpsMeter()
    fps: float | None = None
    pacer = Pacer(src_fps) if realtime else None
    first_alert: int | None = None
    alerts = 0

    stop = threading.Event()  # Ctrl+C / UI stop: finish the current frame, then close the MP4 + JSONL
    old_sigint = signal.signal(signal.SIGINT, lambda *_: stop.set())
    with JsonlWriter(out_json) as jw:
        idx = 0
        while not stop.is_set():
            if pacer:  # live-camera pacing: frame idx is not available before idx / fps
                pacer.wait(idx)
            ok, frame = cap.read()
            if not ok:
                break
            if idx % det_cfg.inference_interval == 0:
                boxes, ids = tracker.update([d.box for d in detector(frame)])
            else:
                boxes, ids = tracker.predict()

            # Audio up to the end of this frame -> is a siren heard? (False if no audio)
            heard = listener.heard_at((idx + 1) / src_fps) if listener else False
            siren_frames += heard
            siren = siren_for_decision(heard, cfg)  # False unless siren.affects_decision

            # Exactly one analysis per frame: the classifier path runs its own (blue and red).
            hints = lightbar.hints() if lightbar else None  # answers that came back so far (non-blocking)
            if decider is not None:
                result = decider.step(frame, boxes, ids, siren=siren, hints=hints, siren_heard=heard)
            else:
                result = analyze_frame(frame, boxes, ids, state, src_fps, cfg.flash, siren=siren,
                                       hints=hints, lb_cfg=cfg.lightbar if lightbar else None)
                prune(state, cfg.tracker.max_missed_frames)
            result = show_siren(result, heard, cfg)  # "SIREN HEARD" on the video (+ small confidence bonus)
            if lightbar:  # async: the NPU works on these crops while we draw and encode
                lightbar.submit(frame, result.all_tracks, idx)
                lightbar.prune(decider.blue_state.tracks if decider is not None else state.tracks)

            record = build_record(result)
            if validate:
                validate_record(record, w, h)
            jw.write(record)
            if result.emergency_active:
                alerts += 1
                first_alert = idx if first_alert is None else first_alert

            hud.draw(frame, result, record, fps if cfg.output.fps_overlay else None, cfg.output.draw_all_tracks)
            writer.write(frame)
            if feed is not None:
                details = explain(result, cfg, frame.shape, idx, decider, state, hints)
                feed.publish(frame, frame_info(idx, src_fps, fps, result, record, hud, details))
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

    signal.signal(signal.SIGINT, old_sigint)
    if feed is not None:
        feed.close({"frames": idx, "first_alert": first_alert})
    if show:
        cv2.destroyAllWindows()
    cap.release()
    writer.release()
    if listener:
        listener.close()
    if lightbar:
        lightbar.close()
        print(f"lightbar: crops_sent={lightbar.submitted} skipped_busy={lightbar.skipped_busy}")
    print(f"frames={idx} alert_frames={alerts} first_alert_frame={first_alert} "
          f"siren_frames={siren_frames} last_fps={fps or 0:.1f}")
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
    p.add_argument("--realtime", action="store_true",
                   help="process at the clip's own frame rate (like a live camera) instead of as fast as possible")
    p.add_argument("--live", default="", metavar="HOST:PORT",
                   help="stream annotated frames + info to the web UI (python -m src.ui.server)")
    a = p.parse_args(argv)
    regions = tuple(tuple(float(x) for x in r.split(",")) for r in a.ignore_region)
    if any(len(r) != 4 for r in regions):
        p.error("--ignore-region needs four comma-separated numbers")
    return run(a.video, a.out, a.config, a.device, not a.no_validate, regions, a.show, a.show_width,
               a.realtime, a.live)


if __name__ == "__main__":
    raise SystemExit(main())
