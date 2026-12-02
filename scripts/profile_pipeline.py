"""Per-stage timing of the dev pipeline: decode -> preprocess -> inference -> postprocess
-> track -> decide (flash x CLIP, lightbar hints) -> output (JSONL + HUD) -> encode.
Same steps as src/runners/dev.py. Run on each machine before optimising anything.

    uv run python scripts/profile_pipeline.py clips/input.mp4 --device CPU --interval 1
"""

from __future__ import annotations

import argparse
import sys
import tempfile
import time
from collections import defaultdict
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import openvino as ov

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import load_config  # noqa: E402
from src.detect.yolo import decode, letterbox  # noqa: E402
from src.flash import FlashState, analyze_frame, prune  # noqa: E402
from src.detect.lightbar import open_lightbar_stage  # noqa: E402
from src.output import JsonlWriter, build_record, make_hud  # noqa: E402
from src.tracking import IouTracker  # noqa: E402

# decide = flash analysis x CLIP (EmergencyDecider) + lightbar hints; output = JSONL + video overlay
STAGES = ["decode", "preprocess", "inference", "postprocess", "track", "decide", "output", "encode"]


def profile(video: Path, model_xml: str, device: str, interval: int, max_frames: int, cfg_path: Path) -> dict:
    cfg = load_config(cfg_path)
    det_cfg = replace(cfg.detector, model_xml=model_xml, device=device, inference_interval=interval)
    model = ov.Core().compile_model(det_cfg.model_xml, det_cfg.device)

    cap = cv2.VideoCapture(str(video))
    fps_src = cap.get(cv2.CAP_PROP_FPS) or 30.0
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    tmp = Path(tempfile.mkdtemp())
    writer = cv2.VideoWriter(str(tmp / "out.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps_src, (w, h))
    tracker, state = IouTracker(cfg.tracker, frame_size=(w, h)), FlashState()
    decider = None
    if cfg.classifier.enabled:
        from src.classify.decision import EmergencyDecider

        decider = EmergencyDecider(cfg, fps_src)
    lightbar, lb_status = open_lightbar_stage(cfg.lightbar)
    print(lb_status)
    hud = make_hud(cfg, fps_src, decider, lightbar, detector_device=device)
    t: dict[str, float] = defaultdict(float)
    n_dets = 0
    n = 0
    start = time.perf_counter()
    with JsonlWriter(tmp / "out.jsonl") as jw:
        while n < max_frames:
            a = time.perf_counter()
            ok, frame = cap.read()
            if not ok:
                break
            b = time.perf_counter(); t["decode"] += b - a
            if n % interval == 0:
                img, scale, pad = letterbox(frame, det_cfg.input_size)
                blob = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).transpose(2, 0, 1)[None].astype(np.float32) / 255.0
                c = time.perf_counter(); t["preprocess"] += c - b
                out = model(blob)[0]
                d = time.perf_counter(); t["inference"] += d - c
                dets = decode(out, scale, pad, frame.shape, det_cfg)
                n_dets += len(dets)
                e = time.perf_counter(); t["postprocess"] += e - d
                boxes, ids = tracker.update([x.box for x in dets])
            else:
                e = time.perf_counter()
                boxes, ids = tracker.predict()
            f = time.perf_counter(); t["track"] += f - e
            hints = lightbar.hints() if lightbar else None
            if decider is not None:  # same path as the runners: flash x CLIP + filters
                result = decider.step(frame, boxes, ids, hints=hints)
            else:
                result = analyze_frame(frame, boxes, ids, state, fps_src, cfg.flash, hints=hints,
                                       lb_cfg=cfg.lightbar if lightbar else None)
                prune(state, cfg.tracker.max_missed_frames)
            if lightbar:
                lightbar.submit(frame, result.all_tracks, n)
                lightbar.prune(decider.blue_state.tracks if decider is not None else state.tracks)
            g = time.perf_counter(); t["decide"] += g - f
            record = build_record(result)
            jw.write(record)
            hud.draw(frame, result, record, 0.0, cfg.output.draw_all_tracks)
            i = time.perf_counter(); t["output"] += i - g
            writer.write(frame)
            t["encode"] += time.perf_counter() - i
            n += 1
    total = time.perf_counter() - start
    if lightbar:
        lightbar.close()
    cap.release()
    writer.release()
    return {"frames": n, "total": total, "stages": dict(t), "dets_per_inference": n_dets / max(1, -(-n // interval)),
            "resolution": f"{w}x{h}"}


def report(name: str, r: dict) -> None:
    n = r["frames"]
    print(f"\n== {name}  ({r['resolution']}, {n} frames, {r['dets_per_inference']:.1f} vehicles/inference)")
    print(f"   end-to-end: {n / r['total']:.1f} FPS  ({r['total'] / n * 1000:.2f} ms/frame)")
    for s in STAGES:
        ms = r["stages"].get(s, 0.0) / n * 1000
        print(f"   {s:<12} {ms:7.2f} ms/frame  {100 * r['stages'].get(s, 0.0) / r['total']:5.1f}%")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("video", type=Path)
    p.add_argument("--model", default=None, help="model .xml (default: detector.model_xml from config)")
    p.add_argument("--device", default="CPU")
    p.add_argument("--interval", type=int, default=1)
    p.add_argument("--frames", type=int, default=300)
    p.add_argument("--config", type=Path, default=Path("config.yaml"))
    a = p.parse_args()
    model = a.model or load_config(a.config).detector.model_xml
    print("OpenVINO devices:", ov.Core().available_devices)
    r = profile(a.video, model, a.device, a.interval, a.frames, a.config)
    report(f"{Path(model).parent.name} on {a.device}, inference every {a.interval} frame(s)", r)


if __name__ == "__main__":
    main()
