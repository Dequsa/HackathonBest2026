"""Compare vehicle-detector variants on real clips: how early (how small) is a vehicle first boxed?

    uv run python scripts/compare_detectors.py clips/*.mp4 [--device GPU] [--frames 600]

Variants: YOLO11n at 640 / 960 input, INT8 / FP16, confidence threshold 0.35 / 0.20.
Missing 960 models are skipped; export them with
    uv run --extra export python scripts/export_model.py --weights yolo11n.pt --imgsz 960
    uv run --extra export python scripts/export_model.py --weights yolo11n.pt --imgsz 960 --fp

No ground truth needed. Per variant, over tracks that live >= --min-track frames:
  first_h    median box height (px) when a track is first boxed: smaller = found earlier
  lead       median frames from first box to the frame the vehicle is >= --big px tall
             (tracks that get that big): larger = found earlier
  tracks     number of such tracks (many more than other variants = likely false boxes)
  boxes/fr   mean live boxes per frame
  det_ms     detector time per frame (preprocess + inference + decode)
Results are printed and written to out/compare_detectors.md.
"""

from __future__ import annotations

import argparse
import statistics
import sys
import time
from dataclasses import dataclass, field, replace
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import load_config  # noqa: E402
from src.detect.yolo import YoloDetector  # noqa: E402
from src.tracking import IouTracker  # noqa: E402

MODELS = [  # (name, model_xml, input_size)
    ("640-int8", "models/yolo11n_int8_openvino_model/yolo11n.xml", 640),
    ("640-fp16", "models/yolo11n_openvino_model/yolo11n.xml", 640),
    ("960-int8", "models/yolo11n_960_int8_openvino_model/yolo11n.xml", 960),
    ("960-fp16", "models/yolo11n_960_openvino_model/yolo11n.xml", 960),
]
THRESHOLDS = (0.35, 0.20)


@dataclass
class TrackLog:
    first_frame: int
    first_h: int
    frames: int = 0
    big_frame: int | None = None


@dataclass
class VariantStats:
    tracks: dict[int, TrackLog] = field(default_factory=dict)
    boxes: int = 0


def run_clip(video: Path, args: argparse.Namespace) -> list[dict]:
    cfg = load_config(args.config)
    rows = []
    for name, xml, size in MODELS:
        if not Path(xml).exists():
            print(f"  skip {name}: {xml} missing", file=sys.stderr)
            continue
        det_cfg = replace(cfg.detector, model_xml=xml, input_size=size, device=args.device,
                          conf_threshold=min(THRESHOLDS))
        det = YoloDetector(det_cfg)
        trackers = {t: IouTracker(cfg.tracker) for t in THRESHOLDS}
        stats = {t: VariantStats() for t in THRESHOLDS}
        cap = cv2.VideoCapture(str(video))
        n, det_s = 0, 0.0
        while n < args.frames:
            ok, frame = cap.read()
            if not ok:
                break
            t0 = time.perf_counter()
            dets = det(frame)
            det_s += time.perf_counter() - t0
            for thr in THRESHOLDS:
                boxes, ids = trackers[thr].update([d.box for d in dets if d.score >= thr])
                st = stats[thr]
                st.boxes += len(boxes)
                for b, tid in zip(boxes, ids):
                    h = b[3] - b[1]
                    log = st.tracks.setdefault(tid, TrackLog(n, h))
                    log.frames += 1
                    if log.big_frame is None and h >= args.big:
                        log.big_frame = n
            n += 1
        cap.release()
        for thr in THRESHOLDS:
            logs = [lg for lg in stats[thr].tracks.values() if lg.frames >= args.min_track]
            leads = [lg.big_frame - lg.first_frame for lg in logs if lg.big_frame is not None]
            rows.append({
                "clip": video.name, "variant": f"{name} @{thr:.2f}",
                "first_h": statistics.median(lg.first_h for lg in logs) if logs else None,
                "lead": statistics.median(leads) if leads else None,
                "tracks": len(logs),
                "boxes_fr": stats[thr].boxes / max(1, n),
                "det_ms": det_s / max(1, n) * 1000,
            })
    return rows


def fmt(v: object, spec: str) -> str:
    return "-" if v is None else format(v, spec)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("videos", type=Path, nargs="+")
    p.add_argument("--device", default="CPU")
    p.add_argument("--frames", type=int, default=900, help="max frames per clip")
    p.add_argument("--big", type=int, default=150, help="px height counted as 'clearly visible'")
    p.add_argument("--min-track", type=int, default=5, help="ignore tracks shorter than this")
    p.add_argument("--config", type=Path, default=Path("config.yaml"))
    a = p.parse_args()

    rows = []
    for v in a.videos:
        print(f"== {v}", file=sys.stderr)
        rows += run_clip(v, a)

    lines = [
        f"device={a.device}, frames<={a.frames}, big>={a.big}px, min_track={a.min_track}",
        "",
        "| clip | variant | first_h px (lower=earlier) | lead frames (higher=earlier) | tracks | boxes/frame | det ms |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        lines.append(f"| {r['clip']} | {r['variant']} | {fmt(r['first_h'], '.0f')} | {fmt(r['lead'], '.0f')} | "
                     f"{r['tracks']} | {r['boxes_fr']:.1f} | {r['det_ms']:.1f} |")
    text = "\n".join(lines)
    print(text)
    out = Path("out")
    out.mkdir(exist_ok=True)
    (out / "compare_detectors.md").write_text(text + "\n", encoding="utf-8")
    print(f"\nSaved {out / 'compare_detectors.md'}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
