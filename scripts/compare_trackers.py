"""Compare the old tracker (box frozen, short coast) with the Kalman tracker on real clips.

    uv run python scripts/compare_trackers.py clips/*.mp4 [--device GPU] [--video]

The detector runs once per frame; both trackers (and their own flash state) get the same
detections. Per clip and tracker:
  alert frames   frames with emergency_active (more = alert survives occlusions)
  first alert    first frame with an alert (should not get later with Kalman)
  alert gaps     times the alert dropped and came back (fewer = steadier)
  track IDs      distinct IDs (fewer for the same scene = fewer ID switches)
  short tracks   tracks reported < 10 frames (fragments / ghost boxes)
  pred boxes/fr  boxes shown from prediction while the detector missed the vehicle
Results are printed and written to out/compare_trackers.md. With --video, annotated videos go
to out/trackers/<clip>_<tracker>.mp4: green = detected box, orange = predicted box (+ track ID).
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass, field, replace
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import Config, TrackerConfig, load_config  # noqa: E402
from src.detect.yolo import YoloDetector  # noqa: E402
from src.flash import FlashState, analyze_frame, prune  # noqa: E402
from src.tracking import IouTracker  # noqa: E402

GREEN, ORANGE, RED, WHITE = (0, 200, 0), (0, 165, 255), (0, 0, 255), (255, 255, 255)


def old_tracker(cfg: TrackerConfig) -> TrackerConfig:
    return replace(cfg, kalman=False, reassoc_dist=0.0, coast_frames=6, short_coast_frames=6,
                   max_missed_frames=15)


@dataclass
class Run:
    name: str
    cfg: Config
    tracker: IouTracker
    state: FlashState = field(default_factory=FlashState)
    alerts: list[bool] = field(default_factory=list)
    lifetimes: dict[int, int] = field(default_factory=dict)
    boxes: int = 0
    predicted: int = 0
    writer: cv2.VideoWriter | None = None


def gaps(alerts: list[bool]) -> int:
    """Times the alert went off and later came back on."""
    on = [i for i, a in enumerate(alerts) if a]
    if not on:
        return 0
    seg = alerts[on[0] : on[-1] + 1]
    return sum(1 for i in range(1, len(seg)) if seg[i] and not seg[i - 1])


def run_clip(video: Path, args: argparse.Namespace) -> list[dict]:
    base = load_config(args.config)
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    det = YoloDetector(replace(base.detector, device=args.device))
    runs = []
    for name, tcfg in (("old", old_tracker(base.tracker)), ("kalman", base.tracker)):
        cfg = replace(base, tracker=tcfg)
        r = Run(name, cfg, IouTracker(tcfg, frame_size=(w, h)))
        if args.video:
            out = Path("out/trackers")
            out.mkdir(parents=True, exist_ok=True)
            r.writer = cv2.VideoWriter(str(out / f"{video.stem}_{name}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"),
                                       fps, (w, h))
        runs.append(r)

    n = 0
    while n < args.frames:
        ok, frame = cap.read()
        if not ok:
            break
        if n % base.detector.inference_interval == 0:
            dets = [d.box for d in det(frame)]
            tracked = [r.tracker.update(dets) for r in runs]
        else:
            tracked = [r.tracker.predict() for r in runs]
        for r, (boxes, ids) in zip(runs, tracked):
            res = analyze_frame(frame, boxes, ids, r.state, fps, r.cfg.flash)
            prune(r.state, r.cfg.tracker.max_missed_frames)
            r.alerts.append(res.emergency_active)
            r.boxes += len(boxes)
            for tid in ids:
                r.lifetimes[tid] = r.lifetimes.get(tid, 0) + 1
                r.predicted += r.tracker._tracks[tid].missed > 0
            if r.writer is not None:
                vis = frame.copy()
                for b, tid in zip(boxes, ids):
                    coasting = r.tracker._tracks[tid].missed > 0
                    color = ORANGE if coasting else GREEN
                    cv2.rectangle(vis, b[:2], b[2:], color, 2)
                    cv2.putText(vis, f"{tid}{' pred' if coasting else ''}", (b[0], max(15, b[1] - 6)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
                banner = f"{r.name}: " + ("EMERGENCY ACTIVE" if res.emergency_active else "clear")
                cv2.putText(vis, banner, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                            RED if res.emergency_active else WHITE, 2)
                r.writer.write(vis)
        n += 1
    cap.release()

    rows = []
    for r in runs:
        if r.writer is not None:
            r.writer.release()
        first = next((i for i, a in enumerate(r.alerts) if a), None)
        rows.append({
            "clip": video.name, "tracker": r.name, "alert_frames": sum(r.alerts), "frames": n,
            "first": first, "gaps": gaps(r.alerts), "ids": len(r.lifetimes),
            "short": sum(1 for v in r.lifetimes.values() if v < 10),
            "boxes_fr": r.boxes / max(1, n), "pred_fr": r.predicted / max(1, n),
        })
    return rows


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("videos", type=Path, nargs="+")
    p.add_argument("--device", default="CPU")
    p.add_argument("--frames", type=int, default=100000, help="max frames per clip")
    p.add_argument("--video", action="store_true", help="write annotated videos to out/trackers/")
    p.add_argument("--config", type=Path, default=Path("config.yaml"))
    a = p.parse_args()

    rows = []
    for v in a.videos:
        print(f"== {v}", file=sys.stderr)
        rows += run_clip(v, a)

    lines = [
        f"device={a.device}",
        "",
        "| clip | tracker | alert frames | first alert | alert gaps | track IDs | short tracks | boxes/frame "
        "| pred boxes/frame |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        first = "-" if r["first"] is None else r["first"]
        lines.append(f"| {r['clip']} | {r['tracker']} | {r['alert_frames']}/{r['frames']} | {first} | {r['gaps']} "
                     f"| {r['ids']} | {r['short']} | {r['boxes_fr']:.1f} | {r['pred_fr']:.2f} |")
    text = "\n".join(lines)
    print(text)
    out = Path("out")
    out.mkdir(exist_ok=True)
    (out / "compare_trackers.md").write_text(text + "\n", encoding="utf-8")
    print(f"\nSaved {out / 'compare_trackers.md'}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
