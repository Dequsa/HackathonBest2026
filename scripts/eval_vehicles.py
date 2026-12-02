"""Score alerts against the vehicle-level answer key: is each alert on the RIGHT vehicle?

    uv run python scripts/eval_vehicles.py --tag base
    uv run python scripts/eval_vehicles.py --tag t1 --set classifier.interval_frames=5 --compare base

Answer key: data/answer_key/crops.csv (every vehicle track sampled every 0.5 s, made with
scripts/probe_extract.py) + labels.csv (crop,file,label = emergency / not / unsure, hand-checked in
review.html from scripts/probe_label.py).
Each reported vehicle in each frame is matched to the labelled crop of the same clip within +-0.5 s
with the highest box overlap (IoU >= 0.5): emergency -> right alert, not -> wrong alert, else unknown.

Per clip:
  ttal_right   first alert on an emergency vehicle minus the first time one is visible (s)
  right_cover  share of the time an emergency vehicle is visible that one is alerted
  wrong_s      seconds with an alert on an ordinary vehicle (any clip)
"""

from __future__ import annotations

import argparse
import collections
import csv
import glob
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from eval_clips import apply_overrides, cached_boxes  # noqa: E402
from src.config import Config, load_config  # noqa: E402
from src.tracking import IouTracker  # noqa: E402

KEY = ROOT / "data" / "answer_key"


def iou(a, b) -> float:
    ix0, iy0, ix1, iy1 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, ix1 - ix0) * max(0, iy1 - iy0)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def load_key() -> dict[str, list[tuple[int, tuple, str]]]:
    """clip -> [(frame, box, label)]"""
    with open(KEY / "crops.csv", newline="", encoding="utf-8") as f:
        crops = list(csv.DictReader(f))
    with open(KEY / "labels.csv", newline="", encoding="utf-8") as f:
        lab = {int(r["crop"]): r["label"] for r in csv.DictReader(f)}
    key: dict[str, list] = collections.defaultdict(list)
    for i, r in enumerate(crops):
        key[r["clip"]].append((int(r["frame"]), (int(r["x0"]), int(r["y0"]), int(r["x1"]), int(r["y1"])),
                               lab.get(i, "unsure")))
    return key


def label_of(entries, frame: int, box, window: int) -> str:
    best, best_iou = "unknown", 0.5
    for f, b, lab in entries:
        if abs(f - frame) <= window:
            o = iou(b, box)
            if o >= best_iou:
                best, best_iou = lab, o
    return best if best in ("emergency", "not") else "unknown"


def run_clip(clip: Path, cfg: Config, entries) -> dict:
    boxes_per_frame = cached_boxes(clip, cfg)
    cap = cv2.VideoCapture(str(clip))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    w, h = int(cap.get(3)), int(cap.get(4))
    window = int(round(0.5 * fps))
    by_frame = collections.defaultdict(list)
    for e in entries:
        for f in range(e[0] - window, e[0] + window + 1):
            by_frame[f].append(e)
    em_visible = {f for f, _, lab in entries if lab == "emergency"}
    visible = set()
    for f in em_visible:  # an emergency vehicle is "visible" +-0.25 s around each labelled sample
        visible.update(range(f - window // 2, f + window // 2 + 1))
    tracker = IouTracker(cfg.tracker, frame_size=(w, h))
    from src.classify.decision import EmergencyDecider
    decider = EmergencyDecider(cfg, fps)
    right = wrong = unknown = 0
    right_frames = set()
    first_right = None
    for i, dets in enumerate(boxes_per_frame):
        ok, frame = cap.read()
        if not ok:
            break
        b, ids = tracker.update(dets)
        r = decider.step(frame, b, ids)
        labs = [label_of(by_frame[i], i, v.box, window) for v in r.vehicles]
        if "emergency" in labs:
            right += 1
            right_frames.add(i)
            first_right = i if first_right is None else first_right
        if "not" in labs:
            wrong += 1
        if "unknown" in labs:
            unknown += 1
    first_vis = min(visible) if visible else None
    vis = [f for f in visible if 0 <= f < len(boxes_per_frame)]
    return dict(clip=clip.stem, pos=clip.name.startswith("pos_"),
                ttal_right=None if first_right is None or first_vis is None else round(max(0, first_right - first_vis) / fps, 2),
                right_cover=round(len(right_frames & set(vis)) / len(vis), 3) if vis else None,
                right_s=round(right / fps, 2), wrong_s=round(wrong / fps, 2), unknown_s=round(unknown / fps, 2),
                has_emergency=bool(vis))


def summary(rows: list[dict]) -> dict:
    em = [r for r in rows if r["has_emergency"]]
    found = [r for r in em if r["ttal_right"] is not None]
    return dict(emergency_found=f"{len(found)}/{len(em)}",
                median_ttal_right_s=round(float(np.median([r["ttal_right"] for r in found])), 2) if found else None,
                median_right_cover=round(float(np.median([r["right_cover"] for r in em])), 3) if em else None,
                wrong_s_total=round(sum(r["wrong_s"] for r in rows), 1),
                wrong_s_neg_clips=round(sum(r["wrong_s"] for r in rows if not r["pos"]), 1),
                right_s_total=round(sum(r["right_s"] for r in rows), 1),
                unknown_s_total=round(sum(r["unknown_s"] for r in rows), 1))


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tag", default="run")
    p.add_argument("--set", action="append", default=[], metavar="SECTION.KEY=VALUE")
    p.add_argument("--config", type=Path, default=ROOT / "config.yaml")
    p.add_argument("--clips", default=str(ROOT / "clips" / "*.mp4"))
    p.add_argument("--compare")
    a = p.parse_args()
    cfg = apply_overrides(load_config(a.config), a.set)
    key = load_key()
    clips = sorted(Path(c) for c in glob.glob(a.clips) if Path(c).stem in key)
    rows = []
    for c in clips:
        r = run_clip(c, cfg, key[c.stem])
        rows.append(r)
        t = "-" if r["ttal_right"] is None else f"{r['ttal_right']:.1f}s"
        cov = "" if r["right_cover"] is None else f"{100 * r['right_cover']:3.0f}%"
        print(f"{'POS' if r['pos'] else 'NEG'} {r['clip'][:48]:48} ttal_right {t:>6} right {cov:>4}  wrong {r['wrong_s']:5.1f}s",
              flush=True)
    s = summary(rows)
    out = ROOT / "out" / "evals" / f"veh_{a.tag}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(dict(tag=a.tag, sets=a.set, summary=s, clips=rows), indent=1))
    print(f"\n[{a.tag}] {' '.join(a.set) or '(config as is)'}\n  " + json.dumps(s))
    if a.compare:
        base = json.loads((out.parent / f"veh_{a.compare}.json").read_text())
        print(f"  vs {a.compare}: " + json.dumps(base["summary"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
