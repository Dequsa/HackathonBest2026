"""Score the full pipeline on the labelled clips (pos_* should alert, neg_* should not).

YOLO boxes are cached per clip (out/cache/), so trying a config change takes minutes:

    uv run python scripts/eval_clips.py --tag base
    uv run python scripts/eval_clips.py --tag hz12 --set flash.max_hz=12 --compare base

Per clip: first alert time, alert coverage, false-alarm seconds (neg_*), and on pos_* clips
*why* a flagged vehicle dropped out (which check failed at that moment). Results go to
out/evals/<tag>.json. Same decision path as the dev runner (CLIP classifier if enabled);
no audio. Clips whose names don't start with pos_ / neg_ are skipped.
"""

from __future__ import annotations

import argparse
import collections
import glob
import hashlib
import json
import sys
from dataclasses import fields, replace
from pathlib import Path

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import Config, load_config  # noqa: E402
from src.flash import analyze_frame, prune, FlashState  # noqa: E402
from src.tracking import IouTracker  # noqa: E402


def apply_overrides(cfg: Config, sets: list[str]) -> Config:
    """--set section.key=value (value parsed as YAML: numbers, true/false, [lists])."""
    for s in sets:
        key, value = s.split("=", 1)
        section, name = key.split(".", 1)
        sub = getattr(cfg, section)
        if name not in {f.name for f in fields(sub)}:
            raise SystemExit(f"unknown setting {key}")
        v = yaml.safe_load(value)
        v = tuple(v) if isinstance(v, list) else v
        cfg = replace(cfg, **{section: replace(sub, **{name: v})})
    return cfg


def cached_dets(clip: Path, cfg: Config) -> list[list[tuple[tuple[int, int, int, int], int, float]]]:
    """Per frame: (box, class_id, score) of every detection, cached per detector setting."""
    d = cfg.detector
    key = hashlib.md5(json.dumps([d.model_xml, d.input_size, d.conf_threshold, d.nms_iou,
                                  list(d.class_ids)]).encode()).hexdigest()[:8]
    path = ROOT / "out" / "cache" / f"{clip.stem}.{key}.dets.json"
    if path.exists():
        return [[(tuple(x[:4]), int(x[4]), float(x[5])) for x in f] for f in json.loads(path.read_text())]
    old = path.with_name(f"{clip.stem}.{key}.json")  # boxes-only cache from before: COCO vehicles
    if old.exists():
        return [[(tuple(b), -1, 1.0) for b in f] for f in json.loads(old.read_text())]
    from src.detect.yolo import YoloDetector
    det, cap, out = YoloDetector(d), cv2.VideoCapture(str(clip)), []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        out.append([[*(int(c) for c in x.box), int(x.class_id), round(float(x.score), 4)] for x in det(frame)])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out))
    return [[(tuple(x[:4]), x[4], x[5]) for x in f] for f in out]


def cached_boxes(clip: Path, cfg: Config) -> list[list[tuple[int, int, int, int]]]:
    return [[b for b, _, _ in f] for f in cached_dets(clip, cfg)]


def drop_reason(v, cfg: Config) -> str:
    """Why a vehicle that was flagged is no longer reported."""
    if v is None:
        return "vehicle lost (detector/tracker)"
    if v.active:
        return "classifier (CLIP tier)"
    f, vd = cfg.flash, v.verdict
    if vd.swing == 0 and vd.cycles == 0 and vd.hz == 0:
        return "too few samples"
    if vd.swing < f.min_swing:
        return "swing too small"
    if vd.cycles < f.min_cycles:
        return "too few cycles"
    if vd.hz > f.max_hz:
        return "rate above max_hz"
    if vd.hz < f.min_hz:
        return "rate below min_hz"
    return "confidence too low"


def run_clip(clip: Path, cfg: Config) -> dict:
    dets_per_frame = cached_dets(clip, cfg)
    cap = cv2.VideoCapture(str(clip))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    w, h = int(cap.get(3)), int(cap.get(4))
    tracker = IouTracker(cfg.tracker, frame_size=(w, h))
    decider = state = None
    if cfg.classifier.enabled:
        from src.classify.decision import EmergencyDecider
        decider = EmergencyDecider(cfg, fps)
    else:
        state = FlashState()
    active, reasons, last_reported = [], collections.Counter(), {}
    for i, fd in enumerate(dets_per_frame):
        ok, frame = cap.read()
        if not ok:
            break
        boxes, ids = tracker.update([b for b, _, _ in fd])
        if decider is not None:
            det_scores = None
            if cfg.classifier.source in ("detector", "both"):
                from src.classify.decision import emergency_scores
                det_scores = emergency_scores(boxes, ids, [b for b, _, _ in fd], [c for _, c, _ in fd],
                                              [s for _, _, s in fd], cfg.detector.emergency_class, cfg.detector.vehicle_is_zero, cfg.detector.emergency_min_score)
            r = decider.step(frame, boxes, ids, det_scores=det_scores)
        else:
            r = analyze_frame(frame, boxes, ids, state, fps, cfg.flash)
            prune(state, cfg.tracker.max_missed_frames)
        active.append(r.emergency_active)
        reported = {v.track_id for v in r.vehicles}
        by_id = {v.track_id: v for v in r.all_tracks}
        for tid in [t for t, last in last_reported.items() if last == i - 1 and t not in reported]:
            reasons[drop_reason(by_id.get(tid), cfg)] += 1
        for tid in reported:
            last_reported[tid] = i
    a = np.array(active, dtype=bool)
    runs, s = [], None
    for i, x in enumerate(a):
        if x and s is None:
            s = i
        if not x and s is not None:
            runs.append((s, i))
            s = None
    if s is not None:
        runs.append((s, len(a)))
    return dict(clip=clip.stem, pos=clip.name.startswith("pos_"), seconds=len(a) / fps,
                first=(runs[0][0] / fps if runs else None), coverage=float(a.mean()) if len(a) else 0.0,
                alert_s=float(a.sum() / fps), stretches=len(runs), drops=dict(reasons))


def summary(rows: list[dict]) -> dict:
    pos = [r for r in rows if r["pos"]]
    neg = [r for r in rows if not r["pos"]]
    hit = [r for r in pos if r["first"] is not None]
    drops = collections.Counter()
    for r in pos:
        drops.update(r["drops"])
    return dict(pos_alerted=f"{len(hit)}/{len(pos)}",
                median_first_s=round(float(np.median([r["first"] for r in hit])), 2) if hit else None,
                median_coverage=round(float(np.median([r["coverage"] for r in pos])), 3) if pos else None,
                neg_with_alarm=f"{sum(r['first'] is not None for r in neg)}/{len(neg)}",
                false_alarm_s=round(sum(r["alert_s"] for r in neg), 1),
                neg_seconds=round(sum(r["seconds"] for r in neg), 1),
                pos_dropouts=dict(drops.most_common()))


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tag", default="run")
    p.add_argument("--set", action="append", default=[], metavar="SECTION.KEY=VALUE")
    p.add_argument("--clips", default=str(ROOT / "clips" / "*.mp4"))
    p.add_argument("--config", type=Path, default=ROOT / "config.yaml")
    p.add_argument("--compare", help="tag of an earlier run to compare against")
    a = p.parse_args()
    cfg = apply_overrides(load_config(a.config), a.set)
    clips = sorted(Path(c) for c in glob.glob(a.clips) if Path(c).name.startswith(("pos_", "neg_")))
    rows = []
    for c in clips:
        rows.append(run_clip(c, cfg))
        r = rows[-1]
        first = f"{r['first']:.1f}s" if r["first"] is not None else "-"
        print(f"{'POS' if r['pos'] else 'NEG'} {r['clip'][:55]:55} first {first:>6}  cover {100*r['coverage']:3.0f}%"
              f"  alert {r['alert_s']:5.1f}s", flush=True)
    s = summary(rows)
    out = ROOT / "out" / "evals" / f"{a.tag}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(dict(tag=a.tag, sets=a.set, summary=s, clips=rows), indent=1))
    print(f"\n[{a.tag}] " + json.dumps(s))
    if a.compare:
        base = json.loads((out.parent / f"{a.compare}.json").read_text())
        old = {r["clip"]: r for r in base["clips"]}
        print(f"\nchanges vs {a.compare}:  " + json.dumps(base["summary"]))
        for r in rows:
            o = old.get(r["clip"])
            if o and (o["first"] != r["first"] or abs(o["coverage"] - r["coverage"]) > 0.02):
                f0 = f"{o['first']:.1f}" if o["first"] is not None else "-"
                f1 = f"{r['first']:.1f}" if r["first"] is not None else "-"
                print(f"  {r['clip'][:50]:50} first {f0:>5} -> {f1:>5}   cover {100*o['coverage']:3.0f}% -> {100*r['coverage']:3.0f}%")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
