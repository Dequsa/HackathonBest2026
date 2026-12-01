"""Golden-output gate: speed-ups must not change a single output value.

    uv run python scripts/golden.py --save out/golden/base           # record outputs of the current code
    uv run python scripts/golden.py --compare out/golden/base        # after a change: identical? how fast?
    uv run python scripts/golden.py --compare out/golden/base --clips "clips/pos_uk*.mp4" --jobs 4

Runs the decision pipeline (tracker + flash logic + CLIP on CPU) on every clip with the YOLO
boxes cached in out/cache/ (computed once if missing), so only our own Python code is timed and
compared. Per clip it writes the required JSONL plus a debug file with every track's flash state
and p_emergency, and reports ms/frame spent in EmergencyDecider.step(). --compare fails (exit 1)
on the first differing line of any clip.
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def cached_boxes(clip: Path, cfg) -> list[list[tuple[int, int, int, int]]]:
    """YOLO boxes per frame, cached in out/cache/ (same key as scripts/eval_clips.py on main)."""
    import cv2

    d = cfg.detector
    key = hashlib.md5(json.dumps([d.model_xml, d.input_size, d.conf_threshold, d.nms_iou,
                                  list(d.class_ids)]).encode()).hexdigest()[:8]
    path = ROOT / "out" / "cache" / f"{clip.stem}.{key}.json"
    if path.exists():
        return [[tuple(b) for b in f] for f in json.loads(path.read_text(encoding="utf-8"))]
    from src.detect.yolo import YoloDetector

    det, cap, out = YoloDetector(d), cv2.VideoCapture(str(clip)), []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        out.append([tuple(int(c) for c in x.box) for x in det(frame)])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out), encoding="utf-8")
    return out


def run_clip(clip_path: str, config: str, frames: int) -> tuple[str, list[str], list[str], float, int]:
    import cv2

    from src.classify.decision import EmergencyDecider
    from src.config import load_config
    from src.output import build_record
    from src.tracking import IouTracker

    clip = Path(clip_path)
    cfg = load_config(ROOT / config)
    boxes_pf = cached_boxes(clip, cfg)
    cap = cv2.VideoCapture(str(clip))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    tracker = IouTracker(cfg.tracker, frame_size=(int(cap.get(3)), int(cap.get(4))))
    decider = EmergencyDecider(cfg, fps)
    out, dbg, spent, n = [], [], 0.0, 0
    for i, dets in enumerate(boxes_pf):
        if frames and i >= frames:
            break
        ok, frame = cap.read()
        if not ok:
            break
        boxes, ids = tracker.update(dets)
        t = time.perf_counter()
        r = decider.step(frame, boxes, ids)
        spent += time.perf_counter() - t
        n += 1
        out.append(json.dumps(build_record(r), separators=(",", ":")))
        dbg.append(json.dumps([[v.track_id, list(v.box), v.active, round(v.confidence, 6), v.source,
                                round(v.verdict.swing, 6), v.verdict.cycles,
                                None if decider.p_emergency(v.track_id) is None
                                else round(decider.p_emergency(v.track_id), 6)]
                               for v in r.all_tracks], separators=(",", ":")))
    return clip.stem, out, dbg, spent, n


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--save", type=Path, help="write golden outputs here")
    g.add_argument("--compare", type=Path, help="compare against golden outputs saved here")
    p.add_argument("--clips", default=str(ROOT / "clips" / "*.mp4"))
    p.add_argument("--config", default="config.yaml")
    p.add_argument("--jobs", type=int, default=6, help="clips in parallel (separate processes)")
    p.add_argument("--frames", type=int, default=0, help="only the first N frames of each clip (0 = all)")
    p.add_argument("--exclude", default="", help="skip clips whose name contains this (e.g. Alarmowo)")
    a = p.parse_args()

    clips = sorted(c for c in glob.glob(a.clips) if not (a.exclude and a.exclude in Path(c).name))
    if not clips:
        print(f"no clips match {a.clips}")
        return 1
    total_s, total_n, bad = 0.0, 0, 0
    with ProcessPoolExecutor(max_workers=a.jobs) as ex:
        futs = [ex.submit(run_clip, c, a.config, a.frames) for c in clips]
        for f in as_completed(futs):  # each clip is written as soon as it is done
            stem, out, dbg, spent, n = f.result()
            total_s, total_n = total_s + spent, total_n + n
            ms = 1000 * spent / max(1, n)
            if a.save:
                a.save.mkdir(parents=True, exist_ok=True)
                (a.save / f"{stem}.jsonl").write_text("\n".join(out) + "\n", encoding="utf-8")
                (a.save / f"{stem}.debug.jsonl").write_text("\n".join(dbg) + "\n", encoding="utf-8")
                (a.save / f"{stem}.ms").write_text(f"{ms:.3f}\n", encoding="utf-8")
                print(f"saved   {stem[:50]:50} {n:5} frames  {ms:6.1f} ms/frame")
                continue
            status = "SAME"
            for kind, got in (("jsonl", out), ("debug.jsonl", dbg)):
                ref_path = a.compare / f"{stem}.{kind}"
                if not ref_path.exists():
                    status = f"no golden {kind}"
                    break
                ref = ref_path.read_text(encoding="utf-8").splitlines()
                if a.frames:  # golden saved on whole clips: compare the first N frames
                    ref = ref[:len(got)]
                if ref != got:
                    k = next((i for i, (x, y) in enumerate(zip(ref, got)) if x != y), min(len(ref), len(got)))
                    status = f"DIFF {kind} frame {k}"
                    break
            base_ms_p = a.compare / f"{stem}.ms"
            base_ms = float(base_ms_p.read_text()) if base_ms_p.exists() else float("nan")
            bad += status != "SAME"
            print(f"{status:22} {stem[:46]:46} {base_ms:6.1f} -> {ms:6.1f} ms/frame")
    print(f"\n{len(clips)} clips, {total_n} frames, {1000 * total_s / max(1, total_n):.2f} ms/frame in step()"
          + ("" if a.save else f", {bad} clip(s) differ"))
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
