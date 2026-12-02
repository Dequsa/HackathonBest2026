"""Compare two versions of the detector (two checkouts / worktrees) on the same clips.

    uv run python scripts/compare_branches.py --a . --b ../friend-worktree --clips koszalin fdny
    uv run python scripts/compare_branches.py --a . --b ../friend-worktree --set problem   # the 11 hard clips
    uv run python scripts/compare_branches.py --a . --b ../friend-worktree --no-run        # only re-read results

Each version runs its own `main.py` (dev runner, its own config and models) on each clip and writes
<clip>_annotated.mp4 + <clip>.jsonl into out/compare/<a|b>/. Then per clip:

  first      first alert (seconds)                          -> how fast it detects (TTAL)
  alert%     share of frames with an alert
  multi%     share of frames with 2+ alerted boxes           -> extra boxes next to the vehicle
  boxes      distinct alerted vehicles over the clip (boxes matched frame to frame by overlap)
  diff       frames where A and B disagree (alert on/off, or a box only one of them has)

Neg clips: any alert is a false alarm. Then watch both side by side:
    uv run python scripts/play_side_by_side.py out/compare/a out/compare/b
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

PROBLEM = [  # clips agreed with the team for the A/B test
    "pos_pl_koszalin_ambulance", "pos_Instant Karma For Passing Stopped School Bus",
    "pos_uk_police_night", "pos_uk_catford_police", "pos_uk_ambulance_oncoming_dashcam",
    "pos_Right Place Right Time", "pos_us_fdny_ambulance", "pos_us_fhp_police",
    "pos_us_fire_truck_rushing_dashcam", "pos_us_paterson_unmarked_police", "pos_ca_montreal_fire_truck",
]


def find_clips(names: list[str]) -> list[Path]:
    out = []
    for n in names:
        hits = sorted(p for p in glob.glob(str(ROOT / "clips" / "*.mp4")) if n.lower() in Path(p).name.lower())
        if not hits:
            print(f"!! no clip matches '{n}'")
        out += [Path(h) for h in hits[:1]]
    return out


def run_side(repo: Path, clip: Path, out: Path, config: str | None = None) -> bool:
    out.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    log = out / f"{clip.stem}.log"
    with open(log, "w", encoding="utf-8") as f:
        cmd = ["uv", "run", "python", "main.py", str(clip), "--out", str(out.resolve())]
        if config:
            cmd += ["--config", config]
        rc = subprocess.call(cmd,
                             cwd=repo, stdout=f, stderr=subprocess.STDOUT, env=env)
    return rc == 0


def iou(a: list[int], b: list[int]) -> float:
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    inter = w * h
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


def metrics(jsonl: Path, fps: float) -> dict:
    return metrics_of([json.loads(l) for l in jsonl.read_text(encoding="utf-8").splitlines() if l.strip()], fps)


def metrics_of(recs: list[dict], fps: float) -> dict:
    n = len(recs)
    alert = [r["emergency_active"] for r in recs]
    first = next((i for i, a in enumerate(alert) if a), None)
    multi = sum(len(r["vehicles"]) >= 2 for r in recs)
    tracks: list[list[int]] = []  # last box of each distinct alerted vehicle
    last_seen: list[int] = []
    for i, r in enumerate(recs):
        for v in r["vehicles"]:
            b = v["box_2d"]
            j = max(range(len(tracks)), key=lambda k: iou(tracks[k], b), default=None)
            if j is not None and iou(tracks[j], b) > 0.3 and i - last_seen[j] <= int(fps):
                tracks[j], last_seen[j] = b, i
            else:
                tracks.append(b)
                last_seen.append(i)
    return dict(n=n, recs=recs, first=None if first is None else first / fps,
                alert=100 * sum(alert) / max(1, n), multi=100 * multi / max(1, n), boxes=len(tracks))


def frame_diffs(ra: list[dict], rb: list[dict]) -> list[int]:
    """Frames where A and B disagree: alert on/off, or a box in one with no overlapping box in the other."""
    out = []
    for i, (a, b) in enumerate(zip(ra, rb)):
        if a["emergency_active"] != b["emergency_active"]:
            out.append(i)
            continue
        ba, bb = [v["box_2d"] for v in a["vehicles"]], [v["box_2d"] for v in b["vehicles"]]
        if any(all(iou(x, y) < 0.5 for y in bb) for x in ba) or any(all(iou(y, x) < 0.5 for x in ba) for y in bb):
            out.append(i)
    return out


def spans(frames: list[int], fps: float) -> str:
    """[3, 4, 5, 40, 41] -> '0.1-0.2s 1.3-1.4s' (first 4 stretches)."""
    if not frames:
        return ""
    runs, s, p = [], frames[0], frames[0]
    for f in frames[1:]:
        if f != p + 1:
            runs.append((s, p))
            s = f
        p = f
    runs.append((s, p))
    return " ".join(f"{a / fps:.1f}-{b / fps:.1f}s" for a, b in runs[:4]) + (" ..." if len(runs) > 4 else "")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--a", type=Path, default=ROOT, help="checkout A (default: this one)")
    p.add_argument("--b", type=Path, required=True, help="checkout B (e.g. a git worktree of the other branch)")
    p.add_argument("--clips", nargs="*", default=[], help="parts of clip names")
    p.add_argument("--set", choices=("problem",), help="problem = the 11 agreed test clips")
    p.add_argument("--out", type=Path, default=ROOT / "out" / "compare")
    p.add_argument("--no-run", action="store_true", help="only compare results already in --out")
    p.add_argument("--b-config", help="config file for B, relative to B's checkout (e.g. configs/agree_v2.yaml)")
    p.add_argument("--a-from", type=Path, help="reuse A's outputs from this folder instead of running A")
    p.add_argument("--neg", action="store_true", help="also the 7 neg_* clips")
    a = p.parse_args()

    neg = ["neg_A Motorway", "neg_BMW", "neg_Impatience", "neg_SUV", "neg_uk_rain", "neg_uk_red_light",
           "neg_uk_road_rage"] if a.neg else []
    clips = find_clips((PROBLEM if a.set == "problem" else []) + a.clips + neg)
    if not clips:
        print("no clips: use --set problem or --clips NAME ...")
        return 1
    sides = {"a": a.a.resolve(), "b": a.b.resolve()}
    if not a.no_run:
        for i, clip in enumerate(clips, 1):
            for side, repo in sides.items():
                if side == "a" and a.a_from:
                    import shutil
                    (a.out / "a").mkdir(parents=True, exist_ok=True)
                    for ext in (".jsonl", "_annotated.mp4"):
                        src = a.a_from / f"{clip.stem}{ext}"
                        if src.exists():
                            shutil.copy2(src, a.out / "a" / src.name)
                    continue
                print(f"[{i}/{len(clips)}] {side}: {clip.stem}", flush=True)
                if not run_side(repo, clip, a.out / side, a.b_config if side == "b" else None):
                    print(f"   !! {side} failed, see {a.out / side / (clip.stem + '.log')}")

    import cv2

    print(f"\nA = {sides['a']}\nB = {sides['b']}\n")
    print(f"{'clip':34} {'first A':>7} {'B':>6} | {'alert% A':>8} {'B':>4} | {'multi% A':>8} {'B':>4} | "
          f"{'boxes A':>7} {'B':>3} | diff frames")
    for clip in clips:
        fa, fb = a.out / "a" / f"{clip.stem}.jsonl", a.out / "b" / f"{clip.stem}.jsonl"
        if not (fa.exists() and fb.exists()):
            print(f"{clip.stem[:34]:34} missing output")
            continue
        fps = cv2.VideoCapture(str(clip)).get(cv2.CAP_PROP_FPS) or 30.0
        ma, mb = metrics(fa, fps), metrics(fb, fps)
        d = frame_diffs(ma["recs"], mb["recs"])
        fmt = lambda x: "-" if x is None else f"{x:.1f}s"
        print(f"{clip.stem[:34]:34} {fmt(ma['first']):>7} {fmt(mb['first']):>6} | {ma['alert']:7.0f}% {mb['alert']:3.0f}% | "
              f"{ma['multi']:7.0f}% {mb['multi']:3.0f}% | {ma['boxes']:7} {mb['boxes']:3} | "
              f"{len(d):4} {spans(d, fps)}")
    print("\nfirst: lower = faster alert. multi% / boxes: higher usually = extra boxes next to the vehicle.")
    print(f"Watch: uv run python scripts/play_side_by_side.py \"{a.out / 'a'}\" \"{a.out / 'b'}\"")
    return 0


if __name__ == "__main__":
    sys.exit(main())
