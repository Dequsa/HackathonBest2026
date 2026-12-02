"""Try decision-layer settings on many clips at once (cached YOLO boxes, no video output).

    uv run python scripts/sweep.py                                   # built-in probe variants, 11 hard + 7 neg clips
    uv run python scripts/sweep.py --variant v1 classifier.probe_veto=0.3 --variant v2 classifier.probe_blend=0.5

Per variant: summed over the pos clips, mean first alert (s), alert %, frames with 2+ boxes,
distinct alerted vehicles, and false-alarm frames on the neg clips; then per clip vs the base.
Only the decision layer (tracker + flash logic + CLIP / probe); no lightbar model, no audio.
"""

from __future__ import annotations

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from compare_branches import PROBLEM, find_clips, metrics_of  # noqa: E402

NEG = ["neg_A Motorway", "neg_BMW", "neg_Impatience", "neg_SUV", "neg_uk_rain", "neg_uk_red_light",
       "neg_uk_road_rage"]
PROBE = "models/clip_probe.npz"
DEFAULT_VARIANTS = {
    "base": [],
    "neighbours": ["classifier.neighbour_probe_any=true"],
    "veto0.2": ["classifier.probe_veto=0.2"],
    "veto0.3": ["classifier.probe_veto=0.3"],
    "veto0.4": ["classifier.probe_veto=0.4"],
    "blend0.3": ["classifier.probe_blend=0.3"],
    "blend0.5": ["classifier.probe_blend=0.5"],
}


def apply(cfg, sets: list[str]):
    for s in sets:
        key, val = s.split("=", 1)
        sec, name = key.split(".", 1)
        cfg = replace(cfg, **{sec: replace(getattr(cfg, sec), **{name: yaml.safe_load(val)})})
    return cfg


def run(variant: str, sets: list[str], clip: str) -> tuple[str, str, list[dict], float]:
    import cv2

    from golden import cached_boxes
    from src.classify.decision import EmergencyDecider
    from src.config import load_config
    from src.output import build_record
    from src.tracking import IouTracker

    cfg = apply(load_config(ROOT / "config.yaml"), [f"classifier.neighbour_probe={PROBE}"] + sets)
    cap = cv2.VideoCapture(clip)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    tr = IouTracker(cfg.tracker, frame_size=(int(cap.get(3)), int(cap.get(4))))
    dec = EmergencyDecider(cfg, fps)
    recs = []
    for dets in cached_boxes(Path(clip), cfg):
        ok, frame = cap.read()
        if not ok:
            break
        b, ids = tr.update(dets)
        recs.append(build_record(dec.step(frame, b, ids)))
    return variant, clip, recs, fps


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--variant", nargs="+", action="append", metavar=("NAME", "SECTION.KEY=VALUE"),
                   help="a variant: name then overrides (repeatable); default: built-in probe variants")
    p.add_argument("--jobs", type=int, default=6)
    a = p.parse_args()
    variants = {v[0]: v[1:] for v in a.variant} if a.variant else DEFAULT_VARIANTS
    if "base" not in variants:
        variants = {"base": [], **variants}
    pos, neg = find_clips(PROBLEM), find_clips(NEG)
    clips = [str(c) for c in pos + neg]

    res: dict[str, dict[str, dict]] = {v: {} for v in variants}
    with ProcessPoolExecutor(max_workers=a.jobs) as ex:
        futs = [ex.submit(run, v, s, c) for v, s in variants.items() for c in clips]
        for f in futs:
            v, c, recs, fps = f.result()
            res[v][c] = metrics_of(recs, fps)
            print(f"  done {v:11} {Path(c).stem[:40]}", file=sys.stderr, flush=True)

    print(f"{'variant':12} {'first(s)':>8} {'alert%':>7} {'multi%':>7} {'boxes':>6} {'neg FP frames':>14}")
    for v in variants:
        ms = [res[v][str(c)] for c in pos]
        firsts = [m["first"] for m in ms if m["first"] is not None]
        missed = sum(m["first"] is None for m in ms)
        fp = sum(round(res[v][str(c)]["alert"] * res[v][str(c)]["n"] / 100) for c in neg)
        print(f"{v:12} {sum(firsts) / max(1, len(firsts)):8.2f} {sum(m['alert'] for m in ms) / len(ms):6.1f}% "
              f"{sum(m['multi'] for m in ms) / len(ms):6.1f}% {sum(m['boxes'] for m in ms):6} {fp:14}"
              + (f"   ({missed} pos clip(s) with no alert)" if missed else ""))
    print("\nper clip: first / alert% / boxes   (base -> variant, only where something changed)")
    for c in pos + neg:
        b = res["base"][str(c)]
        for v in variants:
            if v == "base":
                continue
            m = res[v][str(c)]
            if (m["first"], round(m["alert"]), m["boxes"]) != (b["first"], round(b["alert"]), b["boxes"]):
                f = lambda x: "-" if x is None else f"{x:.1f}"
                print(f"  {c.stem[:32]:32} {v:11} {f(b['first'])}->{f(m['first'])}s  "
                      f"{b['alert']:.0f}->{m['alert']:.0f}%  boxes {b['boxes']}->{m['boxes']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
