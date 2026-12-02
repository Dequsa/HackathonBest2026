"""Play the annotated videos of two versions side by side, in sync.

    uv run python scripts/play_side_by_side.py out/compare/a out/compare/b
    uv run python scripts/play_side_by_side.py out/compare/a out/compare/b --clip catford

Keys:  space pause / play   d or ->  next frame   a or <-  previous frame (while paused)
       n next clip   p previous clip   + / - faster / slower   q quit
Frames where the two JSONLs disagree get a yellow "DIFF" marker in the middle bar.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

H = 540  # height of each half on screen


def load_alerts(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def boxes_differ(a: dict, b: dict) -> bool:
    if a["emergency_active"] != b["emergency_active"]:
        return True
    ba = sorted(tuple(v["box_2d"]) for v in a["vehicles"])
    bb = sorted(tuple(v["box_2d"]) for v in b["vehicles"])
    return ba != bb


def fit(frame: np.ndarray | None, w: int) -> np.ndarray:
    if frame is None:
        return np.zeros((H, w, 3), np.uint8)
    return cv2.resize(frame, (w, H))


def play(va: Path, vb: Path, label_a: str, label_b: str) -> str:
    ca, cb = cv2.VideoCapture(str(va)), cv2.VideoCapture(str(vb))
    fps = ca.get(cv2.CAP_PROP_FPS) or 30.0
    n = int(min(ca.get(cv2.CAP_PROP_FRAME_COUNT), cb.get(cv2.CAP_PROP_FRAME_COUNT)))
    w = int(round(ca.get(3) * H / max(1.0, ca.get(4))))
    ja = load_alerts(va.with_name(va.name.replace("_annotated.mp4", ".jsonl")))
    jb = load_alerts(vb.with_name(vb.name.replace("_annotated.mp4", ".jsonl")))
    idx, paused, speed = 0, False, 1.0
    name = va.name.replace("_annotated.mp4", "")
    while True:
        ca.set(cv2.CAP_PROP_POS_FRAMES, idx) if paused else None
        cb.set(cv2.CAP_PROP_POS_FRAMES, idx) if paused else None
        oka, fa = ca.read()
        okb, fb = cb.read()
        if not (oka or okb) or idx >= n:
            return "next"
        left, right = fit(fa if oka else None, w), fit(fb if okb else None, w)
        bar = np.zeros((H, 14, 3), np.uint8)
        diff = idx < len(ja) and idx < len(jb) and boxes_differ(ja[idx], jb[idx])
        if diff:
            bar[:] = (0, 220, 255)
        frame = np.hstack([left, bar, right])
        for x, text in ((10, f"A {label_a}"), (w + 24, f"B {label_b}")):
            cv2.putText(frame, text, (x, H - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4)
            cv2.putText(frame, text, (x, H - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        status = f"{name[:40]}  {idx / fps:6.2f}s  frame {idx}/{n}  x{speed:g}" + ("  PAUSED" if paused else "") \
                 + ("  DIFF" if diff else "")
        cv2.putText(frame, status, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4)
        cv2.putText(frame, status, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255) if diff else (255, 255, 255), 2)
        cv2.imshow("A | B   (space pause, a/d step, n/p clip, +/- speed, q quit)", frame)
        key = cv2.waitKeyEx(0 if paused else max(1, int(1000 / (fps * speed)))) & 0xFFFFFF
        if key in (ord("q"), 27):
            return "quit"
        if key == ord(" "):
            paused = not paused
        elif key == ord("n"):
            return "next"
        elif key == ord("p"):
            return "prev"
        elif key in (ord("+"), ord("=")):
            speed = min(8.0, speed * 2)
        elif key == ord("-"):
            speed = max(0.125, speed / 2)
        elif paused and key in (ord("a"), 0x250000, 2424832):  # left arrow (Windows / Linux codes)
            idx = max(0, idx - 1)
            continue
        elif paused and key in (ord("d"), 0x270000, 2555904):  # right arrow
            idx += 1
            continue
        if not paused:
            idx += 1
        elif key == ord(" "):
            pass


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("dir_a", type=Path)
    p.add_argument("dir_b", type=Path)
    p.add_argument("--clip", default="", help="only clips whose name contains this")
    p.add_argument("--labels", nargs=2, default=None, metavar=("A", "B"), help="names shown on the halves")
    a = p.parse_args()
    labels = a.labels or [a.dir_a.name, a.dir_b.name]
    vids = sorted(v for v in a.dir_a.glob("*_annotated.mp4")
                  if a.clip.lower() in v.name.lower() and (a.dir_b / v.name).exists())
    if not vids:
        print(f"no matching *_annotated.mp4 in both {a.dir_a} and {a.dir_b}")
        return 1
    i = 0
    while 0 <= i < len(vids):
        print(f"[{i + 1}/{len(vids)}] {vids[i].name}")
        r = play(vids[i], a.dir_b / vids[i].name, *labels)
        if r == "quit":
            break
        i += -1 if r == "prev" else 1
        i = max(0, i)
    cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    sys.exit(main())
