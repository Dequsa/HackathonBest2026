"""Play the annotated videos of two or three versions side by side, in sync.

    uv run python scripts/play_side_by_side.py out/compare/a out/compare/b
    uv run python scripts/play_side_by_side.py dirA dirB dirC --labels mine his his+nb --clip catford
    uv run python scripts/play_side_by_side.py out/compare/a out/compare/b --only-diff

Keys:  space pause / play   d or ->  next frame   a or <-  previous frame (while paused)
       j  back 0.5 s   l  forward 0.5 s   (also while playing)
       n next clip   p previous clip   + / - faster / slower   q quit
Frames where the versions' JSONLs disagree get a yellow bar between the panes that differ.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

H = 540  # height of each pane on screen (lowered for 3 panes)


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


def jsonl_of(video: Path) -> Path:
    return video.with_name(video.name.replace("_annotated.mp4", ".jsonl"))


def fit(frame: np.ndarray | None, w: int, h: int) -> np.ndarray:
    if frame is None:
        return np.zeros((h, w, 3), np.uint8)
    return cv2.resize(frame, (w, h))


def put(img: np.ndarray, text: str, org: tuple[int, int], color=(255, 255, 255), scale: float = 0.7) -> None:
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 4)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 2)


def play(videos: list[Path], labels: list[str]) -> str:
    caps = [cv2.VideoCapture(str(v)) for v in videos]
    alerts = [load_alerts(jsonl_of(v)) for v in videos]
    fps = caps[0].get(cv2.CAP_PROP_FPS) or 30.0
    n = int(min(c.get(cv2.CAP_PROP_FRAME_COUNT) for c in caps))
    h = H if len(videos) == 2 else 420
    w = int(round(caps[0].get(3) * h / max(1.0, caps[0].get(4))))
    idx, paused, speed, seek = 0, False, 1.0, False
    half = max(1, int(round(fps / 2)))
    name = videos[0].name.replace("_annotated.mp4", "")
    while True:
        if paused or seek:
            for c in caps:
                c.set(cv2.CAP_PROP_POS_FRAMES, idx)
            seek = False
        frames = [c.read() for c in caps]
        if not any(ok for ok, _ in frames) or idx >= n:
            return "next"
        panes, any_diff = [], False
        for i, (ok, f) in enumerate(frames):
            pane = fit(f if ok else None, w, h)
            put(pane, labels[i], (10, h - 14))
            panes.append(pane)
            if i + 1 < len(frames):
                d = idx < len(alerts[i]) and idx < len(alerts[i + 1]) and boxes_differ(alerts[i][idx], alerts[i + 1][idx])
                any_diff |= d
                bar = np.zeros((h, 14, 3), np.uint8)
                if d:
                    bar[:] = (0, 220, 255)
                panes.append(bar)
        frame = np.hstack(panes)
        status = f"{name[:40]}  {idx / fps:6.2f}s  frame {idx}/{n}  x{speed:g}" + ("  PAUSED" if paused else "") \
                 + ("  DIFF" if any_diff else "")
        put(frame, status, (10, 28), (0, 255, 255) if any_diff else (255, 255, 255))
        cv2.imshow("side by side   (space pause, a/d frame, j/l 0.5 s, n/p clip, +/- speed, q quit)", frame)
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
        elif key == ord("j"):  # half a second back
            idx, seek = max(0, idx - half), True
            continue
        elif key == ord("l"):  # half a second forward
            idx, seek = min(n - 1, idx + half), True
            continue
        elif paused and key in (ord("a"), 0x250000, 2424832):  # left arrow (Windows / Linux codes)
            idx = max(0, idx - 1)
            continue
        elif paused and key in (ord("d"), 0x270000, 2555904):  # right arrow
            idx += 1
            continue
        if not paused:
            idx += 1


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("dirs", type=Path, nargs="+", help="2 or 3 output folders with *_annotated.mp4 + *.jsonl")
    p.add_argument("--clip", default="", help="only clips whose name contains this")
    p.add_argument("--labels", nargs="+", default=None, help="names shown on the panes")
    p.add_argument("--only-diff", action="store_true", help="only clips where the versions' JSONLs differ")
    a = p.parse_args()
    if not 2 <= len(a.dirs) <= 3:
        print("give 2 or 3 folders")
        return 1
    labels = a.labels if a.labels and len(a.labels) == len(a.dirs) else [d.name for d in a.dirs]
    vids = sorted(v for v in a.dirs[0].glob("*_annotated.mp4")
                  if a.clip.lower() in v.name.lower() and all((d / v.name).exists() for d in a.dirs[1:]))
    if a.only_diff:
        def differs(v: Path) -> bool:
            js = [load_alerts(jsonl_of(d / v.name)) for d in a.dirs]
            return any(boxes_differ(x, y) for i in range(len(js) - 1) for x, y in zip(js[i], js[i + 1]))
        vids = [v for v in vids if differs(v)]
    if not vids:
        print(f"no matching *_annotated.mp4 in all of {[str(d) for d in a.dirs]}")
        return 1
    i = 0
    while 0 <= i < len(vids):
        print(f"[{i + 1}/{len(vids)}] {vids[i].name}")
        r = play([d / vids[i].name for d in a.dirs], labels)
        if r == "quit":
            break
        i = max(0, i + (-1 if r == "prev" else 1))
    cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    sys.exit(main())
