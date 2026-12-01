"""Emergency-vehicle classifier, step 1: cut vehicle crops from the labelled clips.

    uv run python scripts/probe_extract.py              # all pos_/neg_ clips -> datasets/vehicle_crops/
    uv run python scripts/probe_extract.py --clips "clips/pos_uk_*.mp4"

    # Unlabelled training videos (e.g. long compilations): YOLO on one frame per second, no tracking
    uv run python scripts/probe_extract.py --sampled 1.0 --clips "$HOME/Desktop/clips/*.mp4" \
        --out datasets/train_desktop

Every vehicle track is followed with the pipeline's own tracker (YOLO boxes cached by
scripts/eval_clips.py, IoU + Kalman, fresh IDs after hard cuts) and sampled every --every
seconds while the detector really sees it (no coasted boxes) and its box is at least
classifier.min_box_px. Each crop is exactly what CLIP gets at run time:
square_crop(box, classifier.crop_pad) scaled to 224 x 224 (bicubic).

The current decision path (flash x zero-shot CLIP) runs alongside, so every track also records
whether today's pipeline flagged it and its zero-shot p_emergency, for comparison later.

Writes to --out:
  crops/<clip>/<track>_<frame>.jpg   the crops
  crops.csv                          one row per crop: clip, track, frame, time, box, file
  tracks.csv                         one row per track: crops, seconds, box height, flagged
                                     seconds, max zero-shot p, label (neg_ clip -> "not",
                                     pos_ clip -> empty: to be labelled in step 2)
  sheets/<clip>_<page>.jpg           one tile per track (first / middle / last crop) for labelling
"""

from __future__ import annotations

import argparse
import csv
import glob
import re
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from eval_clips import cached_boxes  # noqa: E402
from src.classify.clip import square_crop  # noqa: E402
from src.config import Config, load_config  # noqa: E402
from src.scenecut import SceneCut  # noqa: E402
from src.tracking import IouTracker  # noqa: E402

CROP = 224          # CLIP input size
THUMB = 96          # sheet thumbnail size
PER_PAGE = 40       # tracks per contact sheet
MIN_MEAN, MIN_STD = 20, 8  # skip near-black / flat crops (fades between shots)


def slug(stem: str) -> str:
    """Filesystem-safe short name (clip names have spaces, emoji, #...)."""
    return re.sub(r"[^A-Za-z0-9]+", "_", stem).strip("_")[:48]


def run_clip(clip: Path, cfg: Config, out: Path, every_s: float, max_per_track: int,
             pipeline: bool) -> tuple[list[dict], list[dict]]:
    name = slug(clip.stem)
    crop_dir = out / "crops" / name
    crop_dir.mkdir(parents=True, exist_ok=True)
    boxes_per_frame = cached_boxes(clip, cfg)
    cap = cv2.VideoCapture(str(clip))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    w, h = int(cap.get(3)), int(cap.get(4))
    tracker, cuts = IouTracker(cfg.tracker, frame_size=(w, h)), SceneCut(cfg.tracker)
    decider = None
    if pipeline and cfg.classifier.enabled:
        from src.classify.decision import EmergencyDecider
        decider = EmergencyDecider(cfg, fps)
    step = max(1, round(every_s * fps))
    min_px = cfg.classifier.min_box_px
    tracks: dict[int, dict] = {}
    crops: list[dict] = []
    for i, dets in enumerate(boxes_per_frame):
        ok, frame = cap.read()
        if not ok:
            break
        boxes, ids = tracker.update(dets, cut=cuts.step(frame))
        flagged: set[int] = set()
        if decider is not None:
            flagged = {v.track_id for v in decider.step(frame, boxes, ids).vehicles}
        seen = {tuple(d) for d in dets}
        for box, tid in zip(boxes, ids):
            t = tracks.setdefault(tid, dict(first=i, last=i, flagged=0, p=None, heights=[],
                                            last_sample=None, files=[]))
            t["last"] = i
            t["flagged"] += tid in flagged
            if decider is not None and (p := decider.p_emergency(tid)) is not None:
                t["p"] = p if t["p"] is None else max(t["p"], p)
            bw, bh = box[2] - box[0], box[3] - box[1]
            if tuple(box) not in seen or min(bw, bh) < min_px:
                continue  # only real detections (not Kalman-coasted boxes) big enough for CLIP
            if t["last_sample"] is not None and i - t["last_sample"] < step:
                continue
            if len(t["files"]) >= max_per_track:
                continue
            crop = cv2.resize(square_crop(frame, box, cfg.classifier.crop_pad), (CROP, CROP),
                              interpolation=cv2.INTER_CUBIC)
            if crop.mean() < MIN_MEAN or crop.std() < MIN_STD:
                continue  # fade from/to black or a flat frame: nothing to learn from
            t["last_sample"] = i
            t["heights"].append(bh)
            rel = f"crops/{name}/{tid:04d}_{i:05d}.jpg"
            cv2.imwrite(str(out / rel), crop, [cv2.IMWRITE_JPEG_QUALITY, 95])
            t["files"].append(rel)
            crops.append(dict(clip=clip.stem, slug=name, track=tid, frame=i, time_s=round(i / fps, 3),
                              x0=box[0], y0=box[1], x1=box[2], y1=box[3], file=rel))
    kind = "pos" if clip.name.startswith("pos_") else "neg"
    rows = []
    for tid, t in sorted(tracks.items()):
        if not t["files"]:
            continue
        rows.append(dict(clip=clip.stem, slug=name, kind=kind, track=tid, crops=len(t["files"]),
                         first_s=round(t["first"] / fps, 2), last_s=round(t["last"] / fps, 2),
                         box_h=int(np.median(t["heights"])), flagged_s=round(t["flagged"] / fps, 2),
                         p_zeroshot=None if t["p"] is None else round(t["p"], 3),
                         label="not" if kind == "neg" else "", _files=t["files"]))
    return rows, crops


def run_sampled(clip: Path, cfg: Config, out: Path, every_s: float, min_side: int) -> list[dict]:
    """YOLO on one frame every `every_s` seconds; every vehicle box with both sides >= min_side
    becomes a crop. No tracking, so labels are per crop (grouped by look in the next steps)."""
    from src.detect.yolo import YoloDetector

    name = slug(clip.stem)
    (out / "crops" / name).mkdir(parents=True, exist_ok=True)
    det = YoloDetector(cfg.detector)
    cap = cv2.VideoCapture(str(clip))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    step = max(1, round(every_s * fps))
    crops, i = [], -1
    while True:
        i += 1
        if i % step:
            if not cap.grab():  # skip without converting the frame
                break
            continue
        ok, frame = cap.read()
        if not ok:
            break
        for k, d in enumerate(det(frame)):
            x0, y0, x1, y1 = d.box
            if min(x1 - x0, y1 - y0) < min_side:
                continue
            crop = cv2.resize(square_crop(frame, d.box, cfg.classifier.crop_pad), (CROP, CROP),
                              interpolation=cv2.INTER_CUBIC)
            if crop.mean() < MIN_MEAN or crop.std() < MIN_STD:
                continue
            rel = f"crops/{name}/{i:06d}_{k:02d}.jpg"
            cv2.imwrite(str(out / rel), crop, [cv2.IMWRITE_JPEG_QUALITY, 95])
            crops.append(dict(clip=clip.stem, slug=name, track=-1, frame=i, time_s=round(i / fps, 3),
                              x0=x0, y0=y0, x1=x1, y1=y1, score=round(d.score, 3), file=rel))
    return crops


def tile(out: Path, r: dict) -> np.ndarray:
    files = r["_files"]
    pick = [files[0], files[len(files) // 2], files[-1]]  # three moments: a track switch shows up
    imgs = [cv2.resize(cv2.imread(str(out / f)), (THUMB, THUMB)) for f in pick]
    t = np.full((THUMB + 20, THUMB * 3, 3), 25, np.uint8)
    t[:THUMB] = np.hstack(imgs)
    p = f" p{r['p_zeroshot']:.2f}" if r["p_zeroshot"] is not None else ""
    flag = f" FLAG {r['flagged_s']:.1f}s" if r["flagged_s"] > 0 else ""
    color = (80, 80, 255) if r["flagged_s"] > 0 else (230, 230, 230)
    cv2.putText(t, f"#{r['track']} n{r['crops']}{p}{flag}", (3, THUMB + 15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.42, color, 1)
    return t


def sheets(out: Path, rows: list[dict], min_crops: int) -> int:
    """Contact sheets per clip, most suspicious tracks first (flagged, then high zero-shot p)."""
    (out / "sheets").mkdir(exist_ok=True)
    pages = 0
    for name in sorted({r["slug"] for r in rows}):
        rs = [r for r in rows if r["slug"] == name and r["crops"] >= min_crops]
        rs.sort(key=lambda r: (-r["flagged_s"], -(r["p_zeroshot"] or 0), -r["crops"]))
        for k in range(0, len(rs), PER_PAGE):
            tiles = [tile(out, r) for r in rs[k:k + PER_PAGE]]
            while len(tiles) % 4:
                tiles.append(np.full_like(tiles[0], 25))
            grid = np.vstack([np.hstack(tiles[j:j + 4]) for j in range(0, len(tiles), 4)])
            head = np.full((26, grid.shape[1], 3), 0, np.uint8)
            cv2.putText(head, f"{name}  page {k // PER_PAGE + 1}", (6, 18),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1)
            cv2.imwrite(str(out / "sheets" / f"{name}_{k // PER_PAGE + 1}.jpg"), np.vstack([head, grid]),
                        [cv2.IMWRITE_JPEG_QUALITY, 88])
            pages += 1
    return pages


def write_csv(path: Path, rows: list[dict]) -> None:
    rows = [{k: v for k, v in r.items() if not k.startswith("_")} for r in rows]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--clips", default=str(ROOT / "clips" / "*.mp4"))
    p.add_argument("--config", type=Path, default=ROOT / "config.yaml")
    p.add_argument("--out", type=Path, default=ROOT / "datasets" / "vehicle_crops")
    p.add_argument("--every", type=float, default=0.5, help="seconds between crops of one track")
    p.add_argument("--max-per-track", type=int, default=40)
    p.add_argument("--min-crops", type=int, default=2, help="shorter tracks are left out of the sheets")
    p.add_argument("--no-pipeline", action="store_true", help="skip flash/CLIP (no flagged / p columns)")
    p.add_argument("--sampled", type=float, default=0.0, metavar="SECONDS",
                   help="unlabelled videos: YOLO on one frame every SECONDS, no tracking, any file name")
    p.add_argument("--min-side", type=int, default=40, help="--sampled: smallest box side kept (px)")
    a = p.parse_args()
    cfg = load_config(a.config)
    a.out.mkdir(parents=True, exist_ok=True)
    if a.sampled > 0:
        all_crops = []
        for c in sorted(Path(c) for c in glob.glob(a.clips)):
            crops = run_sampled(c, cfg, a.out, a.sampled, a.min_side)
            all_crops += crops
            print(f"{c.stem[:55]:55} crops {len(crops):5d}", flush=True)
        write_csv(a.out / "crops.csv", all_crops)
        print(f"\n{len(all_crops)} crops -> {a.out}")
        return 0
    clips = sorted(Path(c) for c in glob.glob(a.clips) if Path(c).name.startswith(("pos_", "neg_")))
    all_tracks, all_crops = [], []
    for c in clips:
        rows, crops = run_clip(c, cfg, a.out, a.every, a.max_per_track, not a.no_pipeline)
        all_tracks += rows
        all_crops += crops
        flagged = sum(r["flagged_s"] > 0 for r in rows)
        print(f"{c.stem[:55]:55} tracks {len(rows):3d}  crops {len(crops):4d}  flagged {flagged}", flush=True)
    write_csv(a.out / "tracks.csv", all_tracks)
    write_csv(a.out / "crops.csv", all_crops)
    pages = sheets(a.out, all_tracks, a.min_crops)
    pos = [r for r in all_tracks if r["kind"] == "pos"]
    print(f"\n{len(all_tracks)} tracks ({len(pos)} in pos_ clips to label, "
          f"{sum(r['crops'] >= a.min_crops for r in pos)} with >= {a.min_crops} crops), "
          f"{len(all_crops)} crops, {pages} sheets -> {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
