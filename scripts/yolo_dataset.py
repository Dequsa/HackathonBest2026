"""Build a YOLO training set with an "emergency_vehicle" class (option C).

    uv run python scripts/yolo_dataset.py            # -> datasets/yolo_emergency/ (data.yaml, images/, labels/)

Classes: 0 vehicle, 1 emergency_vehicle. Every training image is a full video frame with every
vehicle the current COCO detector finds, so the fine-tuned detector learns both classes at once.

Sources
  hand-labelled   frames of the Desktop compilations (datasets/train_desktop: crops.csv +
                  labels.csv from review.html). Vehicles too small to have been labelled count as
                  "vehicle". A frame containing any "unsure" vehicle is skipped.
  pseudo-labelled frames of datasets/raw_youtube/*.mp4 every --every seconds, labelled by the
                  trained CLIP probe: p > --hi -> emergency, p < --lo -> vehicle; a frame with any
                  vehicle in between is skipped (no doubtful lessons). Small boxes -> vehicle.
  known negative  --negatives videos (no emergency vehicle at all, confirmed by a person), every
                  --neg-every seconds: every detected vehicle is "vehicle". These teach the model
                  its own mistakes (hard negatives) and are never pseudo-labelled.
Leak check: a frame whose vehicle crops are near-duplicates (CLIP cosine > --dup) of a crop from
the labelled test clips (datasets/vehicle_crops) is skipped, so clips/ stays an honest test set.
Whole videos in VAL_VIDEOS go to the validation split.
"""

from __future__ import annotations

import argparse
import collections
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import openvino as ov

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.classify.clip import preprocess, square_crop  # noqa: E402
from src.config import load_config  # noqa: E402
from src.detect.yolo import YoloDetector  # noqa: E402

VAL_VIDEOS = {"all_vehicles_poland_part05", "fire_trucks_usa_part03", "police_car_usa_part07", "chases_3000"}
SAVE_WIDTH = 1280


class Writer:
    def __init__(self, out: Path) -> None:
        self.out, self.counts = out, collections.Counter()
        for split in ("train", "val"):
            (out / "images" / split).mkdir(parents=True, exist_ok=True)
            (out / "labels" / split).mkdir(parents=True, exist_ok=True)

    def write(self, video: str, frame_idx: int, frame: np.ndarray, boxes: list[tuple], classes: list[int]) -> None:
        split = "val" if video in VAL_VIDEOS else "train"
        h, w = frame.shape[:2]
        s = SAVE_WIDTH / w
        name = f"{video}_{frame_idx:06d}"
        cv2.imwrite(str(self.out / "images" / split / f"{name}.jpg"),
                    cv2.resize(frame, (SAVE_WIDTH, int(round(h * s)))), [cv2.IMWRITE_JPEG_QUALITY, 90])
        with open(self.out / "labels" / split / f"{name}.txt", "w") as f:
            for (x0, y0, x1, y1), c in zip(boxes, classes):
                f.write(f"{c} {(x0 + x1) / 2 / w:.6f} {(y0 + y1) / 2 / h:.6f} {(x1 - x0) / w:.6f} {(y1 - y0) / h:.6f}\n")
        self.counts[f"{split}_images"] += 1
        self.counts[f"{split}_emergency"] += sum(classes)
        self.counts[f"{split}_vehicle"] += len(classes) - sum(classes)


class Clip:
    """CLIP embeddings + trained probe, and the near-duplicate check against the test clips."""

    def __init__(self, cfg, probe: Path, test_emb: Path) -> None:
        d = Path(cfg.model_dir)
        meta = json.loads((d / "labels.json").read_text())
        self.size, self.cfg = int(meta["input_size"]), cfg
        self.mean, self.std = np.array(meta["mean"], np.float32), np.array(meta["std"], np.float32)
        self.model = ov.Core().compile_model(str(d / "image_encoder.xml"), "CPU")
        z = np.load(probe)
        self.w, self.b = z["w"], float(z["b"])
        t = np.load(test_emb)
        self.test = t / np.linalg.norm(t, axis=1, keepdims=True)

    def embed(self, frame: np.ndarray, box: tuple) -> np.ndarray:
        crop = square_crop(frame, box, self.cfg.crop_pad)
        e = self.model(preprocess(crop, self.size, self.mean, self.std))[0][0]
        return e / np.linalg.norm(e)

    def p(self, e: np.ndarray) -> float:
        return float(1 / (1 + np.exp(-(e @ self.w + self.b))))

    def max_test_sim(self, e: np.ndarray) -> float:
        return float((self.test @ e).max())


def frames_at(path: Path, wanted: set[int]):
    """Yield (index, frame) for the wanted frame indices, decoding sequentially (exact frames)."""
    cap = cv2.VideoCapture(str(path))
    last = max(wanted) if wanted else -1
    i = -1
    while i < last:
        i += 1
        if i not in wanted:
            if not cap.grab():
                return
            continue
        ok, frame = cap.read()
        if not ok:
            return
        yield i, frame


def hand_labelled(data: Path, videos: Path, det: YoloDetector, out: Writer, min_side: int) -> collections.Counter:
    with open(data / "crops.csv", newline="", encoding="utf-8") as f:
        crops = list(csv.DictReader(f))
    with open(data / "labels.csv", newline="", encoding="utf-8") as f:
        label = {int(r["crop"]): r["label"] for r in csv.DictReader(f)}
    by_frame: dict[tuple[str, int], list[tuple[tuple, str]]] = collections.defaultdict(list)
    for i, r in enumerate(crops):
        box = (int(r["x0"]), int(r["y0"]), int(r["x1"]), int(r["y1"]))
        by_frame[(r["slug"], int(r["frame"]))].append((box, label.get(i, "unsure")))
    skipped = collections.Counter()
    for video in sorted({v for v, _ in by_frame}):
        wanted = {f for v, f in by_frame if v == video}
        for fi, frame in frames_at(videos / f"{video}.mp4", wanted):
            known = by_frame[(video, fi)]
            if any(lab == "unsure" for _, lab in known):
                skipped["unsure vehicle in frame"] += 1
                continue
            boxes, classes = [], []
            lab_of = {b: lab for b, lab in known}
            for d in det(frame):
                lab = lab_of.get(tuple(int(c) for c in d.box))
                if lab is None and min(d.box[2] - d.box[0], d.box[3] - d.box[1]) >= min_side:
                    lab = "not"  # big but dropped by the crop filter (dark / flat): an ordinary vehicle
                boxes.append(tuple(int(c) for c in d.box))
                classes.append(1 if lab == "emergency" else 0)
            out.write(video, fi, frame, boxes, classes)
    return skipped


def pseudo_labelled(videos: list[Path], det: YoloDetector, clip: Clip, out: Writer, every: float,
                    lo: float, hi: float, dup: float, min_side: int) -> collections.Counter:
    skipped = collections.Counter()
    for path in videos:
        cap = cv2.VideoCapture(str(path))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        step = max(1, round(every * fps))
        for fi, frame in frames_at(path, set(range(0, n, step))):
            boxes, classes, ok = [], [], True
            for d in det(frame):
                box = tuple(int(c) for c in d.box)
                if min(box[2] - box[0], box[3] - box[1]) < min_side:
                    boxes.append(box)
                    classes.append(0)
                    continue
                e = clip.embed(frame, box)
                if clip.max_test_sim(e) > dup:
                    skipped["near-duplicate of a test clip"] += 1
                    ok = False
                    break
                p = clip.p(e)
                if lo <= p <= hi:
                    skipped["doubtful vehicle in frame"] += 1
                    ok = False
                    break
                boxes.append(box)
                classes.append(1 if p > hi else 0)
            if ok:
                out.write(path.stem, fi, frame, boxes, classes)
    return skipped


def known_negative(videos: list[Path], det: YoloDetector, out: Writer, every: float) -> int:
    n = 0
    for path in videos:
        cap = cv2.VideoCapture(str(path))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        for fi, frame in frames_at(path, set(range(0, total, max(1, round(every * fps))))):
            boxes = [tuple(int(c) for c in d.box) for d in det(frame)]
            out.write(path.stem, fi, frame, boxes, [0] * len(boxes))
            n += 1
    return n


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, default=ROOT / "datasets" / "yolo_emergency")
    p.add_argument("--desktop-data", type=Path, default=ROOT / "datasets" / "train_desktop")
    p.add_argument("--desktop-videos", type=Path, default=Path.home() / "Desktop" / "clips")
    p.add_argument("--youtube", default=str(ROOT / "datasets" / "raw_youtube" / "*.mp4"))
    p.add_argument("--probe", type=Path, default=ROOT / "datasets" / "train_desktop" / "clip_probe_v3_augment.npz")
    p.add_argument("--test-emb", type=Path, default=ROOT / "datasets" / "vehicle_crops" / "embeddings.npy")
    p.add_argument("--every", type=float, default=2.0)
    p.add_argument("--lo", type=float, default=0.1)
    p.add_argument("--hi", type=float, default=0.9)
    p.add_argument("--dup", type=float, default=0.95)
    p.add_argument("--min-side", type=int, default=40)
    p.add_argument("--negatives", default="", help="glob of videos with no emergency vehicle (hard negatives)")
    p.add_argument("--neg-every", type=float, default=0.5)
    a = p.parse_args()
    cfg = load_config(ROOT / "config.yaml")
    det = YoloDetector(cfg.detector)
    out = Writer(a.out)
    s1 = hand_labelled(a.desktop_data, a.desktop_videos, det, out, a.min_side)
    print(f"hand-labelled done: {dict(out.counts)} skipped {dict(s1)}", flush=True)
    import glob
    negs = sorted(Path(x) for x in glob.glob(a.negatives)) if a.negatives else []
    n_neg = known_negative(negs, det, out, a.neg_every)
    print(f"known-negative frames: {n_neg} from {[v.name for v in negs]}", flush=True)
    yt = [v for v in sorted(Path(x) for x in glob.glob(a.youtube)) if v not in negs]
    s2 = pseudo_labelled(yt, det, Clip(cfg.classifier, a.probe, a.test_emb), out, a.every, a.lo, a.hi, a.dup, a.min_side)
    (a.out / "data.yaml").write_text(f"path: {a.out}\ntrain: images/train\nval: images/val\n"
                                     f"names:\n  0: vehicle\n  1: emergency_vehicle\n")
    print(f"total: {dict(out.counts)}\nskipped (pseudo): {dict(s2)}\n-> {a.out / 'data.yaml'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
