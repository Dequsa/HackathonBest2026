"""Roboflow full-frame lightbar export -> vehicle-crop YOLO dataset, split by clip.

Run from the repo root, so crops match run time (src.flash.lightbar.crop_box):
    uv run python scripts/lightbar_dataset.py <roboflow_yolov11_export_dir> <out_dir>
Then train with scripts/lightbar_train_colab.ipynb (zip <out_dir>), evaluate with
scripts/lightbar_eval.py, copy the INT8 IR to models/lightbar_int8_openvino_model/lightbar.xml.

Crops: YOLO vehicle boxes (car/bus/truck) from every frame.
  * a lightbar box >= 60 % inside a crop is labelled there (clipped to the crop);
  * a crop that cuts a lightbar (15-60 % inside) is dropped (ambiguous);
  * a lightbar no vehicle box covers gets a synthetic vehicle box around it (positives are scarce);
  * negatives: crops without a lightbar, only from negative clips and from labelled frames of
    positive clips (an empty frame of a positive clip may just be a missing label);
  * train positives also get 2 jittered crops (detector boxes wobble at run time).
"""
from __future__ import annotations

import random
import re
import sys
from collections import Counter, defaultdict
from dataclasses import replace
from pathlib import Path

import cv2

sys.path.insert(0, str(Path.cwd()))
from src.config import load_config  # noqa: E402
from src.detect.yolo import YoloDetector  # noqa: E402
from src.flash.lightbar import crop_box  # noqa: E402

VAL_CLIPS = ("pos_uk_police_night", "pos_us_chp_camaro_police", "pos_us_fire_truck_e7d4",
             "neg_uk_road_rage_night", "neg_uk_red_light_day",
             "nowy_london_emergency_abulance", "nowy_endicott_fire_dept", "nowy_3_nj_troopers")
MIN_SIDE, NEG_RATIO, JITTER = 24, 1.5, 2
random.seed(0)


def frame_name(p: Path) -> str:
    return re.sub(r"_(jpg|jpeg|png)\.rf\.[0-9a-f]+$", "", p.stem)


def clip_of(name: str) -> str:
    return re.sub(r"_f\d+$", "", name)


def inside(lb, crop) -> float:
    ix = max(0, min(lb[2], crop[2]) - max(lb[0], crop[0]))
    iy = max(0, min(lb[3], crop[3]) - max(lb[1], crop[1]))
    return ix * iy / max(1e-6, (lb[2] - lb[0]) * (lb[3] - lb[1]))


def classify(lbs, crop, vb):
    """Per lightbar: 'in' (label it), 'cut' (drop the crop) or 'out'. A lightbar in the lower half
    of the vehicle box belongs to another vehicle in front of it -> ambiguous, drop the crop."""
    res = []
    for lb in lbs:
        f = inside(lb, crop)
        roof = ((lb[1] + lb[3]) / 2 - vb[1]) / max(1, vb[3] - vb[1]) <= 0.5
        res.append("in" if f >= 0.6 and roof else "cut" if f > 0.15 else "out")
    return res


def yolo_line(lb, crop) -> str:
    cx0, cy0, cx1, cy1 = crop
    w, h = cx1 - cx0, cy1 - cy0
    x0, y0 = max(lb[0], cx0) - cx0, max(lb[1], cy0) - cy0
    x1, y1 = min(lb[2], cx1) - cx0, min(lb[3], cy1) - cy0
    return f"0 {(x0 + x1) / 2 / w:.6f} {(y0 + y1) / 2 / h:.6f} {(x1 - x0) / w:.6f} {(y1 - y0) / h:.6f}"


def synth_vehicle(lb, shape):
    """Vehicle-like box under a lightbar the detector didn't cover."""
    w = (lb[2] - lb[0]) * 1.6
    cx = (lb[0] + lb[2]) / 2
    return (int(cx - w / 2), int(lb[1] - 0.1 * w), int(cx + w / 2), int(lb[1] + 0.85 * w))


def jitter(box):
    x0, y0, x1, y1 = box
    w, h = x1 - x0, y1 - y0
    s = random.uniform(0.9, 1.12)
    cx, cy = (x0 + x1) / 2 + random.uniform(-.06, .06) * w, (y0 + y1) / 2 + random.uniform(-.06, .06) * h
    return (int(cx - w * s / 2), int(cy - h * s / 2), int(cx + w * s / 2), int(cy + h * s / 2))


def main() -> int:
    src, out = Path(sys.argv[1]), Path(sys.argv[2])
    cfg = load_config(Path("config.yaml"))
    det = YoloDetector(replace(cfg.detector, device="CPU", conf_threshold=0.3))
    items = {"train": [], "val": []}  # (split, kind, crop_img, label_lines, name)
    stats = Counter()
    # clips with at least one lightbar: their empty frames may be a missed label, skip them
    lab_clips = {clip_of(frame_name(l)) for l in (src / "train" / "labels").glob("*.txt") if l.read_text().strip()}
    for p in sorted((src / "train" / "images").iterdir()):
        name = frame_name(p)
        clip = clip_of(name)
        split = "val" if clip.startswith(VAL_CLIPS) else "train"
        img = cv2.imread(str(p))
        H, W = img.shape[:2]
        labf = src / "train" / "labels" / (p.stem + ".txt")
        lbs = []
        for line in (labf.read_text().splitlines() if labf.exists() else []):
            if line.strip():
                _, cx, cy, w, h = map(float, line.split())
                lbs.append(((cx - w / 2) * W, (cy - h / 2) * H, (cx + w / 2) * W, (cy + h / 2) * H))
        if not lbs and (name.startswith("pos_") or clip in lab_clips):
            stats["skipped empty frames of lightbar clips"] += 1
            continue
        vboxes = [d.box for d in det(img)]
        covered = set()
        for vi, vb in enumerate(vboxes):
            crop = crop_box(vb, img.shape, cfg.lightbar)
            if crop is None or min(crop[2] - crop[0], crop[3] - crop[1]) < MIN_SIDE:
                continue
            fr = classify(lbs, crop, vb)
            if "cut" in fr:
                stats["dropped (ambiguous lightbar)"] += 1
                continue
            lines = [yolo_line(lb, crop) for lb, f in zip(lbs, fr) if f == "in"]
            covered |= {i for i, f in enumerate(fr) if f == "in"}
            kind = "pos" if lines else "neg"
            items[split].append((kind, img, crop, lines, f"{name}_v{vi}"))
            if kind == "pos" and split == "train":
                for j in range(JITTER):
                    jb = jitter(vb)
                    c2 = crop_box(jb, img.shape, cfg.lightbar)
                    f2 = classify(lbs, c2, jb) if c2 else []
                    if c2 and "cut" not in f2 and "in" in f2:
                        items[split].append(("posj", img, c2, [yolo_line(lb, c2) for lb, f in zip(lbs, f2) if f == "in"], f"{name}_v{vi}_j{j}"))
        for i, lb in enumerate(lbs):
            if i in covered:
                continue
            sv = synth_vehicle(lb, img.shape)
            crop = crop_box(sv, img.shape, cfg.lightbar)
            fr = classify(lbs, crop, sv) if crop else []
            if crop is None or "cut" in fr or "in" not in fr:
                continue
            items[split].append(("pos_synth", img, crop, [yolo_line(x, crop) for x, f in zip(lbs, fr) if f == "in"], f"{name}_s{i}"))

    for split, rows in items.items():
        pos = [r for r in rows if r[0] != "neg"]
        neg = [r for r in rows if r[0] == "neg"]
        keep = min(len(neg), int(NEG_RATIO * len(pos)))
        neg = random.sample(neg, keep)
        (out / split / "images").mkdir(parents=True, exist_ok=True)
        (out / split / "labels").mkdir(parents=True, exist_ok=True)
        for kind, img, (x0, y0, x1, y1), lines, n in pos + neg:
            cv2.imwrite(str(out / split / "images" / f"{n}.jpg"), img[y0:y1, x0:x1], [cv2.IMWRITE_JPEG_QUALITY, 95])
            (out / split / "labels" / f"{n}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
            stats[f"{split} {kind}"] += 1
    (out / "data.yaml").write_text("path: .\ntrain: train/images\nval: val/images\nnc: 1\nnames: ['lightbar']\n")
    for k, v in sorted(stats.items()):
        print(f"{k:32} {v}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
