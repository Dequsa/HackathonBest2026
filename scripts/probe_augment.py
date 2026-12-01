"""Emergency-vehicle classifier: dashcam-style copies of the labelled training crops.

    uv run python scripts/probe_augment.py --data datasets/train_desktop --copies 2
    uv run python scripts/probe_train.py   --data datasets/train_desktop --augment

The training videos are mostly close-up, sharp and in daylight; dashcam crops are often small
(far away), blurred, dark and heavily compressed. Each labelled crop gets --copies random
variants with 1-3 of:
  far    shrink to 20-70 px, then enlarge back to 224 (what CLIP sees for a distant vehicle)
  blur   Gaussian or sideways motion blur
  night  darker (gamma) with sensor noise
  jpeg   strong compression (quality 15-45)
Their embeddings (same encoder and preprocessing as run time) go to aug_embeddings.npy, with the
source crop of each row in aug_source.npy. probe_train.py --augment trains on them too, but only
for the training videos: the held-out video is always scored on its original crops.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import openvino as ov

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.classify.clip import preprocess  # noqa: E402
from src.config import load_config  # noqa: E402

OPS = ("far", "blur", "night", "jpeg")


def augment(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    ops = set(rng.choice(OPS, size=int(rng.integers(1, 4)), replace=False))
    size = img.shape[0]
    if "far" in ops:
        s = int(rng.integers(20, 71))
        img = cv2.resize(cv2.resize(img, (s, s), interpolation=cv2.INTER_AREA), (size, size),
                         interpolation=cv2.INTER_CUBIC)
    if "blur" in ops:
        if rng.random() < 0.5:
            k = int(rng.choice([3, 5, 7]))
            img = cv2.GaussianBlur(img, (k, k), 0)
        else:
            n = int(rng.integers(5, 16))
            kernel = np.zeros((n, n), np.float32)
            kernel[n // 2, :] = 1.0 / n
            img = cv2.filter2D(img, -1, kernel)
    if "night" in ops:
        x = (img.astype(np.float32) / 255.0) ** rng.uniform(1.6, 2.8) * rng.uniform(0.6, 0.9)
        x += rng.normal(0, rng.uniform(3, 10) / 255.0, x.shape)
        img = np.clip(x * 255.0, 0, 255).astype(np.uint8)
    if "jpeg" in ops:
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(15, 46))])
        img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    return img


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--copies", type=int, default=2)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--config", type=Path, default=ROOT / "config.yaml")
    p.add_argument("--save-examples", type=int, default=24, help="write a sheet of this many examples")
    a = p.parse_args()
    cc = load_config(a.config).classifier
    d = Path(cc.model_dir)
    meta = json.loads((d / "labels.json").read_text())
    size = int(meta["input_size"])
    mean, std = np.array(meta["mean"], np.float32), np.array(meta["std"], np.float32)
    model = ov.Core().compile_model(str(d / "image_encoder.xml"), "CPU")
    queue = ov.AsyncInferQueue(model, 4)

    with open(a.data / "crops.csv", newline="", encoding="utf-8") as f:
        files = [r["file"] for r in csv.DictReader(f)]
    with open(a.data / "labels.csv", newline="", encoding="utf-8") as f:
        labelled = sorted(int(r["crop"]) for r in csv.DictReader(f) if r["label"] in ("emergency", "not"))
    src = np.repeat(np.array(labelled), a.copies)
    emb = np.zeros((len(src), 512), np.float32)

    def done(req: ov.InferRequest, i: int) -> None:
        emb[i] = req.get_output_tensor(0).data[0]

    queue.set_callback(done)
    rng = np.random.default_rng(a.seed)
    examples = []
    for j, i in enumerate(src):
        img = augment(cv2.imread(str(a.data / files[i])), rng)
        if len(examples) < a.save_examples and j % a.copies == 0 and rng.random() < 0.05:
            examples.append(np.hstack([cv2.resize(cv2.imread(str(a.data / files[i])), (112, 112)),
                                       cv2.resize(img, (112, 112))]))
        queue.start_async(preprocess(img, size, mean, std), userdata=j)
        if (j + 1) % 2000 == 0:
            print(f"  {j + 1}/{len(src)}", flush=True)
    queue.wait_all()
    np.save(a.data / "aug_embeddings.npy", emb)
    np.save(a.data / "aug_source.npy", src)
    if examples:
        while len(examples) % 4:
            examples.append(np.zeros_like(examples[0]))
        sheet = np.vstack([np.hstack(examples[k:k + 4]) for k in range(0, len(examples), 4)])
        cv2.imwrite(str(a.data / "sheets" / "augment_examples.jpg"), sheet)
    print(f"{len(src)} dashcam-style copies of {len(labelled)} labelled crops -> aug_embeddings.npy")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
