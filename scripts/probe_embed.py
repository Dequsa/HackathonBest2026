"""Emergency-vehicle classifier: CLIP embeddings of every crop in a dataset folder.

    uv run python scripts/probe_embed.py --data datasets/train_desktop
    uv run python scripts/probe_embed.py --data datasets/vehicle_crops

Uses the run-time image encoder and preprocessing (src/classify/clip.py), so the classifier is
trained on exactly the numbers it sees in the pipeline. Row i of the outputs belongs to row i of
crops.csv:
  embeddings.npy  (N, 512) float32, raw CLIP image embeddings (not normalised)
  zeroshot.npy    (N,) today's zero-shot p_emergency of each crop (prompts in models/clip_b32)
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

from src.classify.clip import emergency_probability, preprocess  # noqa: E402
from src.config import load_config  # noqa: E402


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--config", type=Path, default=ROOT / "config.yaml")
    a = p.parse_args()
    cc = load_config(a.config).classifier
    d = Path(cc.model_dir)
    meta = json.loads((d / "labels.json").read_text())
    size = int(meta["input_size"])
    mean, std = np.array(meta["mean"], np.float32), np.array(meta["std"], np.float32)
    model = ov.Core().compile_model(str(d / "image_encoder.xml"), "CPU")
    request = ov.AsyncInferQueue(model, 4)  # a few requests in flight: ~3x faster on CPU

    with open(a.data / "crops.csv", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    emb = np.zeros((len(rows), 512), np.float32)

    def done(req: ov.InferRequest, i: int) -> None:
        emb[i] = req.get_output_tensor(0).data[0]

    request.set_callback(done)
    for i, r in enumerate(rows):
        crop = cv2.imread(str(a.data / r["file"]))
        request.start_async(preprocess(crop, size, mean, std), userdata=i)
        if (i + 1) % 1000 == 0:
            print(f"  {i + 1}/{len(rows)}", flush=True)
    request.wait_all()
    zs = emergency_probability(emb, np.load(d / "text_embeds.npy"), np.array(meta["emergency"], dtype=bool),
                               float(meta["logit_scale"])).astype(np.float32)
    np.save(a.data / "embeddings.npy", emb)
    np.save(a.data / "zeroshot.npy", zs)
    print(f"{len(rows)} crops -> embeddings.npy {emb.shape}, zeroshot.npy (share with p >= 0.5: {(zs >= 0.5).mean():.0%})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
