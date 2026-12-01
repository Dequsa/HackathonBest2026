"""Download YAMNet (Google, AudioSet 521 classes) and convert it to OpenVINO IR in models/yamnet/.

    python scripts/export_yamnet.py

Uses the TFLite build, which OpenVINO reads directly (no TensorFlow install needed).
Input: 15600 mono float32 samples at 16 kHz (0.975 s), range -1..1. Output: [1, 521] scores.
"""

from __future__ import annotations

import argparse
import urllib.request
from pathlib import Path

import openvino as ov

TFLITE_URL = "https://storage.googleapis.com/mediapipe-models/audio_classifier/yamnet/float32/1/yamnet.tflite"
LABELS_URL = "https://raw.githubusercontent.com/tensorflow/models/master/research/audioset/yamnet/yamnet_class_map.csv"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=Path("models/yamnet"))
    p.add_argument("--fp32", action="store_true", help="keep FP32 weights (default compresses to FP16)")
    a = p.parse_args()

    a.out.mkdir(parents=True, exist_ok=True)
    tflite = a.out / "yamnet.tflite"
    labels = a.out / "yamnet_class_map.csv"
    for url, dest in ((TFLITE_URL, tflite), (LABELS_URL, labels)):
        if not dest.exists():
            print(f"downloading {url}")
            urllib.request.urlretrieve(url, dest)

    model = ov.convert_model(tflite)
    xml = a.out / "yamnet.xml"
    ov.save_model(model, xml, compress_to_fp16=not a.fp32)
    print(f"Saved {xml} (+ .bin) and {labels}. Input {model.input().get_partial_shape()}, "
          f"output {model.output().get_partial_shape()}.")


if __name__ == "__main__":
    main()
