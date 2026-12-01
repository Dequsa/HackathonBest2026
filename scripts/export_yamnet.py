"""Download YAMNet (Google, AudioSet 521 classes) and convert it to OpenVINO IR in models/yamnet/.

    python scripts/export_yamnet.py

Uses the TFLite build, which OpenVINO reads directly (no TensorFlow install needed).
  yamnet.xml      input: 15600 mono float32 samples at 16 kHz (0.975 s), range -1..1 (dev runner)
  yamnet_gva.xml  input: [1, 1, 1, 16000] for DL Streamer's gvaaudiodetect (DL Streamer runner)
Output of both: [1, 521] AudioSet scores.

gvaaudiodetect hands the model each 1 s window standardised to zero mean / unit variance (the
preprocessing Intel's AclNet expects). YAMNet expects real amplitudes, so the gva model takes the
last 15600 samples and multiplies them by --gva-level, a typical dashcam audio RMS. Measured on
our clips: 0.15 reproduces YAMNet's siren scores on raw audio within ~0.1.
"""

from __future__ import annotations

import argparse
import urllib.request
from pathlib import Path

import numpy as np
import openvino as ov
import openvino.opset13 as ops

TFLITE_URL = "https://storage.googleapis.com/mediapipe-models/audio_classifier/yamnet/float32/1/yamnet.tflite"
LABELS_URL = "https://raw.githubusercontent.com/tensorflow/models/master/research/audioset/yamnet/yamnet_class_map.csv"


def gva_wrapper(model: ov.Model, level: float) -> ov.Model:
    """[1,1,1,16000] standardised window -> last 15600 samples x level -> YAMNet."""
    old = model.get_parameters()[0]
    n_in = 16000
    n_yamnet = int(old.get_partial_shape()[-1].get_length())
    p = ops.parameter([1, 1, 1, n_in], ov.Type.f32, name="input")
    x = ops.reshape(p, ops.constant(np.array([n_in], np.int64)), False)
    x = ops.slice(x, ops.constant(np.array([n_in - n_yamnet], np.int64)),
                  ops.constant(np.array([n_in], np.int64)), ops.constant(np.array([1], np.int64)))
    x = ops.multiply(x, ops.constant(np.array(level, np.float32)))
    for target in list(old.output(0).get_target_inputs()):
        target.replace_source_output(x.output(0))
    wrapped = ov.Model(model.get_results(), [p], "yamnet_gva")
    wrapped.output(0).get_tensor().set_names({"output"})  # layer name used in the model-proc
    return wrapped


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=Path("models/yamnet"))
    p.add_argument("--fp32", action="store_true", help="keep FP32 weights (default compresses to FP16)")
    p.add_argument("--gva-level", type=float, default=0.15,
                   help="RMS the standardised gvaaudiodetect window is scaled back to")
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
    gva_xml = a.out / "yamnet_gva.xml"
    ov.save_model(gva_wrapper(ov.convert_model(tflite), a.gva_level), gva_xml, compress_to_fp16=not a.fp32)
    print(f"Saved {xml}, {gva_xml} (+ .bin) and {labels}. Input {model.input().get_partial_shape()}, "
          f"output {model.output().get_partial_shape()}.")


if __name__ == "__main__":
    main()
