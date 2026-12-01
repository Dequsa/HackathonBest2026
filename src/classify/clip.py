"""Zero-shot "is this an emergency-services vehicle?" classifier on vehicle crops (CLIP + OpenVINO).

Only the CLIP image encoder runs here; prompt embeddings were pre-computed by
scripts/export_clip.py. Output per vehicle: p_emergency in [0, 1], or None when the box is too
small to judge. It says nothing about whether the lights are on; the flash logic does that.
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import openvino as ov

from src.config import ClassifierConfig
from src.flash.color import Box


def square_crop(frame: np.ndarray, box: Box, pad: float) -> np.ndarray:
    """The vehicle box grown by `pad` per side, letterboxed to a square with neutral grey.

    Only pixels near the box are used: filling the square with real image would pull a
    neighbouring vehicle (e.g. the ambulance next to an ordinary car) into the car's crop.
    """
    x0, y0, x1, y1 = box
    px, py = int(round((x1 - x0) * pad)), int(round((y1 - y0) * pad))
    fh, fw = frame.shape[:2]
    ax0, ay0, ax1, ay1 = max(x0 - px, 0), max(y0 - py, 0), min(x1 + px, fw), min(y1 + py, fh)
    crop = frame[ay0:max(ay1, ay0 + 1), ax0:max(ax1, ax0 + 1)]
    h, w = crop.shape[:2]
    s = max(h, w)
    out = np.full((s, s, 3), 114, dtype=frame.dtype)
    oy, ox = (s - h) // 2, (s - w) // 2
    out[oy : oy + h, ox : ox + w] = crop
    return out


def preprocess(crop_bgr: np.ndarray, size: int, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    """BGR square crop -> CLIP input [1, 3, size, size] (RGB, bicubic, 0-1, mean/std normalised)."""
    rgb = cv2.cvtColor(cv2.resize(crop_bgr, (size, size), interpolation=cv2.INTER_CUBIC), cv2.COLOR_BGR2RGB)
    x = (rgb.astype(np.float32) / 255.0 - mean) / std
    return x.transpose(2, 0, 1)[None]


def emergency_probability(
    image_embeds: np.ndarray, text_embeds: np.ndarray, is_emergency: np.ndarray, logit_scale: float
) -> np.ndarray:
    """(N, D) image embeddings -> (N,) probability mass on the emergency prompts."""
    img = image_embeds / np.linalg.norm(image_embeds, axis=1, keepdims=True)
    logits = logit_scale * img @ text_embeds.T
    logits -= logits.max(axis=1, keepdims=True)
    probs = np.exp(logits)
    probs /= probs.sum(axis=1, keepdims=True)
    return probs[:, is_emergency].sum(axis=1)


class EmergencyClassifier:
    def __init__(self, cfg: ClassifierConfig) -> None:
        d = Path(cfg.model_dir)
        meta = json.loads((d / "labels.json").read_text())
        self.cfg = cfg
        self.size = int(meta["input_size"])
        self.mean = np.array(meta["mean"], dtype=np.float32)
        self.std = np.array(meta["std"], dtype=np.float32)
        self.logit_scale = float(meta["logit_scale"])
        self.is_emergency = np.array(meta["emergency"], dtype=bool)
        self.text = np.load(d / "text_embeds.npy")
        self.model = ov.Core().compile_model(str(d / "image_encoder.xml"), cfg.device)

    def embed(self, frame: np.ndarray, box: Box) -> np.ndarray:
        crop = square_crop(frame, box, self.cfg.crop_pad)
        return self.model(preprocess(crop, self.size, self.mean, self.std))[0]

    def __call__(self, frame: np.ndarray, boxes: list[Box]) -> list[float | None]:
        out: list[float | None] = []
        for b in boxes:
            if min(b[2] - b[0], b[3] - b[1]) < self.cfg.min_box_px:
                out.append(None)
                continue
            p = emergency_probability(self.embed(frame, b), self.text, self.is_emergency, self.logit_scale)
            out.append(float(p[0]))
        return out
