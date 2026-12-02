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
        self._reqs: list[ov.InferRequest] = []  # request pool for submit()
        self._busy: set[ov.InferRequest] = set()
        # Optional trained probe (CLIP_trained branch, scripts/probe_train.py) on the same embedding:
        # p = sigmoid(w . e/|e| + b). Not used for the alert itself, only as a second opinion when
        # two alerts sit side by side (classifier.neighbour_probe). Free: no extra inference.
        self.probe: tuple[np.ndarray, float] | None = None
        if cfg.neighbour_probe:
            z = np.load(cfg.neighbour_probe)
            self.probe = (z["w"].astype(np.float32), float(z["b"]))
        self.last_probe: list[float | None] = []  # probe p for the boxes of the last call / collect

    def _probe_p(self, emb: np.ndarray) -> float | None:
        if self.probe is None:
            return None
        w, b = self.probe
        e = emb / np.linalg.norm(emb, axis=1, keepdims=True)
        return float((1.0 / (1.0 + np.exp(-(e @ w + b))))[0])

    def embed(self, frame: np.ndarray, box: Box) -> np.ndarray:
        crop = square_crop(frame, box, self.cfg.crop_pad)
        return self.model(preprocess(crop, self.size, self.mean, self.std))[0]

    # --- asynchronous use (classifier.async_clip): the NPU/GPU runs while the CPU goes on ---
    def submit(self, frame: np.ndarray, boxes: list[Box]) -> list:
        """Start CLIP on each box without waiting. Returns a job for ready() / collect()."""
        job = []
        free = [r for r in self._reqs if r not in self._busy]
        for b in boxes:
            if min(b[2] - b[0], b[3] - b[1]) < self.cfg.min_box_px:
                job.append(None)
                continue
            req = free.pop() if free else self.model.create_infer_request()
            if req not in self._reqs:
                self._reqs.append(req)
            self._busy.add(req)
            x = preprocess(square_crop(frame, b, self.cfg.crop_pad), self.size, self.mean, self.std)
            req.start_async({0: x})
            job.append(req)
        return job

    @staticmethod
    def ready(job: list) -> bool:
        return all(r is None or r.wait_for(0) for r in job)

    def collect(self, job: list) -> list[float | None]:
        out: list[float | None] = []
        self.last_probe = []
        for r in job:
            if r is None:
                out.append(None)
                self.last_probe.append(None)
                continue
            r.wait()
            emb = r.get_output_tensor(0).data.copy()
            self._busy.discard(r)
            self.last_probe.append(self._probe_p(emb))
            p = emergency_probability(emb, self.text, self.is_emergency, self.logit_scale)
            out.append(float(p[0]))
        return out

    def __call__(self, frame: np.ndarray, boxes: list[Box]) -> list[float | None]:
        out: list[float | None] = []
        self.last_probe = []
        for b in boxes:
            if min(b[2] - b[0], b[3] - b[1]) < self.cfg.min_box_px:
                out.append(None)
                self.last_probe.append(None)
                continue
            emb = self.embed(frame, b)
            p = emergency_probability(emb, self.text, self.is_emergency, self.logit_scale)
            out.append(float(p[0]))
            self.last_probe.append(self._probe_p(emb))
        return out
