"""OpenVINO YOLO (Ultralytics export) vehicle detector for the dev runner."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
import openvino as ov

from src.config import DetectorConfig
from src.flash.color import Box


@dataclass(frozen=True)
class Detection:
    box: Box  # original-frame pixels
    score: float
    class_id: int


def letterbox(frame: np.ndarray, size: int) -> tuple[np.ndarray, float, tuple[int, int]]:
    """Resize keeping aspect ratio and pad to size x size. Returns (img, scale, (pad_x, pad_y))."""
    h, w = frame.shape[:2]
    scale = size / max(h, w)
    nw, nh = int(round(w * scale)), int(round(h * scale))
    resized = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_LINEAR)
    pad_x, pad_y = (size - nw) // 2, (size - nh) // 2
    out = np.full((size, size, 3), 114, dtype=np.uint8)
    out[pad_y : pad_y + nh, pad_x : pad_x + nw] = resized
    return out, scale, (pad_x, pad_y)


def decode(
    output: np.ndarray,
    scale: float,
    pad: tuple[int, int],
    frame_shape: tuple[int, ...],
    cfg: DetectorConfig,
) -> list[Detection]:
    """Decode a [1, 4+nc, N] YOLOv8/11 head into frame-pixel detections with NMS."""
    preds = output[0].T  # (N, 4+nc)
    class_scores = preds[:, 4:]
    class_ids = class_scores.argmax(axis=1)
    scores = class_scores[np.arange(len(preds)), class_ids]
    keep = (scores >= cfg.conf_threshold) & np.isin(class_ids, cfg.class_ids)
    if not keep.any():
        return []
    preds, scores, class_ids = preds[keep], scores[keep], class_ids[keep]

    cx, cy, w, h = preds[:, 0], preds[:, 1], preds[:, 2], preds[:, 3]
    x0 = (cx - w / 2 - pad[0]) / scale
    y0 = (cy - h / 2 - pad[1]) / scale
    bw, bh = w / scale, h / scale

    idx = cv2.dnn.NMSBoxes(
        np.stack([x0, y0, bw, bh], axis=1).tolist(), scores.tolist(), cfg.conf_threshold, cfg.nms_iou
    )
    fh, fw = frame_shape[:2]
    dets: list[Detection] = []
    for i in np.array(idx).flatten():
        bx0 = int(np.clip(x0[i], 0, fw - 1))
        by0 = int(np.clip(y0[i], 0, fh - 1))
        bx1 = int(np.clip(x0[i] + bw[i], 0, fw - 1))
        by1 = int(np.clip(y0[i] + bh[i], 0, fh - 1))
        dets.append(Detection((bx0, by0, bx1, by1), float(scores[i]), int(class_ids[i])))
    return dets


class YoloDetector:
    def __init__(self, cfg: DetectorConfig) -> None:
        self.cfg = cfg
        core = ov.Core()
        self.model = core.compile_model(cfg.model_xml, cfg.device)

    def __call__(self, frame: np.ndarray) -> list[Detection]:
        img, scale, pad = letterbox(frame, self.cfg.input_size)
        blob = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).transpose(2, 0, 1)[None].astype(np.float32) / 255.0
        out = self.model(blob)[0]
        return decode(out, scale, pad, frame.shape, self.cfg)
