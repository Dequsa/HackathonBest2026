"""YAMNet sound classifier on OpenVINO, reduced to one number: how siren-like is this audio."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import openvino as ov

from src.config import SirenConfig


def load_class_names(labels_csv: str | Path) -> list[str]:
    """AudioSet display names in model output order (yamnet_class_map.csv: index,mid,display_name)."""
    with open(labels_csv, newline="", encoding="utf-8") as f:
        rows = list(csv.reader(f))
    return [r[2] for r in rows[1:]]


class SirenClassifier:
    """`clf(waveform)` -> siren score in 0..1 (max over the configured siren classes).

    `waveform` is mono float32 at 16 kHz in -1..1; it is zero-padded at the front or
    trimmed to the model's fixed input length, keeping the most recent samples.
    """

    def __init__(self, cfg: SirenConfig, core: ov.Core | None = None) -> None:
        core = core or ov.Core()
        model = core.read_model(cfg.model_xml)
        self.input_len = int(model.input().get_shape()[-1])
        self._compiled = core.compile_model(model, cfg.device)

        names = load_class_names(cfg.labels_csv)
        missing = [c for c in cfg.classes if c not in names]
        if missing:
            raise ValueError(f"siren.classes not in {cfg.labels_csv}: {missing}")
        self.class_idx = np.array([names.index(c) for c in cfg.classes])

    def scores(self, waveform: np.ndarray) -> np.ndarray:
        """All 521 class scores for the latest input_len samples."""
        x = np.asarray(waveform, dtype=np.float32)[-self.input_len:]
        if x.size < self.input_len:
            x = np.concatenate([np.zeros(self.input_len - x.size, np.float32), x])
        return np.asarray(self._compiled(x)[0]).reshape(-1)

    def __call__(self, waveform: np.ndarray) -> float:
        return float(self.scores(waveform)[self.class_idx].max())
