"""Lightbar detector on vehicle crops: OpenVINO async inference, meant for the NPU.

Cascade: the cheap roof-band colour check (CPU) marks suspicious tracks; only those
crops go to this model, at most once per `every_n_frames` per track. Requests run
asynchronously, so the NPU works while the CPU handles the next frame. Answers come
back as `LightbarHint`s one or more frames later and are fed to `analyze_frame`.
"""

from __future__ import annotations

import tempfile
import threading
from dataclasses import replace
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np
import openvino as ov

from src.config import LightbarConfig
from src.detect.yolo import letterbox
from src.flash import VehicleResult
from src.flash.color import Box
from src.flash.lightbar import LightbarHint, RelBox, crop_box, merge_hint


def preprocess(crop_bgr: np.ndarray, size: int) -> tuple[np.ndarray, float, tuple[int, int]]:
    img, scale, pad = letterbox(crop_bgr, size)
    blob = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).transpose(2, 0, 1)[None].astype(np.float32) / 255.0
    return blob, scale, pad


def decode_best(
    output: np.ndarray, scale: float, pad: tuple[int, int], crop_wh: tuple[int, int], conf: float
) -> tuple[RelBox | None, float]:
    """Best lightbar in a [1, 4+nc, N] YOLO head -> (box relative to the crop, score)."""
    preds = output[0].T
    scores = preds[:, 4:].max(axis=1)
    i = int(scores.argmax())
    score = float(scores[i])
    if score < conf:
        return None, score
    cx, cy, w, h = preds[i, :4]
    cw, ch = crop_wh
    x0 = (cx - w / 2 - pad[0]) / scale / cw
    y0 = (cy - h / 2 - pad[1]) / scale / ch
    x1 = (cx + w / 2 - pad[0]) / scale / cw
    y1 = (cy + h / 2 - pad[1]) / scale / ch
    rel = tuple(float(np.clip(v, 0.0, 1.0)) for v in (x0, y0, x1, y1))
    return rel, score  # type: ignore[return-value]


def _writable_cache(path: str) -> str | None:
    """The compiled-model cache dir, or a temp dir when it can't be created (the Docker image
    runs as a user without write access to /app/models), or None: caching is only a speed-up."""
    if not path:
        return None
    for d in (Path(path), Path(tempfile.gettempdir()) / "ov_cache_lightbar"):
        try:
            d.mkdir(parents=True, exist_ok=True)
            probe = d / ".write_test"
            probe.touch()
            probe.unlink()
            return str(d)
        except OSError:
            continue
    return None


class LightbarStage:
    """Schedules crops of suspicious tracks onto an async infer queue and collects hints."""

    def __init__(self, cfg: LightbarConfig, core: ov.Core | None = None) -> None:
        self.cfg = cfg
        core = core or ov.Core()
        cache = _writable_cache(cfg.cache_dir)
        if cache:
            core.set_property({"CACHE_DIR": cache})
        model = core.read_model(cfg.model_xml)
        model.reshape([1, 3, cfg.input_size, cfg.input_size])  # static shape for the NPU
        compiled = core.compile_model(model, cfg.device, {"PERFORMANCE_HINT": "LATENCY"})
        self._queue = ov.AsyncInferQueue(compiled, max(1, cfg.jobs))
        self._queue.set_callback(self._on_done)
        self._lock = threading.Lock()
        self._hints: dict[int, LightbarHint] = {}
        self._last_submit: dict[int, int] = {}
        self.submitted = 0
        self.skipped_busy = 0

    def _on_done(self, request: ov.InferRequest, userdata: tuple[int, int, float, tuple[int, int], tuple[int, int]]) -> None:
        tid, frame_idx, scale, pad, crop_wh = userdata
        out = request.get_output_tensor(0).data
        rel, score = decode_best(out, scale, pad, crop_wh, self.cfg.conf_threshold)
        new = LightbarHint(rel, score if rel is not None else 0.0, frame_idx, misses=int(rel is None))
        with self._lock:
            self._hints[tid] = merge_hint(self._hints.get(tid), new)

    def hints(self) -> dict[int, LightbarHint]:
        """Snapshot of the latest answers (non-blocking)."""
        with self._lock:
            return dict(self._hints)

    def submit(self, frame: np.ndarray, tracks: Iterable[VehicleResult], frame_idx: int) -> None:
        """Send crops of suspicious tracks that are due. Never blocks: busy -> skip."""
        for v in tracks:
            if v.light_swing < self.cfg.candidate_min_swing and not v.active:
                continue
            last = self._last_submit.get(v.track_id)
            if last is not None and frame_idx - last < self.cfg.every_n_frames:
                continue
            if not self._queue.is_ready():
                self.skipped_busy += 1
                return
            crop = crop_box(v.box, frame.shape, self.cfg)
            if crop is None:
                continue
            x0, y0, x1, y1 = crop
            blob, scale, pad = preprocess(frame[y0:y1, x0:x1], self.cfg.input_size)
            self._queue.start_async(blob, (v.track_id, frame_idx, scale, pad, (x1 - x0, y1 - y0)))
            self._last_submit[v.track_id] = frame_idx
            self.submitted += 1

    def prune(self, live_ids: Iterable[int]) -> None:
        live = set(live_ids)
        with self._lock:
            for tid in [t for t in self._hints if t not in live]:
                del self._hints[tid]
        for tid in [t for t in self._last_submit if t not in live]:
            del self._last_submit[tid]

    def close(self) -> None:
        self._queue.wait_all()


def crop_for(box: Box, frame: np.ndarray, cfg: LightbarConfig) -> np.ndarray | None:
    """The exact crop the model sees at run time (used by the dataset extractor)."""
    c = crop_box(box, frame.shape, cfg)
    if c is None:
        return None
    return frame[c[1] : c[3], c[0] : c[2]]


def open_lightbar_stage(cfg: LightbarConfig, core: ov.Core | None = None) -> tuple[LightbarStage | None, str]:
    """The stage if lightbar.enabled and the model exists, else None; plus a status line.
    A missing device (no NPU on macOS / this laptop) falls back to CPU instead of failing."""
    if not cfg.enabled:
        return None, "lightbar model: off"
    if not Path(cfg.model_xml).exists():
        return None, f"lightbar model: not found ({cfg.model_xml}), running without it"
    core = core or ov.Core()
    device = cfg.device
    if device.split(":")[0] not in ("AUTO", "HETERO", "MULTI") and device not in core.available_devices:
        device = "CPU"
    note = "" if device == cfg.device else f" ({cfg.device} not available)"
    try:
        stage = LightbarStage(replace(cfg, device=device), core)
    except Exception as e:  # NPU driver / compile trouble must not take the pipeline down
        if device == "CPU":
            return None, f"lightbar model: failed to load ({e}), running without it"
        note = f" ({device} failed: {str(e).splitlines()[0][:120]})"
        device = "CPU"
        try:
            stage = LightbarStage(replace(cfg, device=device), core)
        except Exception as e2:
            return None, f"lightbar model: failed to load ({e2}), running without it"
    return stage, f"lightbar model on {device}{note}: {cfg.model_xml}"
