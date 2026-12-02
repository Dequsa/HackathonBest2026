"""DL Streamer runner: device presets and per-stage overrides (pipeline string only, no GStreamer)."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.config import Config
from src.runners.dls import PRESETS, build_pipeline
from src.runners.gva_callback import _apply_overrides

CFG = Path("config.yaml")


@pytest.mark.parametrize("preset", list(PRESETS))
def test_every_preset_builds_a_pipeline(preset: str) -> None:
    decode, det, clip, siren, enc = PRESETS[preset]
    p = build_pipeline(Path("a.mp4"), Path("out"), CFG, 30.0, "ours", False, det, decode, clip, siren, enc)
    assert p.startswith("filesrc") and "gvadetect" in p and "gvapython" in p and "_annotated.mp4" in p.split("filesink")[-1]
    assert p.index("gvadetect") < p.index("gvapython")  # callback sees the detections


def test_split_preset_puts_stages_on_gpu_npu_cpu() -> None:
    p = build_pipeline(Path("a.mp4"), Path("out"), CFG, 30.0, "ours", False, *PRESETS["split"][1:2],
                       "va", "NPU", "CPU", "vah264enc")
    assert "decodebin3" in p and "device=GPU" in p and "vah264enc" in p  # va decode goes through decodebin3
    assert '"classifier.device": "NPU"' in p and '"siren.device": "CPU"' in p


def test_callback_overrides_change_model_devices() -> None:
    cfg = _apply_overrides(Config(), {"classifier.device": "NPU", "siren.device": "GPU"})
    assert cfg.classifier.device == "NPU" and cfg.siren.device == "GPU"
    assert cfg.detector == Config().detector  # untouched sections stay as they were


def test_queues_split_the_pipeline_into_threads() -> None:
    args = (Path("a.mp4"), Path("out"), CFG, 30.0, "ours", False, "GPU", "va", "NPU", "CPU", "vah264enc", 0, "")
    with_q = build_pipeline(*args, queues=True).split(" ! ")
    without = build_pipeline(*args, queues=False).split(" ! ")
    assert with_q.count("queue") == 3 and "queue" not in without
    assert with_q.index("queue") < with_q.index(next(e for e in with_q if e.startswith("gvadetect")))


def test_presets_put_the_lightbar_model_on_a_device() -> None:
    from src.runners.dls import LIGHTBAR_PRESET

    assert LIGHTBAR_PRESET == {"split": "NPU", "gpu": "GPU", "cpu": "CPU", "config": None}
    p = build_pipeline(Path("a.mp4"), Path("out"), CFG, 30.0, lightbar_device="NPU")
    assert '"lightbar.device": "NPU"' in p
    assert "lightbar.device" not in build_pipeline(Path("a.mp4"), Path("out"), CFG, 30.0)
