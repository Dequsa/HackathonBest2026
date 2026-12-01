"""DL Streamer runner: device presets and per-stage overrides (gst-launch argv only, no GStreamer)."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.config import Config, load_config, with_overrides
from src.runners.dls import PRESETS, SW_ENCODER, device_overrides, pipeline_argv

CFG = Path("config.yaml")


def argv_for(overrides: dict, **kw: object) -> list[str]:
    cfg = with_overrides(load_config(CFG), overrides)
    kwarg = {"config": str(CFG), "jsonl": "out/a.jsonl", "fps": 30.0, "overrides": overrides}
    return pipeline_argv(cfg, cfg.dls.encoder if cfg.dls.encoder != "auto" else SW_ENCODER,
                         Path("a.mp4"), Path("out/a_annotated.mp4"), kwarg, **kw)


@pytest.mark.parametrize("preset", list(PRESETS))
def test_every_preset_builds_a_pipeline(preset: str) -> None:
    overrides, _ = device_overrides(preset)
    argv = argv_for(overrides)
    names = [a for a in argv if "=" not in a and a != "!"]
    assert names.index("gvadetect") < names.index("gvapython")  # callback sees the detections
    assert argv[-1].startswith("location=") and "_annotated.mp4" in argv[-1]


def test_split_preset_puts_stages_on_gpu_npu_cpu() -> None:
    overrides, decode = device_overrides("split")
    assert decode == "va"
    assert overrides["detector.device"] == "GPU" and overrides["classifier.device"] == "NPU"
    assert overrides["siren.device"] == "CPU" and overrides["dls.encoder"] == "vah264enc"
    argv = " ".join(argv_for(overrides))
    assert "device=GPU" in argv and "vah264enc" in argv and "decodebin3" in argv
    assert '\\"classifier.device\\": \\"NPU\\"' in argv  # the callback gets the same overrides


def test_flags_override_the_preset() -> None:
    overrides, decode = device_overrides("split", decode="cpu", clip="GPU", encoder="sw", tracker="ours")
    assert decode == "cpu" and overrides["classifier.device"] == "GPU"
    assert overrides["dls.encoder"] == SW_ENCODER and overrides["dls.tracker"] == "kalman"


def test_config_preset_changes_nothing() -> None:
    overrides, decode = device_overrides("config")
    assert overrides == {} and decode == "auto"


def test_overrides_change_only_the_named_keys() -> None:
    cfg = with_overrides(Config(), {"classifier.device": "NPU", "siren.device": "GPU"})
    assert cfg.classifier.device == "NPU" and cfg.siren.device == "GPU"
    assert cfg.detector == Config().detector  # untouched sections stay as they were


def test_queues_split_the_pipeline_into_threads() -> None:
    overrides, _ = device_overrides("split")
    with_q, without = argv_for(overrides), argv_for(overrides, queues=False)
    assert with_q.count("queue") >= 3 and "queue" not in without
    assert with_q.index("queue") < with_q.index("gvadetect")


def test_mp4_stays_playable_if_interrupted() -> None:
    assert "fragment-duration=1000" in argv_for({})
