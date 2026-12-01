"""Typed loader for config.yaml."""

from __future__ import annotations

from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class DetectorConfig:
    model_xml: str = "models/yolo11n_int8_openvino_model/yolo11n.xml"
    device: str = "CPU"
    input_size: int = 640
    conf_threshold: float = 0.35
    nms_iou: float = 0.5
    class_ids: tuple[int, ...] = (2, 5, 7)
    inference_interval: int = 1


@dataclass(frozen=True)
class TrackerConfig:
    iou_match: float = 0.3
    max_missed_frames: int = 15
    coast_frames: int = 6


@dataclass(frozen=True)
class FlashConfig:
    roof_band_frac: float = 0.35
    roof_extend_up_frac: float = 0.15
    roi_size: tuple[int, int] = (96, 32)
    blue_hue: tuple[int, int] = (100, 130)
    red_hue_low: tuple[int, int] = (0, 8)
    red_hue_high: tuple[int, int] = (172, 179)
    sat_min: int = 120
    val_min: int = 170
    dilate_px: int = 2
    use_red: bool = False
    diff_lag_frames: int = 2
    diff_threshold: int = 40
    min_blob_area: int = 4
    window_s: float = 1.0
    min_samples: int = 8
    min_swing: float = 0.04
    min_cycles: int = 2
    min_hz: float = 1.0
    max_hz: float = 6.0
    hysteresis_on: float = 0.6
    hysteresis_off: float = 0.4
    swing_saturation: float = 2.0
    antiphase_corr: float = -0.3
    antiphase_bonus: float = 0.15
    hazard_sync_corr: float = 0.7
    hazard_sync_penalty: float = 0.3
    min_confidence: float = 0.5
    alert_hold_s: float = 1.0
    lightbar_hold_s: float = 0.5


@dataclass(frozen=True)
class LightbarConfig:
    """Optional second model: lightbar detector on vehicle crops (meant for the NPU)."""

    enabled: bool = False
    model_xml: str = "models/lightbar_int8_openvino_model/lightbar.xml"
    device: str = "NPU"
    input_size: int = 224          # static square input; NPU needs fixed shapes
    conf_threshold: float = 0.3
    nms_iou: float = 0.5
    cache_dir: str = "models/ov_cache"  # compiled-blob cache, makes NPU start-up fast after the first run
    jobs: int = 2                  # parallel async requests; a crop is skipped if all are busy

    # Crop = vehicle box, extended upwards (lightbar may stick out above a tight box)
    crop_extend_up_frac: float = 0.2
    crop_margin_frac: float = 0.05

    # Scheduling: only suspicious tracks, at most once per N frames each
    candidate_min_swing: float = 0.02  # roof-band light swing that makes a track a candidate
    every_n_frames: int = 5
    hint_ttl_s: float = 1.0        # forget a model answer after this long

    # Evidence fusion with the temporal flash decision
    fast_min_score: float = 0.6    # lightbar this sure -> fewer flash cycles needed
    fast_min_cycles: int = 1
    fusion_weight: float = 0.3     # confidence = max(flash, (1-w)*flash + w*lightbar score)
    no_lightbar_penalty: float = 0.0  # subtracted when the model repeatedly sees no lightbar (0 = assist only)
    min_checks_for_penalty: int = 2


@dataclass(frozen=True)
class OutputConfig:
    fps_overlay: bool = True
    draw_all_tracks: bool = False


@dataclass(frozen=True)
class Config:
    detector: DetectorConfig = field(default_factory=DetectorConfig)
    tracker: TrackerConfig = field(default_factory=TrackerConfig)
    flash: FlashConfig = field(default_factory=FlashConfig)
    lightbar: LightbarConfig = field(default_factory=LightbarConfig)
    output: OutputConfig = field(default_factory=OutputConfig)


def _build(cls: type, raw: dict[str, Any] | None) -> Any:
    raw = raw or {}
    known = {f.name for f in fields(cls)}
    unknown = set(raw) - known
    if unknown:
        raise ValueError(f"Unknown keys for {cls.__name__}: {sorted(unknown)}")
    # YAML lists -> tuples so the dataclasses stay hashable/immutable
    return cls(**{k: tuple(v) if isinstance(v, list) else v for k, v in raw.items()})


def load_config(path: str | Path = "config.yaml") -> Config:
    raw = yaml.safe_load(Path(path).read_text()) or {}
    return Config(
        detector=_build(DetectorConfig, raw.get("detector")),
        tracker=_build(TrackerConfig, raw.get("tracker")),
        flash=_build(FlashConfig, raw.get("flash")),
        lightbar=_build(LightbarConfig, raw.get("lightbar")),
        output=_build(OutputConfig, raw.get("output")),
    )
