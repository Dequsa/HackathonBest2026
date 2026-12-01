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
    max_missed_frames: int = 45
    coast_frames: int = 30  # confirmed tracks: report a missed track this long
    short_coast_frames: int = 6  # unconfirmed tracks (fewer than min_hits_to_coast matches)
    kalman: bool = True  # predict box motion; coast along the prediction instead of standing still
    min_hits_to_coast: int = 3  # matched detections before a track counts as confirmed
    reassoc_dist: float = 0.5  # 2nd pass: centre distance / box size to re-match (0 = off)
    kalman_pos_std: float = 0.05  # position noise as a fraction of box size
    kalman_vel_std: float = 0.00625  # velocity noise (per frame) as a fraction of box size
    # Hard cut in an edited video (src/scenecut.py): drop every track so the new shot starts
    # with fresh IDs instead of inheriting flash history / CLIP scores from the old one.
    cut_max_response: float = 0.0  # phase correlation below this = picture jumped (0 = off)
    cut_prev_min_response: float = 0.3  # ... and the frame pair before lined up at least this well
    cut_width: int = 160  # frames are compared at this width


@dataclass(frozen=True)
class FlashConfig:
    roof_band_frac: float = 0.15
    roof_extend_up_frac: float = 0.15
    roi_size: tuple[int, int] = (96, 32)
    blue_hue: tuple[int, int] = (100, 130)
    red_hue_low: tuple[int, int] = (0, 8)
    red_hue_high: tuple[int, int] = (172, 179)
    sat_min: int = 120
    val_min: int = 170
    blue_excess_min: int = 30
    blue_excess_val_min: int = 150
    blue_excess_contrast_min: int = 40
    blue_contrast_min: int = 0  # >0: saturated blue must also stand out (spot, not body paint)
    dilate_px: int = 2
    use_red: bool = False
    diff_lag_frames: int = 2
    diff_threshold: int = 40
    min_blob_area: int = 4
    window_s: float = 1.0
    min_samples: int = 8
    min_swing: float = 0.01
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
    # Reflection checks (0 = off):
    min_step_sharpness: float = 0.0  # lights switch abruptly; reflections drift (0-1)
    reflection_sync_corr: float = 0.0  # two vehicles flashing in sync at least this much...
    reflection_max_ratio: float = 0.5  # ...and one swings this much less: it's a reflection
    # Camera-shake and on/off contrast checks (0 = off):
    jitter_pad_frac: float = 0.0  # measure blue over a band grown by this share of the box
    max_off_ratio: float = 0.0  # 10th percentile of the series / 90th must be at most this
    alert_hold_s: float = 1.0
    lightbar_hold_s: float = 0.5
    # Screen areas to ignore, as (x0, y0, x1, y1) fractions of the frame, e.g. a channel
    # logo or a dashcam timestamp overlay that would otherwise look like lights.
    ignore_regions: tuple[tuple[float, float, float, float], ...] = ()
    exclusive_ownership: bool = True
    # While a siren is heard (audio can only lower the bar, never raise it):
    siren_min_cycles: float = 1.5    # replaces min_cycles -> earlier alert
    siren_enables_red: bool = True   # count red lights too (US red/blue, red-only fire trucks)
    siren_conf_bonus: float = 0.1    # added to the confidence of vehicles that already flash
    # Colour-blind brightness flicker over the whole vehicle box (blown-out lights)
    bright_check: bool = True
    bright_region: str = "roof"  # "box": whole vehicle, "roof": only the roof band (light bar area)
    bright_val_min: int = 240
    bright_sat_max: int = 80
    bright_min_swing: float = 0.004
    blue_confirm_min: float = 0.01
    box_size: tuple[int, int] = (64, 48)
    bright_spot_frac: float = 0.15
    bright_contrast_min: int = 40
    bright_max_scene_brightness: float = 100.0


@dataclass(frozen=True)
class OutputConfig:
    fps_overlay: bool = True
    draw_all_tracks: bool = False


@dataclass(frozen=True)
class AudioConfig:
    enabled: bool = True
    sample_rate: int = 16000   # decoded mono rate; sirens sit well below 8 kHz
    window_s: float = 0.975    # audio handed to each frame, ending at its timestamp (YAMNet input)


@dataclass(frozen=True)
class SirenConfig:
    enabled: bool = True
    model_xml: str = "models/yamnet/yamnet.xml"
    gva_model_xml: str = "models/yamnet/yamnet_gva.xml"  # DL Streamer gvaaudiodetect variant
    labels_csv: str = "models/yamnet/yamnet_class_map.csv"
    device: str = "CPU"
    # AudioSet display names whose scores count as "siren" (max over them).
    classes: tuple[str, ...] = ("Siren", "Police car (siren)", "Ambulance (siren)",
                                "Fire engine, fire truck (siren)", "Emergency vehicle")
    hop_s: float = 0.5           # run the classifier this often
    on_threshold: float = 0.25   # score at or above -> siren heard
    off_threshold: float = 0.12  # stays heard until the score drops below this ...
    hold_s: float = 2.0          # ... and hold_s has passed since the last score above on_threshold


@dataclass(frozen=True)
class ClassifierConfig:
    """Zero-shot CLIP 'is this an emergency-services vehicle?' classifier (scripts/export_clip.py)."""

    enabled: bool = False  # gate alerts on p_emergency (src/classify/decision.py)
    red_for_emergency: bool = True  # also accept red flashing when p_emergency >= high
    high: float = 0.5  # p >= high: emergency vehicle -> blue or red flashing alerts
    low: float = 0.2  # p < low: not an emergency vehicle -> no alert
    mid_min_flash_conf: float = 0.7  # low <= p < high: blue only, and flash confidence at least this
    mid_alerts: bool = False  # alert at all for low <= p < high (on real clips: mostly false alarms)
    unknown_alerts: bool = False  # alert for unclassified vehicles (too small) on blue flashing
    neighbour_gap: float = 0.5  # drop non-high alerts this close (x width) to a 'high' one (0 = off)
    interval_frames: int = 10  # re-classify a suspect track every N frames
    ema: float = 0.5  # weight of the newest p in the per-track running average
    suspect_swing_frac: float = 0.5  # classify a track once its light swing >= this * flash.min_swing
    show_scores: bool = True  # draw p_emergency next to classified vehicles
    hf_model: str = "openai/clip-vit-base-patch32"  # only used by the export script
    model_dir: str = "models/clip_b32"  # image_encoder.xml + text_embeds.npy + labels.json
    device: str = "CPU"
    crop_pad: float = 0.1  # grow the vehicle box by this fraction per side before cropping
    min_box_px: int = 24  # shorter box side below this -> too small to classify (None)
    emergency_prompts: tuple[str, ...] = (
        "a photo of an ambulance",
        "a photo of a police car",
        "a photo of a fire truck",
    )
    other_prompts: tuple[str, ...] = (
        "a photo of a car",
        "a photo of a bus",
        "a photo of a truck",
    )


@dataclass(frozen=True)
class DlsConfig:
    """DL Streamer runner (src/runners/dls.py). Detector model/device come from `detector`."""

    tracker: str = "kalman"          # kalman: our Kalman tracker in gvapython | gvatrack: DL Streamer's
    gvatrack_type: str = "short-term-imageless"
    convert: str = "auto"            # auto | vapostproc (iGPU) | videoconvert (CPU): to BGRx for gvapython
    encoder: str = "auto"            # auto | vah264enc | openh264enc | avenc_mpeg4
    bitrate_kbps: int = 8000         # software encoders only (vah264enc picks its own)
    pre_process_backend: str = ""    # gvadetect pre-process-backend; "" = DL Streamer default
    nireq: int = 2                   # parallel inference requests in gvadetect


@dataclass(frozen=True)
class Config:
    detector: DetectorConfig = field(default_factory=DetectorConfig)
    tracker: TrackerConfig = field(default_factory=TrackerConfig)
    flash: FlashConfig = field(default_factory=FlashConfig)
    output: OutputConfig = field(default_factory=OutputConfig)
    audio: AudioConfig = field(default_factory=AudioConfig)
    siren: SirenConfig = field(default_factory=SirenConfig)
    classifier: ClassifierConfig = field(default_factory=ClassifierConfig)
    dls: DlsConfig = field(default_factory=DlsConfig)


def _build(cls: type, raw: dict[str, Any] | None) -> Any:
    raw = raw or {}
    known = {f.name for f in fields(cls)}
    unknown = set(raw) - known
    if unknown:
        raise ValueError(f"Unknown keys for {cls.__name__}: {sorted(unknown)}")
    # YAML lists -> tuples (nested too) so the dataclasses stay hashable/immutable
    def freeze(v: Any) -> Any:
        return tuple(freeze(x) for x in v) if isinstance(v, list) else v

    return cls(**{k: freeze(v) for k, v in raw.items()})


def load_config(path: str | Path = "config.yaml") -> Config:
    raw = yaml.safe_load(Path(path).read_text()) or {}
    return Config(
        detector=_build(DetectorConfig, raw.get("detector")),
        tracker=_build(TrackerConfig, raw.get("tracker")),
        flash=_build(FlashConfig, raw.get("flash")),
        output=_build(OutputConfig, raw.get("output")),
        audio=_build(AudioConfig, raw.get("audio")),
        siren=_build(SirenConfig, raw.get("siren")),
        classifier=_build(ClassifierConfig, raw.get("classifier")),
        dls=_build(DlsConfig, raw.get("dls")),
    )
