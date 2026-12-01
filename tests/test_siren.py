"""Siren fusion: hysteresis tracker, how a heard siren changes the flash decision, and YAMNet itself."""

from __future__ import annotations

import shutil
import wave
from pathlib import Path

import numpy as np
import pytest

from src.audio import SirenState, update_siren
from src.config import Config, FlashConfig, SirenConfig
from src.flash import FlashState, analyze_frame
from tests.test_flash import CAR, FPS, blink, make_frame

RED = (0, 0, 255)  # BGR
SR = 16000


# --- siren tracker ---------------------------------------------------------------

def feed(scores: list[float], cfg: SirenConfig, hop: float = 0.5) -> list[bool]:
    st = SirenState()
    return [update_siren(st, s, i * hop, cfg) for i, s in enumerate(scores)]


def test_tracker_turns_on_at_threshold_and_holds_through_dips() -> None:
    cfg = SirenConfig(on_threshold=0.25, off_threshold=0.12, hold_s=2.0)
    heard = feed([0.0, 0.3, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05], cfg)
    #             t=0   0.5  1.0   1.5   2.0   2.5   3.0   3.5
    assert heard == [False, True, True, True, True, True, False, False]  # off once > 2 s after 0.5 s


def test_tracker_stays_on_between_thresholds() -> None:
    cfg = SirenConfig(on_threshold=0.25, off_threshold=0.12, hold_s=0.0)
    assert feed([0.3, 0.2, 0.15, 0.1], cfg) == [True, True, True, False]


def test_tracker_ignores_weak_scores() -> None:
    assert not any(feed([0.2, 0.2, 0.2], SirenConfig(on_threshold=0.25)))


# --- fusion with the flash logic -----------------------------------------------------

def red_blink(hz: float, seconds: float) -> list[np.ndarray]:
    period = FPS / hz
    frames = []
    for i in range(int(seconds * FPS)):
        f = make_frame(False)
        if (i % period) < period / 2:
            f[CAR[1] + 5:CAR[1] + 20, CAR[0] + 30:CAR[2] - 30] = RED
        frames.append(f)
    return frames


def run(frames: list[np.ndarray], cfg: FlashConfig, siren: bool) -> list:
    state = FlashState()
    return [analyze_frame(f, [CAR], [1], state, FPS, cfg, siren=siren) for f in frames]


def first_alert(results: list) -> int | None:
    return next((i for i, r in enumerate(results) if r.emergency_active), None)


def test_red_only_flashing_needs_a_siren() -> None:
    cfg = FlashConfig(use_red=False)
    assert first_alert(run(red_blink(3, 2), cfg, siren=False)) is None
    assert first_alert(run(red_blink(3, 2), cfg, siren=True)) is not None


def test_siren_alerts_earlier_on_blue() -> None:
    cfg = FlashConfig()
    without = first_alert(run(blink(hz=2, seconds=3), cfg, siren=False))
    with_siren = first_alert(run(blink(hz=2, seconds=3), cfg, siren=True))
    assert without is not None and with_siren is not None
    assert with_siren < without


def test_siren_alone_never_flags_a_steady_vehicle() -> None:
    results = run([make_frame(True)] * 60, FlashConfig(), siren=True)
    assert not any(r.emergency_active for r in results)
    assert all(r.siren for r in results)


def test_siren_raises_confidence() -> None:
    cfg = FlashConfig()
    a = run(blink(hz=3, seconds=2), cfg, siren=False)[-1].vehicles[0].confidence
    b = run(blink(hz=3, seconds=2), cfg, siren=True)[-1].vehicles[0].confidence
    assert b >= a


# --- YAMNet on OpenVINO (needs models/yamnet from scripts/export_yamnet.py) -----------

MODEL = Path(SirenConfig().model_xml)
needs_model = pytest.mark.skipif(not MODEL.exists(), reason="run scripts/export_yamnet.py first")


def tone(freq: np.ndarray, harmonics: int = 6) -> np.ndarray:
    phase = 2 * np.pi * np.cumsum(freq) / SR
    return sum(np.sin(k * phase) / k for k in range(1, harmonics + 1))


def yelp(seconds: float) -> np.ndarray:
    t = np.arange(int(seconds * SR)) / SR
    x = tone(1000 + 500 * np.abs(((t * 3) % 1) * 2 - 1))
    noise = 0.03 * np.random.default_rng(0).standard_normal(t.size)
    return (0.3 * x / np.abs(x).max() + noise).astype(np.float32)


@needs_model
def test_yamnet_scores_siren_high_and_noise_low() -> None:
    from src.detect.yamnet import SirenClassifier

    clf = SirenClassifier(SirenConfig())
    assert clf(yelp(1.0)) >= SirenConfig().on_threshold
    noise = 0.1 * np.random.default_rng(1).standard_normal(SR).astype(np.float32)
    assert clf(noise) < SirenConfig().off_threshold
    assert clf(np.zeros(100, np.float32)) < SirenConfig().off_threshold  # short input is padded


@needs_model
@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
def test_listener_end_to_end(tmp_path: Path) -> None:
    """2 s silence then 3 s siren: flag off at the start, on by the end.

    The listener only needs a file with an audio stream, so a WAV stands in for the MP4.
    """
    from src.audio.listener import open_siren_listener

    audio = np.concatenate([np.zeros(2 * SR, np.float32), yelp(3.0)])
    clip = tmp_path / "clip.wav"
    with wave.open(str(clip), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes((audio * 32767).astype(np.int16).tobytes())

    listener, status = open_siren_listener(clip, Config())
    assert listener is not None, status
    try:
        heard = [listener.heard_at((i + 1) / 30) for i in range(150)]
    finally:
        listener.close()
    assert not any(heard[:55])  # first ~1.8 s: silence
    assert heard[-1]
