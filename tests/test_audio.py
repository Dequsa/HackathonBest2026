"""Audio decode path, on tiny synthetic clips made with ffmpeg."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from src.audio import AudioReader, open_audio, probe_audio
from src.config import AudioConfig

pytestmark = pytest.mark.skipif(shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None,
                                reason="ffmpeg/ffprobe not installed")

TONE_HZ = 1000
DURATION_S = 2


def _make_clip(path: Path, with_audio: bool) -> Path:
    cmd = ["ffmpeg", "-nostdin", "-v", "error", "-y",
           "-f", "lavfi", "-i", f"color=c=black:s=64x64:r=30:d={DURATION_S}"]
    if with_audio:
        cmd += ["-f", "lavfi", "-i", f"sine=frequency={TONE_HZ}:sample_rate=44100:duration={DURATION_S}",
                "-c:a", "aac", "-shortest"]
    cmd += ["-c:v", "mpeg4", str(path)]
    subprocess.run(cmd, check=True, stdin=subprocess.DEVNULL, timeout=60)
    return path


@pytest.fixture(scope="module")
def tone_clip(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return _make_clip(tmp_path_factory.mktemp("audio") / "tone.mp4", with_audio=True)


@pytest.fixture(scope="module")
def silent_clip(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return _make_clip(tmp_path_factory.mktemp("audio") / "silent.mp4", with_audio=False)


def test_probe_finds_audio(tone_clip: Path) -> None:
    info = probe_audio(tone_clip)
    assert info is not None
    assert info.codec == "aac" and info.sample_rate == 44100 and info.channels == 1


def test_no_audio_stream_returns_none(silent_clip: Path) -> None:
    assert probe_audio(silent_clip) is None
    assert open_audio(silent_clip, AudioConfig()) is None


def test_disabled_returns_none(tone_clip: Path) -> None:
    assert open_audio(tone_clip, AudioConfig(enabled=False)) is None


def test_window_has_tone_at_right_pitch(tone_clip: Path) -> None:
    cfg = AudioConfig(sample_rate=16000, window_s=0.5)
    with AudioReader(tone_clip, cfg) as r:
        w = r.window(1.5)
    assert w.dtype == np.float32 and w.shape == (8000,)
    spectrum = np.abs(np.fft.rfft(w))
    peak_hz = np.argmax(spectrum) * cfg.sample_rate / w.size
    assert abs(peak_hz - TONE_HZ) < 10


def test_start_is_zero_padded_and_end_freezes(tone_clip: Path) -> None:
    cfg = AudioConfig(sample_rate=16000, window_s=1.0)
    with AudioReader(tone_clip, cfg) as r:
        first = r.window(1 / 30)  # first frame: ~533 samples of audio, rest padding
        assert np.all(first[:-600] == 0) and np.any(first[-500:] != 0)
        last = r.window(DURATION_S + 5)  # past the end of the audio
        assert r.exhausted
        assert np.array_equal(r.window(DURATION_S + 6), last)


def test_frame_by_frame_matches_one_read(tone_clip: Path) -> None:
    cfg = AudioConfig(sample_rate=16000, window_s=0.25)
    with AudioReader(tone_clip, cfg) as r:
        for i in range(30):
            stepped = r.window((i + 1) / 30)
    with AudioReader(tone_clip, cfg) as r:
        direct = r.window(1.0)
    np.testing.assert_array_equal(stepped, direct)
