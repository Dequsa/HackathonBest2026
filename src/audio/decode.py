"""Decode a video's audio track into frame-aligned windows via ffmpeg.

Audio is optional: if the file has no audio stream, or ffmpeg/ffprobe is not
installed, `open_audio` returns None and the video pipeline runs unchanged.

The decoder streams: ffmpeg writes mono float32 PCM to a pipe and we read only
as far as the current frame's timestamp, so memory stays flat on long clips and
the cost shows up in the whole-pipeline FPS like every other stage.

    python -m src.audio clips/input.mp4     # probe + per-second loudness
"""

from __future__ import annotations

import json
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from src.config import AudioConfig

_BYTES_PER_SAMPLE = 4  # float32


@dataclass(frozen=True)
class AudioInfo:
    codec: str
    sample_rate: int
    channels: int
    duration_s: float | None


def probe_audio(path: str | Path) -> AudioInfo | None:
    """First audio stream of the file, or None if there is none (or no ffprobe)."""
    exe = shutil.which("ffprobe")
    if exe is None:
        return None
    cmd = [exe, "-v", "error", "-select_streams", "a:0",
           "-show_entries", "stream=codec_name,sample_rate,channels,duration",
           "-of", "json", str(path)]
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, check=True).stdout
    except (subprocess.CalledProcessError, OSError):
        return None
    streams = json.loads(out or "{}").get("streams") or []
    if not streams:
        return None
    s = streams[0]
    duration = s.get("duration")
    return AudioInfo(
        codec=s.get("codec_name", "?"),
        sample_rate=int(s.get("sample_rate") or 0),
        channels=int(s.get("channels") or 0),
        duration_s=float(duration) if duration not in (None, "N/A") else None,
    )


class AudioReader:
    """Streams mono float32 samples (range about -1..1) at `cfg.sample_rate`.

    Call `window(t_end)` with increasing timestamps (one call per video frame).
    It returns the last `cfg.window_s` seconds of audio ending at `t_end`,
    zero-padded at the start of the clip and frozen after the audio ends.
    """

    def __init__(self, path: str | Path, cfg: AudioConfig, ffmpeg: str = "ffmpeg") -> None:
        self.sample_rate = cfg.sample_rate
        self._win_len = max(1, int(round(cfg.window_s * cfg.sample_rate)))
        self._buf = np.zeros(self._win_len, dtype=np.float32)
        self._decoded = 0  # total samples read so far
        self._eof = False
        cmd = [ffmpeg, "-v", "error", "-nostdin", "-i", str(path),
               "-map", "0:a:0", "-vn", "-ac", "1", "-ar", str(cfg.sample_rate),
               "-f", "f32le", "-"]
        self._proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)

    def window(self, t_end: float) -> np.ndarray:
        target = int(round(t_end * self.sample_rate))
        need = target - self._decoded
        if need > 0 and not self._eof:
            self._append(self._read(need))
        return self._buf.copy()

    @property
    def exhausted(self) -> bool:
        return self._eof

    @property
    def decoded_s(self) -> float:
        """Seconds of audio decoded so far."""
        return self._decoded / self.sample_rate

    def _read(self, n_samples: int) -> np.ndarray:
        assert self._proc.stdout is not None
        data = self._proc.stdout.read(n_samples * _BYTES_PER_SAMPLE)
        if len(data) < n_samples * _BYTES_PER_SAMPLE:
            self._eof = True
        usable = len(data) - len(data) % _BYTES_PER_SAMPLE
        return np.frombuffer(data[:usable], dtype=np.float32)

    def _append(self, samples: np.ndarray) -> None:
        if samples.size == 0:
            return
        self._decoded += samples.size
        if samples.size >= self._win_len:
            self._buf = samples[-self._win_len:].copy()
        else:
            self._buf = np.concatenate([self._buf[samples.size:], samples])

    def close(self) -> None:
        if self._proc.poll() is None:
            self._proc.kill()
        self._proc.wait()
        if self._proc.stdout is not None:
            self._proc.stdout.close()

    def __enter__(self) -> AudioReader:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


def open_audio(path: str | Path, cfg: AudioConfig) -> tuple[AudioReader, AudioInfo] | None:
    """Reader + stream info if audio is enabled and available, else None."""
    if not cfg.enabled:
        return None
    ffmpeg = shutil.which("ffmpeg")
    info = probe_audio(path)
    if ffmpeg is None or info is None:
        return None
    return AudioReader(path, cfg, ffmpeg), info
