"""Probe a video's audio track and print per-second loudness.

    python -m src.audio clips/input.mp4
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

from src.audio.decode import open_audio
from src.config import AudioConfig


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Probe and decode a video's audio track")
    p.add_argument("video", type=Path)
    a = p.parse_args(argv)
    cfg = AudioConfig(window_s=1.0)
    opened = open_audio(a.video, cfg)
    if opened is None:
        print("no audio (no audio stream, or ffmpeg/ffprobe missing)")
        return 1
    reader, info = opened
    print(f"audio: {info.codec} {info.sample_rate} Hz x{info.channels}, "
          f"{info.duration_s or 0:.1f} s -> mono {cfg.sample_rate} Hz")
    with reader:
        t = 1
        while True:
            w = reader.window(float(t))
            if reader.decoded_s <= t - 1:  # nothing new this second: audio has ended
                break
            rms = float(np.sqrt(np.mean(w.astype(np.float64) ** 2)))
            print(f"{t:5d} s  rms {20 * np.log10(rms + 1e-9):6.1f} dBFS")
            if reader.exhausted:
                break
            t += 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
