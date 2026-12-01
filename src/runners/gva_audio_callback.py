"""gvapython entry point for the audio branch of the DL Streamer pipeline (src/runners/dls.py).

    ... ! gvaaudiodetect model=yamnet_gva.xml model-proc=<siren classes> threshold=0
        ! gvapython module=src/runners/gva_audio_callback.py class=SirenCallback ! fakesink

The model-proc lists only the siren classes, so gvaaudiodetect attaches one event per inference
window whose confidence is the highest siren-class score: exactly our siren score. With
threshold=0 every window produces an event, so "no event" just means "no inference on this buffer".
"""

from __future__ import annotations

import sys
from pathlib import Path

if "__file__" in globals():  # repo root on sys.path for `src.*` (see gva_callback.py)
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.audio.live import BOARD  # noqa: E402
from src.config import load_config  # noqa: E402

NS = 1e9


class SirenCallback:
    def __init__(self, config: str = "config.yaml") -> None:
        self.cfg = load_config(config).siren
        self.classes = set(self.cfg.classes)
        self.heard = False
        BOARD.configure(self.cfg)

    def process_frame(self, frame) -> bool:  # frame: gstgva.audio.AudioFrame
        windows: dict[int, float] = {}  # window end (ns) -> highest siren-class score
        for event in frame.events():
            if event.label() in self.classes:
                end = event.segment().end_time
                windows[end] = max(windows.get(end, 0.0), float(event.confidence()))
        for end in sorted(windows):
            t = end / NS  # end of the 1 s window, in stream time
            heard = BOARD.publish(t, windows[end])
            if heard != self.heard:
                self.heard = heard
                print(f"siren {'heard' if heard else 'gone'} at {t:.1f} s (score {windows[end]:.2f})",
                      file=sys.stderr, flush=True)
        return True
