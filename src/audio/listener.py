"""Audio branch for the runners: decode -> YAMNet every hop_s -> stable 'siren heard' flag.

    listener, why = open_siren_listener(video, cfg)   # listener is None if unavailable
    heard = listener.heard_at(t) if listener else False
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Callable

import numpy as np

from src.audio.decode import AudioReader, open_audio
from src.audio.siren import SirenState, update_siren
from src.config import Config
from src.flash import FrameResult


class SirenListener:
    def __init__(self, reader: AudioReader, classifier: Callable[[np.ndarray], float], cfg: Config) -> None:
        self._reader = reader
        self._clf = classifier
        self._cfg = cfg.siren
        self.state = SirenState()
        self._next_t = 0.0

    def heard_at(self, t: float) -> bool:
        """Siren flag for video time t (seconds). Call with non-decreasing t, e.g. once per frame.

        The classifier runs only when t crosses the next hop, on the audio ending at t,
        so a frame never sees audio from its future.
        """
        if t >= self._next_t:
            score = self._clf(self._reader.window(t))
            update_siren(self.state, score, t, self._cfg)
            self._next_t = t + self._cfg.hop_s
        return self.state.heard

    def close(self) -> None:
        self._reader.close()


def siren_for_decision(heard: bool, cfg: Config) -> bool:
    """What the decision logic gets: the heard flag only when siren.affects_decision is on.
    Off (default): alerts, boxes and JSONL are exactly what they are without audio."""
    return heard and cfg.siren.affects_decision


def show_siren(result: FrameResult, heard: bool, cfg: Config | None = None) -> FrameResult:
    """The result with `siren` set to what was heard (the video overlay reads it). With
    siren.affects_decision off, a heard siren only adds siren.confidence_bonus to vehicles that
    already alert: which vehicles alert, their boxes and the first alert stay exactly the same."""
    if heard and cfg is not None and not cfg.siren.affects_decision and cfg.siren.confidence_bonus > 0:
        bonus = cfg.siren.confidence_bonus
        vehicles = [replace(v, confidence=min(1.0, v.confidence + bonus)) for v in result.vehicles]
        return replace(result, siren=True, vehicles=vehicles)
    return result if result.siren == heard else replace(result, siren=heard)


def open_siren_listener(video: str | Path, cfg: Config) -> tuple[SirenListener | None, str]:
    """(listener, description). listener is None when siren detection can't run; the
    description says why, so the runner can print it."""
    if not cfg.siren.enabled:
        return None, "siren: disabled in config"
    if not Path(cfg.siren.model_xml).exists():
        return None, f"siren: off ({cfg.siren.model_xml} missing; run scripts/export_yamnet.py)"
    opened = open_audio(video, cfg.audio)
    if opened is None:
        return None, "siren: off (no audio track, audio disabled, or ffmpeg missing)"
    reader, info = opened

    from src.detect.yamnet import SirenClassifier  # OpenVINO import only when needed

    try:
        clf = SirenClassifier(cfg.siren)
    except Exception:
        reader.close()
        raise
    return (SirenListener(reader, clf, cfg),
            f"siren: on (YAMNet on {cfg.siren.device}, audio {info.codec} {info.sample_rate} Hz)")
