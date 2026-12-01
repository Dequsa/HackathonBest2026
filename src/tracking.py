"""Minimal greedy IoU tracker for the dev runner (DL Streamer uses gvatrack instead)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

from src.config import TrackerConfig
from src.flash.color import Box


def iou(a: Box, b: Box) -> float:
    ix0, iy0 = max(a[0], b[0]), max(a[1], b[1])
    ix1, iy1 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, ix1 - ix0) * max(0, iy1 - iy0)
    if inter == 0:
        return 0.0
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    return inter / float(area_a + area_b - inter)


@dataclass
class _Track:
    box: Box
    missed: int = 0


@dataclass
class IouTracker:
    cfg: TrackerConfig
    _tracks: dict[int, _Track] = field(default_factory=dict)
    _next_id: int = 1

    def update(self, detections: Sequence[Box]) -> tuple[list[Box], list[int]]:
        """Match detections to tracks. Returns (boxes, track_ids) for live tracks."""
        pairs = sorted(
            ((iou(t.box, d), tid, di) for tid, t in self._tracks.items() for di, d in enumerate(detections)),
            reverse=True,
        )
        used_t: set[int] = set()
        used_d: set[int] = set()
        for score, tid, di in pairs:
            if score < self.cfg.iou_match:
                break
            if tid in used_t or di in used_d:
                continue
            self._tracks[tid] = _Track(tuple(detections[di]))
            used_t.add(tid)
            used_d.add(di)

        for tid in list(self._tracks):
            if tid not in used_t:
                self._tracks[tid].missed += 1
                if self._tracks[tid].missed > self.cfg.max_missed_frames:
                    del self._tracks[tid]

        for di, d in enumerate(detections):
            if di not in used_d:
                self._tracks[self._next_id] = _Track(tuple(d))
                used_t.add(self._next_id)
                self._next_id += 1

        return self._live()

    def predict(self) -> tuple[list[Box], list[int]]:
        """Boxes for frames where the detector is skipped (inference_interval > 1)."""
        return self._live()

    def _live(self) -> tuple[list[Box], list[int]]:
        # Tracks missed for up to coast_frames keep their last box, so a detector
        # dropout of a frame or two doesn't drop the vehicle (and its alert).
        live = [(t.box, tid) for tid, t in self._tracks.items() if t.missed <= self.cfg.coast_frames]
        return [b for b, _ in live], [tid for _, tid in live]
