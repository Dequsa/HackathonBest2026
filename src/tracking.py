"""Greedy IoU tracker for the dev runner (DL Streamer uses gvatrack instead).

With tracker.kalman each track carries a constant-velocity Kalman filter on the box centre and
size. Every frame the box is predicted forward and detections are matched to the *predicted* box,
so a moving vehicle stays matched. When the detector misses a confirmed vehicle (a tree or a pole
hides it for a second), its box keeps moving along the predicted path for up to coast_frames and
it keeps its track ID, so the flash history and alert survive the occlusion. Unconfirmed tracks
coast only short_coast_frames. Unmatched confirmed
tracks get a second chance by centre distance, for when the vehicle reappears off the prediction.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import numpy as np

from src.config import TrackerConfig
from src.flash.color import Box

_F = np.eye(8)
_F[:4, 4:] = np.eye(4)  # constant velocity: state (cx, cy, w, h, vcx, vcy, vw, vh), dt = 1 frame
_H = np.eye(4, 8)


def iou(a: Box, b: Box) -> float:
    ix0, iy0 = max(a[0], b[0]), max(a[1], b[1])
    ix1, iy1 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, ix1 - ix0) * max(0, iy1 - iy0)
    if inter == 0:
        return 0.0
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    return inter / float(area_a + area_b - inter)


def _to_z(box: Box) -> np.ndarray:
    x0, y0, x1, y1 = box
    return np.array([(x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0], dtype=np.float64)


def _scale(z: np.ndarray) -> np.ndarray:
    w, h = max(float(z[2]), 1.0), max(float(z[3]), 1.0)
    return np.array([w, h, w, h])


class BoxKalman:
    """Constant-velocity Kalman filter on (cx, cy, w, h); noise scales with the box size."""

    def __init__(self, box: Box, pos_std: float, vel_std: float) -> None:
        self.pos_std, self.vel_std = pos_std, vel_std
        z = _to_z(box)
        s = _scale(z)
        self.x = np.concatenate([z, np.zeros(4)])
        self.P = np.diag(np.concatenate([2 * pos_std * s, 10 * vel_std * s]) ** 2)

    def predict(self) -> None:
        s = _scale(self.x)
        q = np.concatenate([self.pos_std * s, self.vel_std * s]) ** 2
        self.x = _F @ self.x
        self.P = _F @ self.P @ _F.T + np.diag(q)

    def update(self, box: Box) -> None:
        r = (self.pos_std * _scale(self.x)) ** 2
        s = _H @ self.P @ _H.T + np.diag(r)
        k = self.P @ _H.T @ np.linalg.inv(s)
        self.x = self.x + k @ (_to_z(box) - _H @ self.x)
        self.P = (np.eye(8) - k @ _H) @ self.P

    def damp_velocity(self, factor: float) -> None:
        """While unobserved, let the predicted motion fade: a handheld or turning camera makes
        the last velocity a poor guess, and a full-speed coast overshoots the vehicle."""
        self.x[4:6] *= factor

    def freeze_size(self) -> None:
        """Stop growing/shrinking while unobserved: partial occlusion fakes a size trend."""
        self.x[6:8] = 0.0

    def box(self) -> Box:
        cx, cy, w, h = self.x[:4]
        w, h = max(float(w), 2.0), max(float(h), 2.0)
        return (int(round(cx - w / 2)), int(round(cy - h / 2)), int(round(cx + w / 2)), int(round(cy + h / 2)))


@dataclass
class _Track:
    box: Box  # last detection, or the predicted box while the detector misses it
    kf: BoxKalman | None = None
    missed: int = 0  # detector runs in a row without a match
    hits: int = 1  # detector runs with a match
    ref_size: float = 0.0  # largest box side seen while matched (partial occlusion shrinks boxes)


@dataclass
class IouTracker:
    cfg: TrackerConfig
    frame_size: tuple[int, int] | None = None  # (width, height): clip boxes, drop tracks that leave
    _tracks: dict[int, _Track] = field(default_factory=dict)
    _next_id: int = 1

    def update(self, detections: Sequence[Box], cut: bool = False) -> tuple[list[Box], list[int]]:
        """Match detections to tracks. Returns (boxes, track_ids) for live tracks.

        cut: the video cut to a new shot since the last update (src/scenecut.py). If no track
        still overlaps a detection, every track is dropped, so the new shot's vehicles get new
        IDs instead of inheriting an old vehicle's flash history and CLIP score."""
        self._advance()
        dets = [tuple(d) for d in detections]
        if cut and not any(iou(t.box, d) >= self.cfg.iou_match for t in self._tracks.values() for d in dets):
            self._tracks.clear()
        pairs = sorted(
            ((iou(t.box, d), tid, di) for tid, t in self._tracks.items() for di, d in enumerate(dets)),
            reverse=True,
        )
        used_t: set[int] = set()
        used_d: set[int] = set()
        for score, tid, di in pairs:
            if score < self.cfg.iou_match:
                break
            if tid in used_t or di in used_d:
                continue
            self._match(tid, dets[di])
            used_t.add(tid)
            used_d.add(di)
        if self.cfg.reassoc_dist > 0:
            self._reassociate(dets, used_t, used_d)

        for tid in list(self._tracks):
            if tid not in used_t:
                t = self._tracks[tid]
                t.missed += 1
                if t.missed == 1 and t.kf is not None:
                    t.kf.freeze_size()
                if t.missed > self.cfg.max_missed_frames or not self._visible(t.box):
                    del self._tracks[tid]

        for di, d in enumerate(dets):
            if di not in used_d:
                kf = BoxKalman(d, self.cfg.kalman_pos_std, self.cfg.kalman_vel_std) if self.cfg.kalman else None
                self._tracks[self._next_id] = _Track(d, kf, ref_size=float(max(d[2] - d[0], d[3] - d[1])))
                used_t.add(self._next_id)
                self._next_id += 1

        return self._live()

    def predict(self) -> tuple[list[Box], list[int]]:
        """Boxes for frames where the detector is skipped (inference_interval > 1)."""
        self._advance()
        for tid in [t for t, tr in self._tracks.items() if not self._visible(tr.box)]:
            del self._tracks[tid]
        return self._live()

    def _advance(self) -> None:
        """One frame passed: move every Kalman track to its predicted box."""
        for t in self._tracks.values():
            if t.kf is not None:
                if t.missed > 0:
                    t.kf.damp_velocity(self.cfg.coast_vel_decay)
                t.kf.predict()
                t.box = self._clip(t.kf.box())

    def _match(self, tid: int, det: Box) -> None:
        t = self._tracks[tid]
        if t.kf is not None:
            t.kf.update(det)
        t.box, t.missed, t.hits = det, 0, t.hits + 1
        t.ref_size = max(t.ref_size, float(det[2] - det[0]), float(det[3] - det[1]))

    def _reassociate(self, dets: list[Box], used_t: set[int], used_d: set[int]) -> None:
        """Second pass for confirmed tracks IoU missed: nearest centre, similar size.

        The gate is reassoc_dist x the vehicle's full size (before any partial occlusion shrank
        its box), widened the longer it has been hidden, since the prediction drifts.
        """
        cands = []
        for tid, t in self._tracks.items():
            if tid in used_t or t.hits < self.cfg.min_hits_to_coast:
                continue
            tz = _to_z(t.box)
            size = max(t.ref_size, tz[2], tz[3], 1.0)
            gate = self.cfg.reassoc_dist * (1.0 + t.missed / max(1, self.cfg.coast_frames))
            for di, d in enumerate(dets):
                if di in used_d:
                    continue
                dz = _to_z(d)
                dist = float(np.hypot(*(dz[:2] - tz[:2]))) / size
                big = max(dz[2], dz[3])
                tbig = max(float(tz[2]), float(tz[3]), 1.0)
                ratio = self.cfg.reassoc_size_ratio
                # Similar size to the vehicle as last seen: otherwise a nearby car of another
                # size takes over the track (and its flash history) while this one is hidden.
                if dist <= gate and tbig / ratio <= big <= tbig * ratio and big <= 2.0 * size:
                    cands.append((dist, tid, di))
        for _, tid, di in sorted(cands):
            if tid in used_t or di in used_d:
                continue
            self._match(tid, dets[di])
            used_t.add(tid)
            used_d.add(di)

    def _clip(self, box: Box) -> Box:
        if self.frame_size is None:
            return box
        w, h = self.frame_size
        x0, y0, x1, y1 = box
        return (min(max(x0, 0), w - 1), min(max(y0, 0), h - 1), min(max(x1, 0), w - 1), min(max(y1, 0), h - 1))

    def _visible(self, box: Box) -> bool:
        """Clipped box still big enough to be a vehicle (it hasn't left the frame)."""
        return box[2] - box[0] >= 2 and box[3] - box[1] >= 2

    def _live(self) -> tuple[list[Box], list[int]]:
        # A missed track keeps being reported (moving along its prediction with kalman, frozen
        # without): a confirmed one for coast_frames, an unconfirmed one only for short_coast_frames,
        # so a one-off false detection doesn't leave a ghost box behind for a second.
        def window(t: _Track) -> int:
            return self.cfg.coast_frames if t.hits >= self.cfg.min_hits_to_coast else self.cfg.short_coast_frames

        live = [(t.box, tid) for tid, t in self._tracks.items() if t.missed <= window(t)]
        return [b for b, _ in live], [tid for _, tid in live]
