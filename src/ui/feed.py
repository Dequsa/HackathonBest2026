"""Live feed from a running pipeline to the web UI (src/ui/server.py).

The runner (DL Streamer callback or dev runner) calls `LiveFeed.publish(frame, info)` once per
frame, after the HUD is drawn. The feed shrinks the frame, and a background thread JPEG-encodes
the newest one and sends it with its info over TCP to the UI server. If the sender is still busy,
the older frame is dropped: the stream never slows the pipeline down, and a missing or dead UI
server only switches the feed off (the MP4 and JSONL are written as usual).

Wire format, per message:  4-byte big-endian length + JSON info,  4-byte length + JPEG (may be 0).
The last message has info {"end": true, ...summary}.
"""

from __future__ import annotations

import json
import socket
import struct
import sys
import threading
import time
from typing import Any

import cv2
import numpy as np


def parse_addr(addr: str) -> tuple[str, int]:
    host, _, port = addr.rpartition(":")
    return host or "127.0.0.1", int(port)


def pack(info: dict[str, Any], jpeg: bytes) -> bytes:
    head = json.dumps(info, separators=(",", ":")).encode()
    return struct.pack(">I", len(head)) + head + struct.pack(">I", len(jpeg)) + jpeg


def read_message(sock: socket.socket) -> tuple[dict[str, Any], bytes] | None:
    """One (info, jpeg) message, or None when the sender closed the connection."""
    parts = []
    for _ in range(2):
        raw = _read_exact(sock, 4)
        if raw is None:
            return None
        body = _read_exact(sock, struct.unpack(">I", raw)[0])
        if body is None:
            return None
        parts.append(body)
    return json.loads(parts[0]), parts[1]


def _read_exact(sock: socket.socket, n: int) -> bytes | None:
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(min(n - len(buf), 1 << 20))
        if not chunk:
            return None
        buf += chunk
    return bytes(buf)


def frame_info(idx: int, src_fps: float, fps: float | None, result: Any, record: dict[str, Any],
               hud: Any, details: dict[str, Any] | None = None) -> dict[str, Any]:
    """What the UI panel shows for one frame: the JSONL record plus the reasons behind it.
    details: per-track explanation (src/ui/explain.py), shown when a vehicle is clicked."""
    p_of = hud.p_of if hud is not None else None
    tier_of = hud.tier_of if hud is not None else None
    vehicles = []
    for v in result.vehicles:
        verdict = v.verdict if v.verdict.flashing or v.bright_verdict is None else v.bright_verdict
        p = p_of(v.track_id) if p_of else None
        vehicles.append({
            "id": int(v.track_id), "confidence": round(float(v.confidence), 3),
            "box": [int(x) for x in v.box],
            "lightbar": None if v.lightbar_box is None else [int(x) for x in v.lightbar_box],
            "lightbar_src": "model" if v.model_lightbar else "pixels",
            "hz": round(float(verdict.hz), 2), "cycles": round(float(verdict.cycles), 1),
            "lr": None if verdict.lr_corr != verdict.lr_corr else round(float(verdict.lr_corr), 2),
            "source": v.source, "clip_p": None if p is None else round(float(p), 2),
        })
    alerting = {v.track_id for v in result.vehicles}
    suspects = []
    for v in result.all_tracks:
        if v.track_id in alerting or not p_of:
            continue
        p = p_of(v.track_id)
        t = tier_of(p) if (tier_of and p is not None) else None
        if t in ("mid", "high"):
            suspects.append({"id": int(v.track_id), "clip_p": round(float(p), 2), "tier": t,
                             "box": [int(x) for x in v.box]})
    return {
        "frame": idx, "t": round(idx / (src_fps or 30.0), 3), "src_fps": src_fps,
        "fps": None if fps is None else round(float(fps), 1),
        "active": bool(result.emergency_active), "siren": bool(getattr(result, "siren", False)),
        "tracks": len(result.all_tracks),
        "first_alert": None if hud is None else hud.first_alert,
        "devices": "" if hud is None else hud.devices,
        "record": record, "vehicles": vehicles, "suspects": suspects, "details": details or {},
    }


class LiveFeed:
    def __init__(self, addr: str, width: int = 960, quality: int = 80) -> None:
        self.width, self.quality = width, quality
        self.sent = self.dropped = 0
        self._sock: socket.socket | None = None
        try:
            self._sock = socket.create_connection(parse_addr(addr), timeout=5)
            self._sock.settimeout(None)
            self._sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        except OSError as e:
            print(f"[live] UI server {addr} not reachable ({e}); live view off", file=sys.stderr, flush=True)
            return
        self._cond = threading.Condition()
        self._slot: tuple[dict[str, Any], np.ndarray] | None = None
        self._closing = False
        self._thread = threading.Thread(target=self._run, name="live-feed", daemon=True)
        self._thread.start()
        print(f"[live] streaming to UI server {addr}", flush=True)

    @property
    def on(self) -> bool:
        return self._sock is not None

    def publish(self, frame: np.ndarray, info: dict[str, Any]) -> None:
        """frame: BGR or BGRx, only read during this call (the DL Streamer buffer is freed after)."""
        if self._sock is None:
            return
        h, w = frame.shape[:2]
        if w > self.width:
            small = cv2.resize(frame, (self.width, int(round(h * self.width / w))), interpolation=cv2.INTER_LINEAR)
        else:
            small = frame.copy()
        info["size"] = [w, h]
        with self._cond:
            if self._slot is not None:
                self.dropped += 1
            self._slot = (info, small)
            self._cond.notify()

    def _run(self) -> None:
        while True:
            with self._cond:
                while self._slot is None and not self._closing:
                    self._cond.wait()
                if self._slot is None:
                    return
                info, small = self._slot
                self._slot = None
            if small.ndim == 3 and small.shape[2] == 4:
                small = cv2.cvtColor(small, cv2.COLOR_BGRA2BGR)
            ok, buf = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, self.quality])
            info["sent_wall"] = time.time()
            if not self._send(pack(info, buf.tobytes() if ok else b"")):
                return
            self.sent += 1

    def _send(self, data: bytes) -> bool:
        sock = self._sock
        if sock is None:
            return False
        try:
            sock.sendall(data)
            return True
        except OSError as e:
            print(f"[live] UI server connection lost ({e}); live view off", file=sys.stderr, flush=True)
            self._sock = None
            sock.close()
            return False

    def close(self, summary: dict[str, Any] | None = None) -> None:
        """Send the last pending frame, then an end message with the run summary."""
        if self._sock is None:
            return
        with self._cond:
            self._closing = True
            self._cond.notify()
        self._thread.join(timeout=5)
        if self._send(pack({"end": True, **(summary or {})}, b"")):
            sock, self._sock = self._sock, None
            if sock is not None:
                sock.close()
