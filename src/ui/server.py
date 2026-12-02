"""Live web UI: pick a clip, run the pipeline, watch the annotated video and its info as it plays.

    # Intel laptop, DL Streamer in Docker (iGPU/NPU passed through):
    ./run.sh --ui                                   # then open http://localhost:8765
    # any machine, dev runner (OpenCV + OpenVINO on CPU):
    uv run python -m src.ui.server --runner dev     # then open http://127.0.0.1:8765

Every received frame is kept (JPEG in a temp folder, info in memory), so the timeline can be
scrubbed and replayed while the run goes on and after it ends (/frame/<n>.jpg, /info/<n>).

The server starts the normal runner (src/runners/dls.py or dev.py) as a subprocess with
`--live 127.0.0.1:<feed port>` and, by default, `--realtime` (frames are processed at the clip's
own speed, like a dashcam feed). The runner streams every annotated frame + its detection info
here (src/ui/feed.py). The browser fetches one frame at a time (/live.jpg waits for the next one;
the frame's info rides along in the X-Info header, so picture and panel always match) and gets the
run status + alert timeline as server-sent events (/events). No MJPEG: browsers (Safari) keep
multipart streams open after switching away, which used up the connections and stalled the page. The runner still writes <clip>_annotated.mp4 and <clip>.jsonl to --out as usual.

Stdlib only (http.server) + the page in index.html; no build step, no extra dependencies.
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import re
import bisect
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, unquote, urlparse

from src.ui.feed import read_message

INDEX = Path(__file__).with_name("index.html")
DEVICE_PRESETS = ("split", "gpu", "cpu", "config")  # src/runners/dls.py --devices
KEEP_FRAMES = 20000  # frame history per run (~11 min at 30 fps); older JPEGs are deleted


class Hub:
    """Shared state between the feed receiver, the runner subprocess and the HTTP clients."""

    def __init__(self, keep_frames: int = KEEP_FRAMES) -> None:
        self.keep_frames = keep_frames
        self.cond = threading.Condition()
        self.seq = 0  # bumps on every change; clients wait for it
        self.jpeg = b""
        self.jpeg_info: dict[str, Any] = {}  # info of the frame in self.jpeg
        self.info: dict[str, Any] = {}
        self.timeline = bytearray()  # per frame: 1 = clear, 2 = emergency active
        self.run: dict[str, Any] = {"status": "idle"}
        self.log: collections.deque[str] = collections.deque(maxlen=200)
        self.t0_wall: float | None = None  # wall time of video time 0 (first frame received)
        self.dir: Path | None = None  # this run's frame history: <frame>.jpg
        self.infos: dict[int, dict[str, Any]] = {}
        self.stored: list[int] = []  # frame numbers with a JPEG, ascending

    def bump(self) -> None:
        self.seq += 1
        self.cond.notify_all()

    def reset(self, run: dict[str, Any]) -> None:
        with self.cond:
            if self.dir is not None:
                shutil.rmtree(self.dir, ignore_errors=True)
            self.dir = Path(tempfile.mkdtemp(prefix="live_frames_"))
            self.info, self.timeline, self.t0_wall = {}, bytearray(), None
            self.jpeg, self.jpeg_info = b"", {}
            self.infos, self.stored = {}, []
            self.run = run
            self.log.clear()
            self.bump()

    def close(self) -> None:
        if self.dir is not None:
            shutil.rmtree(self.dir, ignore_errors=True)

    def nearest(self, idx: int) -> int | None:
        """The stored frame at idx, else the closest one before it (frames can be dropped)."""
        with self.cond:
            if not self.stored:
                return None
            i = bisect.bisect_right(self.stored, idx)
            return self.stored[max(0, i - 1)]

    def history(self, idx: int) -> tuple[dict[str, Any] | None, bytes]:
        n = self.nearest(idx)
        if n is None or self.dir is None:
            return None, b""
        try:
            jpeg = (self.dir / f"{n}.jpg").read_bytes()
        except OSError:
            jpeg = b""
        return self.infos.get(n), jpeg

    def frame(self, info: dict[str, Any], jpeg: bytes) -> None:
        now = time.time()
        with self.cond:
            idx = int(info.get("frame", len(self.timeline)))
            if self.t0_wall is None:
                self.t0_wall = now - float(info.get("t", 0.0))
            info["lag"] = round((now - self.t0_wall) - float(info.get("t", 0.0)), 2)
            if idx >= len(self.timeline):
                self.timeline.extend(b"\x00" * (idx + 1 - len(self.timeline)))
            self.timeline[idx] = 2 if info.get("active") else 1
            self.info = info
            self.infos[idx] = info
            if jpeg:
                self.jpeg, self.jpeg_info = jpeg, info
                if self.dir is not None and (not self.stored or idx > self.stored[-1]):
                    (self.dir / f"{idx}.jpg").write_bytes(jpeg)
                    self.stored.append(idx)
                    if len(self.stored) > self.keep_frames:  # oldest out
                        old = self.stored.pop(0)
                        (self.dir / f"{old}.jpg").unlink(missing_ok=True)
                        self.infos.pop(old, None)
            if self.run.get("status") == "starting":
                self.run["status"] = "running"
            self.bump()

    def end(self, summary: dict[str, Any]) -> None:
        with self.cond:
            self.run["summary"] = summary
            self.bump()

    def set_run(self, **kw: Any) -> None:
        with self.cond:
            self.run.update(kw)
            self.bump()

    def add_log(self, line: str) -> None:
        with self.cond:
            self.log.append(line)
            self.bump()


class FeedReceiver:
    """TCP listener the runner's LiveFeed connects to (one connection per run)."""

    def __init__(self, hub: Hub, host: str, port: int) -> None:
        self.hub = hub
        self.sock = socket.create_server((host, port))
        self.addr = f"{host}:{self.sock.getsockname()[1]}"
        threading.Thread(target=self._accept, name="feed-accept", daemon=True).start()

    def _accept(self) -> None:
        while True:
            conn, _ = self.sock.accept()
            threading.Thread(target=self._serve, args=(conn,), name="feed-conn", daemon=True).start()

    def _serve(self, conn: socket.socket) -> None:
        with conn:
            while True:
                try:
                    msg = read_message(conn)
                except (OSError, ValueError):
                    return
                if msg is None:
                    return
                info, jpeg = msg
                if info.get("end"):
                    self.hub.end(info)
                else:
                    self.hub.frame(info, jpeg)


class Runner:
    """The pipeline subprocess for one clip."""

    def __init__(self, hub: Hub, args: argparse.Namespace, feed_addr: str) -> None:
        self.hub, self.args, self.feed_addr = hub, args, feed_addr
        self.proc: subprocess.Popen | None = None
        self.lock = threading.Lock()
        self.link_dir = Path(tempfile.mkdtemp(prefix="live_clips_"))

    def safe_input(self, clip: Path) -> Path:
        """Clip names with spaces or "!" break the gst-launch pipeline string: run a symlink with
        a plain name instead (the outputs are named after it)."""
        safe = re.sub(r"[^A-Za-z0-9._-]+", "_", clip.stem).strip("_.") or "clip"
        if safe == clip.stem:
            return clip
        link = self.link_dir / f"{safe}.mp4"
        link.unlink(missing_ok=True)
        link.symlink_to(clip)
        return link

    def command(self, clip: Path, realtime: bool, devices: str | None) -> list[str]:
        a = self.args
        cmd = [a.python, "-u", "-m", f"src.runners.{a.runner}", str(clip), "--out", str(a.out),
               "--config", str(a.config), "--live", self.feed_addr]
        if realtime:
            cmd.append("--realtime")
        if a.runner == "dls" and devices in DEVICE_PRESETS:
            return cmd + ["--devices", devices]
        return cmd + shlex.split(a.runner_args)  # "saved": the device split from setup_intel.sh

    def start(self, clip: Path, realtime: bool, devices: str | None) -> None:
        self.stop()
        cmd = self.command(self.safe_input(clip), realtime, devices)
        self.hub.reset({"status": "starting", "clip": clip.name, "realtime": realtime,
                        "devices": devices if self.args.runner == "dls" else "dev runner (CPU)",
                        "runner": self.args.runner, "total": _frame_count(clip),
                        "cmd": " ".join(shlex.quote(c) for c in cmd), "started": time.time()})
        with self.lock:
            self.proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                         bufsize=1, start_new_session=True, cwd=self.args.cwd)
            proc = self.proc
        threading.Thread(target=self._watch, args=(proc,), name="runner-log", daemon=True).start()

    def _watch(self, proc: subprocess.Popen) -> None:
        assert proc.stdout is not None
        for line in proc.stdout:
            line = line.rstrip()
            if line:
                self.hub.add_log(line)
                print(f"  | {line}", flush=True)
        rc = proc.wait()
        with self.lock:
            current = proc is self.proc
        if current:
            status = self.hub.run.get("status")
            self.hub.set_run(status="stopped" if status == "stopping" else ("done" if rc == 0 else "failed"),
                             exit_code=rc, ended=time.time())

    def stop(self) -> None:
        with self.lock:
            proc = self.proc
        if proc is None or proc.poll() is not None:
            return
        self.hub.set_run(status="stopping")
        try:  # SIGINT: gst-launch -e sends EOS, so the MP4 is finalised
            os.killpg(proc.pid, signal.SIGINT)
            proc.wait(timeout=20)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass


def _frame_count(clip: Path) -> int:
    try:
        import cv2

        cap = cv2.VideoCapture(str(clip))
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        cap.release()
        return n
    except Exception:
        return 0


def make_handler(hub: Hub, runner: Runner, clips_dir: Path, args: argparse.Namespace):
    def clips() -> list[str]:
        return sorted(p.name for p in clips_dir.glob("*.mp4"))

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *a: Any) -> None:  # quiet
            pass

        def _json(self, obj: Any, code: int = 200) -> None:
            body = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:  # noqa: N802
            path = urlparse(self.path).path
            try:
                if path == "/":
                    body = INDEX.read_bytes()
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                elif path == "/api/clips":
                    saved = ["saved"] if args.runner_args else []
                    self._json({"clips": clips(), "runner": args.runner, "presets": saved + list(DEVICE_PRESETS),
                                "default_devices": "saved" if saved else args.devices,
                                "saved": args.runner_args})
                elif path == "/live.jpg":
                    self._live(parse_qs(urlparse(self.path).query))
                elif m := re.fullmatch(r"/frame/(\d+)\.jpg", path):  # history: nearest stored frame
                    info, jpeg = hub.history(int(m.group(1)))
                    self._jpeg(jpeg, info, 200 if jpeg else 404)
                elif m := re.fullmatch(r"/info/(\d+)", path):
                    info, _ = hub.history(int(m.group(1)))
                    self._json(info or {}, 200 if info else 404)
                elif path == "/events":
                    self._events()
                elif path.startswith("/clip/"):
                    self._file(clips_dir / Path(unquote(path[len("/clip/"):])).name)
                else:
                    self._json({"error": "not found"}, 404)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def do_POST(self) -> None:  # noqa: N802
            path = urlparse(self.path).path
            n = int(self.headers.get("Content-Length") or 0)
            body = json.loads(self.rfile.read(n) or b"{}")
            if path == "/api/run":
                name = Path(str(body.get("clip", ""))).name
                clip = clips_dir / name
                if name not in clips():
                    self._json({"error": f"unknown clip {name!r}"}, 400)
                    return
                runner.start(clip, bool(body.get("realtime", True)), body.get("devices") or args.devices)
                self._json({"ok": True})
            elif path == "/api/stop":
                threading.Thread(target=runner.stop, daemon=True).start()
                self._json({"ok": True})
            else:
                self._json({"error": "not found"}, 404)

        def _jpeg(self, jpeg: bytes, info: dict[str, Any] | None, code: int = 200) -> None:
            """A frame with its info in the X-Info header (ASCII JSON): one request, one consistent pair."""
            self.send_response(code)
            self.send_header("Content-Type", "image/jpeg")
            self.send_header("Content-Length", str(len(jpeg)))
            self.send_header("Cache-Control", "no-store")
            if info:
                self.send_header("X-Info", json.dumps(info, separators=(",", ":")))
            self.end_headers()
            self.wfile.write(jpeg)

        def _live(self, q: dict[str, list[str]]) -> None:
            """The newest frame after ?after=<frame> of run ?run=<id>; waits up to 10 s for one
            (204 if none came, e.g. the run ended). A new run answers at once."""
            after = int((q.get("after") or ["-1"])[0])
            run_id = (q.get("run") or [""])[0]

            def ready() -> bool:
                if not hub.jpeg:
                    return False
                return str(hub.run.get("started")) != run_id or int(hub.jpeg_info.get("frame", -1)) > after

            with hub.cond:
                hub.cond.wait_for(ready, timeout=10)
                jpeg, info = (hub.jpeg, dict(hub.jpeg_info, run=str(hub.run.get("started")))) if ready() else (b"", None)
            if jpeg:
                self._jpeg(jpeg, info)
            else:
                self.send_response(204)
                self.send_header("Content-Length", "0")
                self.end_headers()

        def _events(self) -> None:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Connection", "close")
            self.end_headers()
            seq, sent_tl, run_id = -1, 0, None
            while True:
                with hub.cond:
                    hub.cond.wait_for(lambda: hub.seq != seq, timeout=15)
                    if hub.seq == seq:
                        msg = None  # keep-alive
                    else:
                        seq = hub.seq
                        if hub.run.get("started") != run_id:  # new run: send the timeline from 0
                            run_id, sent_tl = hub.run.get("started"), 0
                        tl = bytes(hub.timeline[sent_tl:])
                        msg = {"run": dict(hub.run), "info": hub.info, "tl_from": sent_tl,
                               "tl": tl.decode("latin-1"), "log": list(hub.log)[-12:]}
                        sent_tl = len(hub.timeline)
                if msg is None:
                    self.wfile.write(b": ping\n\n")
                else:
                    self.wfile.write(b"data: " + json.dumps(msg).encode() + b"\n\n")
                self.wfile.flush()
                time.sleep(0.03)  # at most ~30 updates/s per client; newer frames replace older ones

        def _file(self, path: Path) -> None:
            """The original clip (for its sound), with Range support so the browser can seek."""
            if not path.is_file():
                self._json({"error": "not found"}, 404)
                return
            size = path.stat().st_size
            start, end = 0, size - 1
            m = re.match(r"bytes=(\d*)-(\d*)", self.headers.get("Range", ""))
            if m and (m.group(1) or m.group(2)):
                if m.group(1):
                    start = int(m.group(1))
                    end = int(m.group(2)) if m.group(2) else end
                else:
                    start = max(0, size - int(m.group(2)))
                self.send_response(206)
                self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
            else:
                self.send_response(200)
            self.send_header("Content-Type", "video/mp4")
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Length", str(end - start + 1))
            self.end_headers()
            with path.open("rb") as f:
                f.seek(start)
                left = end - start + 1
                while left > 0:
                    chunk = f.read(min(left, 1 << 16))
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    left -= len(chunk)

    return Handler


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Live web UI for the emergency-vehicle pipeline",
                                formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    p.add_argument("--host", default="127.0.0.1", help="0.0.0.0 inside Docker")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--clips", type=Path, default=Path("clips"))
    p.add_argument("--out", type=Path, default=Path("out/live"))
    p.add_argument("--config", type=Path, default=Path("config.yaml"))
    p.add_argument("--runner", choices=("dls", "dev"), default="dls",
                   help="dls = DL Streamer (Intel box / Docker), dev = OpenCV + OpenVINO CPU (any machine)")
    p.add_argument("--devices", choices=DEVICE_PRESETS, default="split", help="default dls device preset")
    p.add_argument("--runner-args", default="",
                   help='device flags offered as the "saved" preset (default when given), e.g. the line '
                        'setup_intel.sh writes to .intel_devices: "--detect-device GPU --clip-device NPU ..."')
    p.add_argument("--feed-port", type=int, default=0, help="TCP port the runner streams to (0 = any free)")
    p.add_argument("--python", default=sys.executable)
    p.add_argument("--keep-frames", type=int, default=KEEP_FRAMES,
                   help="frames kept for the timeline per run (JPEGs in a temp folder)")
    a = p.parse_args(argv)
    a.cwd = str(Path(__file__).resolve().parents[2])  # repo root, for `python -m src.runners.*`
    a.out = a.out.resolve()
    a.config = a.config.resolve()
    clips_dir = a.clips.resolve()

    hub = Hub(a.keep_frames)
    feed = FeedReceiver(hub, "127.0.0.1", a.feed_port)
    runner = Runner(hub, a, feed.addr)
    server = ThreadingHTTPServer((a.host, a.port), make_handler(hub, runner, clips_dir, a))
    server.daemon_threads = True
    shown = "localhost" if a.host in ("0.0.0.0", "") else a.host
    print(f"live UI: http://{shown}:{a.port}   runner={a.runner}  clips={clips_dir} "
          f"({len(list(clips_dir.glob('*.mp4')))} mp4)  out={a.out}", flush=True)
    def _term(*_: Any) -> None:  # docker stop / kill: same clean exit as Ctrl+C
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, _term)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        runner.stop()
        hub.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
