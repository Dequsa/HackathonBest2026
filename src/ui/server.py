"""Local web UI: pick a clip, watch the annotated stream, alerts and per-frame JSON live.

    uv run python -m src.ui.server            # then open http://127.0.0.1:8765

Stdlib `http.server` + OpenCV (already a dependency). Frontend is one HTML file, no build step.
The worker runs the same `EmergencyPipeline` as the dev runner and writes the JSONL to out/.
"""

from __future__ import annotations

import argparse
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import cv2

from src.config import load_config
from src.detect.lightbar import open_lightbar_stage
from src.detect.yolo import YoloDetector
from src.fps import FpsMeter
from src.output import JsonlWriter, build_record
from src.audio.listener import open_siren_listener
from src.flash import FlashState, analyze_frame, prune
from src.output import annotate
from src.tracking import IouTracker
from src.ui.explain import explain

ROOT = Path(__file__).resolve().parents[2]
INDEX = Path(__file__).with_name("index.html")
TIMELINE_MAX = 4000


class Job:
    """One analysis run in a background thread; the HTTP handlers only read its state."""

    def __init__(self, video: Path, config_path: Path, out_dir: Path, realtime: bool) -> None:
        self.video, self.config_path, self.out_dir, self.realtime = video, config_path, out_dir, realtime
        self.lock = threading.Lock()
        self.stop_flag = threading.Event()
        self.pause_flag = threading.Event()  # set = hold on the current frame, models and history kept
        self.jpeg: bytes = b""
        self.state: dict = {"status": "starting", "clip": video.name, "frame": 0, "total": 0, "fps": 0.0,
                            "emergency_active": False, "first_alert_frame": None, "first_alert_s": None,
                            "alert_frames": 0, "record": {"emergency_active": False, "vehicles": []}, "why": None,
                            "timeline": [], "error": None, "src_fps": 0.0, "size": [0, 0]}
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _set(self, **kw) -> None:
        with self.lock:
            self.state.update(kw)

    def _run(self) -> None:
        try:
            cfg = load_config(self.config_path)
            cap = cv2.VideoCapture(str(self.video))
            if not cap.isOpened():
                raise RuntimeError(f"Cannot open {self.video.name}")
            src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
            w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            self._set(total=int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), src_fps=src_fps, size=[w, h],
                      status="loading models")
            detector = YoloDetector(cfg.detector)
            listener, _ = open_siren_listener(self.video, cfg)
            lightbar, _ = open_lightbar_stage(cfg.lightbar)  # assist model on vehicle crops (NPU)
            tracker = IouTracker(cfg.tracker, frame_size=(w, h))
            state, decider = FlashState(), None
            if cfg.classifier.enabled:  # flash x CLIP "is it an emergency vehicle?"
                from src.classify.decision import EmergencyDecider

                decider = EmergencyDecider(cfg, src_fps)
            meter, fps, idx, t0 = FpsMeter(), None, 0, time.perf_counter()
            first_alert, alerts = None, 0
            self._set(status="running")
            with JsonlWriter(self.out_dir / f"{self.video.stem}.jsonl") as jw:
                while not self.stop_flag.is_set():
                    if self.pause_flag.is_set():
                        self._set(status="paused")
                        while self.pause_flag.is_set() and not self.stop_flag.is_set():
                            time.sleep(0.05)
                        if self.stop_flag.is_set():
                            break
                        # restart FPS window and pacing so the pause doesn't count as slow frames
                        meter, t0 = FpsMeter(), time.perf_counter() - idx / src_fps
                        self._set(status="running")
                    ok, frame = cap.read()
                    if not ok:
                        break
                    if idx % cfg.detector.inference_interval == 0:
                        boxes, ids = tracker.update([d.box for d in detector(frame)])
                    else:
                        boxes, ids = tracker.predict()
                    siren = listener.heard_at((idx + 1) / src_fps) if listener else False
                    hints = lightbar.hints() if lightbar else None  # assist answers so far (non-blocking)
                    if decider is not None:
                        result = decider.step(frame, boxes, ids, siren=siren, hints=hints)
                    else:
                        result = analyze_frame(frame, boxes, ids, state, src_fps, cfg.flash, siren=siren,
                                               hints=hints, lb_cfg=cfg.lightbar if lightbar else None)
                        prune(state, cfg.tracker.max_missed_frames)
                    if lightbar:  # async: the NPU works on these crops while we draw and encode
                        lightbar.submit(frame, result.all_tracks, idx)
                        lightbar.prune(decider.blue_state.tracks if decider is not None else state.tracks)
                    record = build_record(result)
                    jw.write(record)
                    # explain before drawing, so the crops are the clean frame
                    why = explain(frame, result, decider.blue_state if decider else state, cfg.flash,
                                  decider.p if decider else None)
                    if result.emergency_active:
                        alerts += 1
                        first_alert = idx if first_alert is None else first_alert
                    annotate(frame, result, fps if cfg.output.fps_overlay else None, cfg.output.draw_all_tracks)
                    if decider is not None:
                        decider.draw(frame)
                    fps = meter.tick()
                    idx += 1
                    ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
                    with self.lock:
                        if ok:
                            self.jpeg = buf.tobytes()
                        tl = self.state["timeline"]
                        if len(tl) < TIMELINE_MAX:
                            tl.append(int(result.emergency_active))
                        self.state.update(frame=idx, fps=round(fps or 0.0, 1), record=record, why=why,
                                          emergency_active=result.emergency_active, alert_frames=alerts,
                                          first_alert_frame=first_alert,
                                          first_alert_s=None if first_alert is None else round(first_alert / src_fps, 2))
                    if self.realtime:  # pace to the source frame rate so it plays like video
                        delay = idx / src_fps - (time.perf_counter() - t0)
                        if delay > 0:
                            time.sleep(delay)
            cap.release()
            if listener:
                listener.close()
            if lightbar:
                lightbar.close()
            self._set(status="stopped" if self.stop_flag.is_set() else "done")
        except Exception as e:  # surface to the UI instead of dying silently
            self._set(status="error", error=f"{type(e).__name__}: {e}")


class App:
    def __init__(self, clips: Path, out: Path, config: Path) -> None:
        self.clips, self.out, self.config = clips, out, config
        self.job: Job | None = None

    def start(self, name: str, realtime: bool) -> None:
        video = (self.clips / Path(name).name)  # basename only: no path traversal
        if not video.is_file():
            raise FileNotFoundError(name)
        self.stop()
        self.out.mkdir(parents=True, exist_ok=True)
        self.job = Job(video, self.config, self.out, realtime)

    def pause(self, on: bool) -> None:
        if self.job and self.job.thread.is_alive():
            (self.job.pause_flag.set if on else self.job.pause_flag.clear)()

    def stop(self) -> None:
        if self.job and self.job.thread.is_alive():
            self.job.stop_flag.set()
            self.job.thread.join(timeout=5)


def make_handler(app: App) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args) -> None:  # quiet
            pass

        def _send(self, code: int, body: bytes, ctype: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, obj, code: int = 200) -> None:
            self._send(code, json.dumps(obj).encode(), "application/json")

        def do_GET(self) -> None:
            path = urlparse(self.path).path
            if path == "/":
                self._send(200, INDEX.read_bytes(), "text/html; charset=utf-8")
            elif path == "/api/clips":
                files = sorted(p.name for p in app.clips.glob("*.mp4"))
                self._json({"clips": files})
            elif path == "/api/state":
                j = app.job
                if j is None:
                    return self._json({"status": "idle"})
                with j.lock:
                    self._json(j.state)
            elif path == "/stream":
                self._stream()
            elif path == "/frame.jpg":  # latest frame; for browsers that don't draw the MJPEG stream
                j = app.job
                jpeg = j.jpeg if j else b""
                self._send(200, jpeg, "image/jpeg") if jpeg else self._send(204, b"", "image/jpeg")
            else:
                self._send(404, b"not found", "text/plain")

        def _stream(self) -> None:
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=f")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            last = None
            try:
                while True:
                    j = app.job
                    jpeg = j.jpeg if j else b""
                    if jpeg and jpeg is not last:
                        last = jpeg
                        self.wfile.write(b"--f\r\nContent-Type: image/jpeg\r\nContent-Length: "
                                         + str(len(jpeg)).encode() + b"\r\n\r\n" + jpeg + b"\r\n")
                    time.sleep(0.03)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def do_POST(self) -> None:
            url = urlparse(self.path)
            n = int(self.headers.get("Content-Length") or 0)
            if url.path == "/api/run":
                body = json.loads(self.rfile.read(n) or b"{}")
                try:
                    app.start(body.get("clip", ""), bool(body.get("realtime", True)))
                except FileNotFoundError:
                    return self._json({"error": "clip not found"}, 404)
                self._json({"ok": True})
            elif url.path == "/api/stop":
                app.stop()
                self._json({"ok": True})
            elif url.path in ("/api/pause", "/api/resume"):  # stop button: hold / continue the same run
                app.pause(url.path == "/api/pause")
                self._json({"ok": True})
            elif url.path == "/api/upload":  # raw body = mp4 bytes, ?name=foo.mp4
                name = Path(parse_qs(url.query).get("name", ["upload.mp4"])[0]).name
                if not name.lower().endswith(".mp4"):
                    return self._json({"error": "mp4 only"}, 400)
                app.clips.mkdir(exist_ok=True)
                with open(app.clips / name, "wb") as f:
                    left = n
                    while left > 0:
                        chunk = self.rfile.read(min(1 << 20, left))
                        if not chunk:
                            break
                        f.write(chunk)
                        left -= len(chunk)
                self._json({"ok": True, "name": name})
            else:
                self._send(404, b"not found", "text/plain")

    return Handler


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Lightweight web UI for emergency vehicle detection")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--clips", type=Path, default=ROOT / "clips")
    p.add_argument("--out", type=Path, default=ROOT / "out")
    p.add_argument("--config", type=Path, default=ROOT / "config.yaml")
    a = p.parse_args(argv)
    app = App(a.clips, a.out, a.config)
    srv = ThreadingHTTPServer((a.host, a.port), make_handler(app))
    srv.daemon_threads = True
    print(f"UI: http://{a.host}:{a.port}")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        app.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
