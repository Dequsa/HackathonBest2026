"""Live web UI: feed wire format, callback -> server stream, real-time pipeline, server state."""

from __future__ import annotations

import json
import socket
import threading
import urllib.request
from argparse import Namespace
from http.server import ThreadingHTTPServer
from pathlib import Path

import cv2
import numpy as np

from src.runners.dls import build_pipeline
from src.runners.gva_callback import EmergencyCallback
from src.ui.feed import LiveFeed, pack, read_message
from src.ui.server import Hub, Runner, make_handler
from tests.test_gva_callback import FPS, config, run


def _collect(server: socket.socket, out: list) -> None:
    conn, _ = server.accept()
    with conn:
        while (msg := read_message(conn)) is not None:
            out.append(msg)


def test_pack_and_read_roundtrip() -> None:
    a, b = socket.socketpair()
    a.sendall(pack({"frame": 3, "active": True}, b"\xff\xd8jpeg") + pack({"end": True}, b""))
    a.close()
    assert read_message(b) == ({"frame": 3, "active": True}, b"\xff\xd8jpeg")
    assert read_message(b) == ({"end": True}, b"")
    assert read_message(b) is None


def test_callback_streams_annotated_frames_and_info(tmp_path: Path) -> None:
    server = socket.create_server(("127.0.0.1", 0))
    got: list = []
    t = threading.Thread(target=_collect, args=(server, got))
    t.start()
    out = tmp_path / "x.jsonl"
    cb = EmergencyCallback(config(tmp_path, classifier=False), str(out), FPS, tracker="ours",
                           live=f"127.0.0.1:{server.getsockname()[1]}")
    run(cb, n=60)
    cb.live.close({"frames": cb.idx, "first_alert": cb.hud.first_alert})
    t.join(timeout=10)
    server.close()

    frames, end = got[:-1], got[-1][0]
    assert end["end"] and end["frames"] == 60
    assert 1 <= len(frames) <= 60  # older frames may be dropped while the sender is busy, never blocks
    recs = [json.loads(line) for line in out.read_text().splitlines()]
    info, jpeg = frames[-1]
    assert info["record"] == recs[info["frame"]]  # the panel shows exactly the JSONL line of that frame
    assert info["active"] == recs[info["frame"]]["emergency_active"]
    assert info["size"] == [640, 360]
    img = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
    assert img is not None and img.shape[2] == 3


def test_feed_without_server_is_off_and_harmless() -> None:
    s = socket.create_server(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()  # nothing listens there now
    feed = LiveFeed(f"127.0.0.1:{port}")
    assert not feed.on
    feed.publish(np.zeros((10, 10, 3), np.uint8), {"frame": 0})
    feed.close()


def test_realtime_and_live_go_to_the_callback() -> None:
    p = build_pipeline(Path("a.mp4"), Path("out"), Path("config.yaml"), 30.0, realtime=True, live="127.0.0.1:9")
    assert '"live": "127.0.0.1:9"' in p and '"realtime": true' in p
    assert "identity" not in p  # paced in the callback (src/fps.py Pacer)
    assert '"realtime": false' in build_pipeline(Path("a.mp4"), Path("out"), Path("config.yaml"), 30.0)


def test_pacer_runs_at_clip_speed_and_catches_up_after_slow_frames() -> None:
    import time

    from src.fps import Pacer

    pacer = Pacer(100.0)
    t = time.perf_counter()
    for i in range(5):
        pacer.wait(i)
    assert 0.035 <= time.perf_counter() - t < 0.2  # frame 4 at 40 ms
    time.sleep(0.1)  # a slow frame: 5..13 are already due, no waiting until the schedule is met again
    t2 = time.perf_counter()
    for i in range(5, 14):
        pacer.wait(i)
    assert time.perf_counter() - t2 < 0.03


def test_hub_keeps_history_for_the_timeline() -> None:
    hub = Hub(keep_frames=3)
    hub.reset({"status": "starting"})
    for i in (0, 1, 3, 4, 5):  # frame 2 dropped by the feed
        hub.frame({"frame": i, "t": i / 30, "active": i >= 4}, f"j{i}".encode())
    assert hub.history(5)[1] == b"j5" and hub.history(99)[1] == b"j5"
    assert hub.stored == [3, 4, 5]  # only the newest keep_frames JPEGs stay
    assert hub.history(2)[1] == b"j3"  # before the oldest kept frame: the oldest kept
    hub.close()


def test_hub_timeline_and_realtime_lag() -> None:
    hub = Hub()
    hub.reset({"status": "starting"})
    hub.frame({"frame": 0, "t": 0.0, "active": False}, b"j0")
    hub.frame({"frame": 2, "t": 2 / 30, "active": True}, b"")  # frame 1 not received: stays 0
    assert bytes(hub.timeline) == b"\x01\x00\x02"
    assert hub.run["status"] == "running" and hub.jpeg == b"j0"  # empty jpeg keeps the last picture
    assert abs(hub.info["lag"]) < 0.5
    hub.close()


def test_clip_names_with_spaces_run_through_a_plain_symlink(tmp_path: Path) -> None:
    clip = tmp_path / "FAST AMBULANCE!.mp4"
    clip.write_bytes(b"x")
    r = Runner(Hub(), Namespace(), "127.0.0.1:1")
    link = r.safe_input(clip)
    assert link.name == "FAST_AMBULANCE.mp4" and link.resolve() == clip.resolve()
    plain = tmp_path / "pos_uk.mp4"
    assert r.safe_input(plain) == plain


def test_http_lists_clips_and_serves_the_latest_frame(tmp_path: Path) -> None:
    (tmp_path / "a.mp4").write_bytes(b"x")
    hub = Hub()
    args = Namespace(runner="dls", devices="split", runner_args="--detect-device GPU")
    hub.reset({"status": "starting"})
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(hub, Runner(hub, args, "127.0.0.1:1"), tmp_path, args))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{httpd.server_address[1]}"
    try:
        clips = json.load(urllib.request.urlopen(base + "/api/clips"))
        assert clips["clips"] == ["a.mp4"] and clips["runner"] == "dls"
        assert clips["presets"][0] == clips["default_devices"] == "saved"  # setup_intel.sh split first
        hub.frame({"frame": 0, "t": 0.0, "active": True}, b"\xff\xd8x")
        run = str(hub.run.get("started"))
        res = urllib.request.urlopen(f"{base}/live.jpg?after=-1&run={run}")
        assert res.read() == b"\xff\xd8x" and json.loads(res.headers["X-Info"])["frame"] == 0  # picture + its info
        assert b"akcja-spucha live" in urllib.request.urlopen(base + "/").read()
        hub.frame({"frame": 1, "t": 1 / 30, "active": False}, b"\xff\xd8y")
        res = urllib.request.urlopen(f"{base}/live.jpg?after=0&run={run}")  # waits for the next frame
        assert res.read() == b"\xff\xd8y" and json.loads(res.headers["X-Info"])["frame"] == 1
        res = urllib.request.urlopen(base + "/frame/0.jpg")  # timeline history
        assert res.read() == b"\xff\xd8x" and json.loads(res.headers["X-Info"])["frame"] == 0
        assert json.load(urllib.request.urlopen(base + "/info/1"))["frame"] == 1
    finally:
        httpd.shutdown()
        hub.close()


def test_saved_device_flags_only_apply_to_the_saved_preset() -> None:
    args = Namespace(python="python3", runner="dls", out=Path("out"), config=Path("config.yaml"),
                     runner_args="--detect-device GPU --clip-device NPU")
    r = Runner(Hub(), args, "127.0.0.1:1")
    saved = r.command(Path("a.mp4"), True, "saved")
    assert saved[-4:] == ["--detect-device", "GPU", "--clip-device", "NPU"] and "--realtime" in saved
    cpu = r.command(Path("a.mp4"), False, "cpu")
    assert cpu[-2:] == ["--devices", "cpu"] and "--clip-device" not in cpu and "--realtime" not in cpu


def _stream(tmp_path: Path, classifier: bool) -> list:
    import time

    from tests.test_gva_callback import CAR, Frame, Roi, bgrx

    server = socket.create_server(("127.0.0.1", 0))
    got: list = []
    t = threading.Thread(target=_collect, args=(server, got))
    t.start()
    cb = EmergencyCallback(config(tmp_path, classifier=classifier), str(tmp_path / "x.jsonl"), FPS,
                           tracker="ours", live=f"127.0.0.1:{server.getsockname()[1]}")
    for i in range(60):
        cb.process_frame(Frame(bgrx((i // 5) % 2 == 0), [Roi(CAR)]))
        time.sleep(0.005)  # let the feed send each frame (it drops frames when busy)
    cb.live.close()
    t.join(timeout=10)
    server.close()
    return [info for info, _ in got if not info.get("end")]


def test_alerting_vehicle_comes_with_its_explanation(tmp_path: Path) -> None:
    infos = _stream(tmp_path, classifier=False)
    last = next(i for i in reversed(infos) if i["active"])
    tid = str(last["vehicles"][0]["id"])
    d = last["details"][tid]
    assert d["alerting"] and d["box"] == last["vehicles"][0]["box"] and d["roof_band"] is not None
    assert d["blue"]["flashing"] and all(c["ok"] for c in d["blue"]["checks"])  # every blue check passed
    assert d["rule"].startswith("flash logic only") and "clip" not in d
    assert len(d["series"]["roof"]) >= 8  # the light history behind the verdict
    json.dumps(last)  # plain JSON (goes into the X-Info header)


def test_classifier_explanation_names_the_clip_rule(tmp_path: Path) -> None:
    infos = _stream(tmp_path, classifier=True)
    details = [d for i in infos for d in i["details"].values()]
    for d in details:  # the plain synthetic box is a CLIP suspect at most, never an alert
        assert "clip" in d and d["rule"] and d["clip"]["high"] > d["clip"]["low"]
    assert not any(i["active"] for i in infos)
