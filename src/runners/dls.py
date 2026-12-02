"""DL Streamer runner (Intel Ubuntu box only).

    python -m src.runners.dls clips/input.mp4 --out out/ [--print] [--tracker ours|gvatrack] [--watermark]
    python -m src.runners.dls clips/input.mp4 --devices split            # default: see below
    python -m src.runners.dls clips/input.mp4 --detect-device NPU --clip-device GPU
    python -m src.runners.dls clips/input.mp4 --realtime --live 127.0.0.1:9000   # for src/ui/server.py

--realtime paces the pipeline at the clip's own frame rate, like a live dashcam feed (the callback
waits for each frame's time); --live streams every annotated frame + its info to the web UI
(src/ui/server.py).

Work is split across the Intel laptop's devices (each stage can be overridden):

    stage                     flag              --devices split   cpu     gpu
    decode (H.264 -> frames)  --decode          auto (iGPU*)      cpu     auto
    YOLO vehicle detector     --detect-device   GPU               CPU     GPU
    CLIP emergency classifier --clip-device     NPU               CPU     GPU
    lightbar model (assist)   --lightbar-device NPU               CPU     GPU
    YAMNet siren (audio)      --siren-device    CPU               CPU     CPU
    encode (annotated MP4)    --encoder         vah264enc (iGPU)  sw      vah264enc
    flash logic, tracker, JSON                  CPU (gvapython callback, always)

* auto = decodebin3: picks the iGPU (VA-API) decoder when there is one. The explicit va path
  (vah264dec + vapostproc) was slower on the Core Ultra 7 165U, hung once and changed results.

"config" = keep what config.yaml says. Flash logic and the tracker are small numpy code and stay
on the CPU in the gvapython callback (src/runners/gva_callback.py), same logic as the dev runner.
"""

from __future__ import annotations

import argparse
import json
import shlex
import subprocess
from pathlib import Path

import cv2

from src.config import load_config

CALLBACK = Path(__file__).with_name("gva_callback.py")

# --devices presets: (decode, detect, clip, siren, encoder)
PRESETS = {
    "split": ("auto", "GPU", "NPU", "CPU", "vah264enc"),
    "gpu": ("auto", "GPU", "GPU", "CPU", "vah264enc"),
    "cpu": ("cpu", "CPU", "CPU", "CPU", "sw"),
    "config": ("auto", None, None, None, "vah264enc"),
}
# lightbar model (OpenVINO in the callback, async) per preset; None keeps config.yaml's device
LIGHTBAR_PRESET = {"split": "NPU", "gpu": "GPU", "cpu": "CPU", "config": None}
SW_ENCODER = "openh264enc"  # software H.264 encoder shipped with the DL Streamer image


def _decode(mode: str) -> tuple[list[str], list[str]]:
    """(elements before gvadetect, elements between gvadetect and the Python callback)."""
    to_bgrx = "video/x-raw,format=BGRx"
    if mode == "va":  # iGPU decoder; gvadetect reads the VA surfaces, vapostproc copies to system memory
        return ["parsebin", "vah264dec"], ["vapostproc", to_bgrx]
    if mode == "cpu":
        return ["parsebin", "avdec_h264"], ["videoconvert", to_bgrx]
    return ["decodebin3"], ["videoconvert", to_bgrx]  # auto: let GStreamer pick the decoder


def build_pipeline(video: Path, out_dir: Path, config: Path, fps: float,
                   tracker: str = "ours", watermark: bool = False, device: str | None = None,
                   decode: str = "auto", clip_device: str | None = None, siren_device: str | None = None,
                   encoder: str = "vah264enc", nireq: int = 0, preproc: str = "",
                   queues: bool = True, extra_overrides: dict | None = None,
                   callback: bool = True, lightbar_device: str | None = None,
                   realtime: bool = False, live: str = "") -> str:
    """tracker="ours": our Kalman tracker in the callback (gvadetect must run every frame,
    since the callback can't tell skipped frames from frames without vehicles).
    tracker="gvatrack": Intel's tracker, honours detector.inference_interval.
    watermark: also draw every gvadetect box (debug); the callback draws the alerts itself.
    device / clip_device / siren_device: None keeps config.yaml's device for that model.
    queues: a queue (own thread) between decode, detection, the Python callback and encoding,
    so the iGPU decodes / detects the next frames while the CPU runs the callback.
    encoder="none": no output video (fakesink), to measure what encoding costs.
    callback=False: no Python callback (no JSONL), to measure decode + detection alone.
    extra_overrides: {"section.key": value} applied to config.yaml inside the callback.
    realtime: the callback handles frame N at N / fps seconds after the first one, so the run behaves
    like a live camera; otherwise as fast as the hardware allows.
    live: "host:port" of the web UI's feed (src/ui/server.py); the callback streams frames there."""
    cfg = load_config(config)
    d = cfg.detector
    interval = 1 if tracker == "ours" else d.inference_interval
    out_video = out_dir / f"{video.stem}_annotated.mp4"
    overrides = {k: v for k, v in (("classifier.device", clip_device), ("siren.device", siren_device),
                                    ("lightbar.device", lightbar_device),
                                    ("detector.device", device)) if v}  # detector: only shown on the video
    overrides.update(extra_overrides or {})
    kwarg = json.dumps({"config": str(config), "jsonl": str(out_dir / f"{video.stem}.jsonl"), "fps": fps,
                        "video": str(video), "tracker": tracker, "overrides": overrides, "live": live,
                        "realtime": realtime})
    detect = (f"gvadetect model={d.model_xml} device={device or d.device} inference-interval={interval} "
              f"threshold={d.conf_threshold}")
    if nireq > 0:
        detect += f" nireq={nireq}"
    if preproc and not (preproc.startswith("va") and decode == "auto"):
        # va pre-processing needs VA surfaces; decodebin3 may hand system memory
        detect += f" pre-process-backend={preproc}"
    enc = SW_ENCODER if encoder == "sw" else encoder
    pre, post = _decode(decode)
    q = ["queue"] if queues else []
    return " ! ".join([
        f"filesrc location={shlex.quote(str(video))}",
        *pre,
        *q,
        detect,
        *(["gvatrack tracking-type=short-term-imageless"] if tracker == "gvatrack" else []),
        *q,
        *post,
        *([f"gvapython module={CALLBACK} class=EmergencyCallback kwarg={shlex.quote(kwarg)}"] if callback else []),
        *q,
        "gvafpscounter",
        *(["gvawatermark"] if watermark else []),
        *(["fakesink sync=false"] if encoder == "none" else [
            "videoconvert",
            enc,
            "h264parse",
            "mp4mux fragment-duration=1000",  # fragmented MP4: still playable if the run is cut short
            f"filesink location={shlex.quote(str(out_video))}",
        ]),
    ])


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Emergency vehicle detection (DL Streamer runner)",
                                formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    p.add_argument("video", type=Path)
    p.add_argument("--out", type=Path, default=Path("out"))
    p.add_argument("--config", type=Path, default=Path("config.yaml"))
    p.add_argument("--print", action="store_true", help="print the gst-launch pipeline and exit")
    p.add_argument("--tracker", choices=("ours", "gvatrack"), default="ours",
                   help="ours = Kalman tracker in the callback (default, as the dev runner); gvatrack = Intel's")
    p.add_argument("--watermark", action="store_true", help="also draw every detection (gvawatermark)")
    p.add_argument("--devices", choices=tuple(PRESETS), default="split",
                   help="device preset for all stages (table above); single flags below override it")
    p.add_argument("--decode", choices=("auto", "va", "cpu"), help="H.264 decoding: va = iGPU, cpu = software")
    p.add_argument("--detect-device", "--device", dest="detect_device",
                   help="YOLO (gvadetect): GPU / NPU / CPU / AUTO")
    p.add_argument("--clip-device", help="CLIP classifier (OpenVINO in the callback): NPU / GPU / CPU")
    p.add_argument("--siren-device", help="YAMNet siren model: CPU / GPU / NPU")
    p.add_argument("--lightbar-device", help="lightbar model (assist, async in the callback): NPU / GPU / CPU; "
                   "falls back to CPU if the device is missing or fails")
    p.add_argument("--encoder", help="vah264enc (iGPU), sw (openh264enc), none (no video, for timing) "
                                     "or any GStreamer H.264 encoder")
    p.add_argument("--nireq", type=int, default=0, help="parallel inference requests in gvadetect (0 = default)")
    p.add_argument("--preproc", default="", help="gvadetect pre-process-backend, e.g. va / va-surface-sharing / opencv")
    p.add_argument("--no-queue", action="store_true",
                   help="no queues between stages (all in one thread; for comparing FPS)")
    p.add_argument("--no-callback", action="store_true",
                   help="no Python callback: decode + detection only (timing ceiling, no JSONL)")
    p.add_argument("--realtime", action="store_true",
                   help="process at the clip's own frame rate (like a live camera) instead of as fast as possible")
    p.add_argument("--live", default="", metavar="HOST:PORT",
                   help="stream annotated frames + info to the web UI (python -m src.ui.server)")
    p.add_argument("--set", action="append", default=[], metavar="SECTION.KEY=VALUE",
                   help="override config.yaml in the callback, e.g. classifier.parallel_passes=false")
    a = p.parse_args(argv)
    import yaml

    extra = {k: yaml.safe_load(v) for k, v in (x.split("=", 1) for x in a.set)}

    decode, det, clip, siren, enc = PRESETS[a.devices]
    decode = a.decode or decode
    det = a.detect_device or det
    clip = a.clip_device or clip
    siren = a.siren_device or siren
    lightbar = a.lightbar_device or LIGHTBAR_PRESET[a.devices]
    enc = a.encoder or enc

    cap = cv2.VideoCapture(str(a.video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    cap.release()

    a.out.mkdir(parents=True, exist_ok=True)
    pipeline = build_pipeline(a.video, a.out, a.config, fps, a.tracker, a.watermark, det,
                              decode, clip, siren, enc, a.nireq, a.preproc, not a.no_queue,
                              extra, not a.no_callback, lightbar_device=lightbar,
                              realtime=a.realtime, live=a.live)
    print(f"devices: decode={decode} yolo={det or 'config'} clip={clip or 'config'} lightbar={lightbar or 'config'} "
          f"siren={siren or 'config'} encode={enc}", flush=True)
    if a.print:
        print(f"gst-launch-1.0 -e {pipeline}")
        return 0
    proc = subprocess.Popen(["gst-launch-1.0", "-e", *shlex.split(pipeline)])
    while True:
        try:
            return proc.wait()
        except KeyboardInterrupt:  # gst-launch -e got the same Ctrl+C: wait while it sends EOS, so the
            continue               # MP4 is finalised and the callback closes (flushes) the JSONL


if __name__ == "__main__":
    raise SystemExit(main())
