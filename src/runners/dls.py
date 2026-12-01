"""DL Streamer runner: the main pipeline. Runs inside the Docker image (./run.sh) or on an Intel
box with DL Streamer installed.

    python -m src.runners.dls clips/input.mp4 --out out/ [--print]

    filesrc ! decodebin3 name=dec                           decode (VA-API on the iGPU if present)

    video:  dec.video_0 ! queue
      ! gvadetect  (YOLO11 IR, detector.device)             vehicle boxes, every inference_interval
      ! queue ! [gvatrack]                                  dls.tracker: gvatrack (else ours, below)
      ! vapostproc|videoconvert ! BGRx
      ! gvapython  (src/runners/gva_callback.py)            Kalman tracking, siren, flash x CLIP,
                                                            JSONL, overlay  (src/pipeline.py)
      ! gvafpscounter ! queue ! videoconvert
      ! vah264enc|openh264enc|avenc_mpeg4 ! mp4mux ! filesink

    audio:  dec.audio_0 ! queue ! audioresample ! audioconvert ! 16 kHz mono S16 ! audiomixer
      ! gvaaudiodetect (YAMNet, siren.device, every siren.hop_s)   siren score per 1 s window
      ! gvapython  (src/runners/gva_audio_callback.py)      siren on/off -> src/audio/live.BOARD
      ! fakesink

Both branches run concurrently in one process; the video callback reads the siren state the
audio callback publishes (only windows that ended before the frame). No audio track, or siren
disabled: the audio branch is left out.

gst-launch-1.0 runs as a child process with one argv entry per pipeline token; values with
spaces or quotes (clip names, the gvapython kwarg JSON) are quoted in GStreamer's own syntax.
"""

from __future__ import annotations

import argparse
import json
import shlex
import subprocess
import sys
import tempfile
from pathlib import Path

from src.audio.decode import probe_audio
from src.config import Config, load_config

CALLBACK = Path(__file__).with_name("gva_callback.py")
AUDIO_CALLBACK = Path(__file__).with_name("gva_audio_callback.py")
ENCODERS = ("vah264enc", "openh264enc", "avenc_mpeg4")


def has_element(name: str) -> bool:
    """Is this GStreamer element installed (and usable on this machine)?"""
    import gi

    gi.require_version("Gst", "1.0")
    from gi.repository import Gst

    Gst.init(None)
    return Gst.ElementFactory.find(name) is not None


def pick_encoder(cfg: Config) -> str:
    if cfg.dls.encoder != "auto":
        return cfg.dls.encoder
    for name in ENCODERS:
        if has_element(name):
            return name
    raise RuntimeError(f"no H.264/MPEG-4 encoder found (tried {', '.join(ENCODERS)})")


def encoder_chain(name: str, kbps: int) -> str:
    if name == "vah264enc":
        return "vah264enc ! h264parse"
    if name == "openh264enc":
        return f"openh264enc bitrate={kbps * 1000} rate-control=bitrate ! h264parse"
    if name == "avenc_mpeg4":
        return f"avenc_mpeg4 bitrate={kbps * 1000}"
    raise ValueError(f"unknown dls.encoder {name!r} (use auto or one of {ENCODERS})")


def convert_chain(cfg: Config) -> str:
    mode = cfg.dls.convert
    if mode == "auto":
        mode = "vapostproc" if has_element("vapostproc") else "videoconvert"
    return f"{mode} ! video/x-raw,format=BGRx"


def gst_quote(value: str) -> str:
    """A property value in gst-launch syntax: double-quoted, backslash-escaped."""
    return '"' + value.replace("\\", "\\\\").replace('"', '\\"') + '"'


def siren_model_proc(cfg: Config) -> dict:
    """gvaaudiodetect model-proc listing only the siren classes: one event per window whose
    confidence is the highest siren-class score."""
    import csv

    with open(cfg.siren.labels_csv, newline="", encoding="utf-8") as f:
        names = [r[2] for r in list(csv.reader(f))[1:]]
    missing = [c for c in cfg.siren.classes if c not in names]
    if missing:
        raise ValueError(f"siren.classes not in {cfg.siren.labels_csv}: {missing}")
    return {"json_schema_version": "2.2.0", "input_preproc": [], "output_postproc": [{
        "layer_name": "output", "converter": "audio_labels",
        "labels": [{"index": names.index(c), "label": c, "threshold": 0.0} for c in cfg.siren.classes],
    }]}


def audio_branch(cfg: Config, model_proc: Path, config: Path) -> list[list[str]]:
    s = cfg.siren
    return [
        ["queue"],
        ["audioresample"],
        ["audioconvert"],
        ["audio/x-raw,channels=1,format=S16LE,rate=16000"],
        ["audiomixer", "output-buffer-duration=100000000"],  # steady 100 ms buffers
        ["gvaaudiodetect", f"model={Path(s.gva_model_xml).resolve()}", f"model-proc={model_proc}",
         f"device={s.device}", f"sliding-window={s.hop_s}", "threshold=0"],
        ["gvapython", f"module={AUDIO_CALLBACK}", "class=SirenCallback",
         f"kwarg={gst_quote(json.dumps({'config': str(config)}))}"],
        ["fakesink", "sync=false", "async=false"],
    ]


def _chain(stages: list[list[str]]) -> list[str]:
    out: list[str] = []
    for i, stage in enumerate(stages):
        if i:
            out.append("!")
        out += stage
    return out


def pipeline_argv(cfg: Config, encoder: str, video: Path, out_video: Path, kwarg: dict,
                  audio: list[list[str]] | None = None) -> list[str]:
    """gst-launch-1.0 arguments: elements and their properties, "!" between elements, one
    branch per decodebin3 output (video always, audio when given)."""
    d, dls = cfg.detector, cfg.dls
    detect = ["gvadetect", f"model={Path(d.model_xml).resolve()}", f"device={d.device}",
              f"inference-interval={d.inference_interval}", f"threshold={d.conf_threshold}",
              f"nireq={dls.nireq}"]
    if dls.pre_process_backend:
        detect.append(f"pre-process-backend={dls.pre_process_backend}")
    stages: list[list[str]] = [["queue"], detect, ["queue"]]
    if dls.tracker == "gvatrack":
        stages.append(["gvatrack", f"tracking-type={dls.gvatrack_type}"])
    elif dls.tracker != "kalman":
        raise ValueError(f"dls.tracker must be kalman or gvatrack, not {dls.tracker!r}")
    stages += [shlex.split(part) for part in convert_chain(cfg).split(" ! ")]
    stages += [
        ["gvapython", f"module={CALLBACK}", "class=EmergencyCallback",
         f"kwarg={gst_quote(json.dumps(kwarg))}"],
        ["gvafpscounter"],
        ["queue"],
        ["videoconvert"],
    ]
    stages += [shlex.split(part) for part in encoder_chain(encoder, dls.bitrate_kbps).split(" ! ")]
    stages += [["mp4mux"], ["filesink", f"location={gst_quote(str(out_video))}"]]

    argv = ["gst-launch-1.0", "-e", "filesrc", f"location={gst_quote(str(video))}", "!", "decodebin3", "name=dec"]
    argv += ["dec.video_0", "!"] + _chain(stages)
    if audio:
        argv += ["dec.audio_0", "!"] + _chain(audio)
    return argv


def video_fps(video: Path) -> float:
    import cv2

    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    cap.release()
    return fps


def summarize(jsonl: Path, fps: float) -> str:
    """Per-clip KPIs from the JSONL: frames, alert frames, first alert (TTAL)."""
    frames = alerts = 0
    first: int | None = None
    with open(jsonl, encoding="utf-8") as f:
        for i, line in enumerate(f):
            frames += 1
            if json.loads(line)["emergency_active"]:
                alerts += 1
                first = i if first is None else first
    ttal = f" ({first / fps:.2f} s)" if first is not None else ""
    return f"frames={frames} alert_frames={alerts} first_alert_frame={first}{ttal}"


def run(video: Path, out_dir: Path, config: Path, print_only: bool = False, validate: bool = True) -> int:
    cfg = load_config(config)
    if not video.is_file():
        print(f"Cannot open {video}", file=sys.stderr)
        return 1
    out_dir.mkdir(parents=True, exist_ok=True)
    out_video = out_dir / f"{video.stem}_annotated.mp4"
    out_json = out_dir / f"{video.stem}.jsonl"
    fps = video_fps(video)
    audio, siren_note = None, "siren: off"
    if not (cfg.siren.enabled and cfg.audio.enabled):
        siren_note = "siren: disabled in config"
    elif not Path(cfg.siren.gva_model_xml).exists():
        siren_note = f"siren: off ({cfg.siren.gva_model_xml} missing; run scripts/export_yamnet.py)"
    elif probe_audio(video) is None:
        siren_note = "siren: off (no audio track)"
    else:
        proc = Path(tempfile.gettempdir()) / "yamnet_siren_proc.json"
        proc.write_text(json.dumps(siren_model_proc(cfg)))
        audio = audio_branch(cfg, proc, config)
        siren_note = f"siren: live audio branch (gvaaudiodetect YAMNet on {cfg.siren.device}, every {cfg.siren.hop_s} s)"
    kwarg = {"config": str(config), "jsonl": str(out_json), "fps": fps,
             "validate": validate, "live_audio": audio is not None}
    encoder = pick_encoder(cfg)
    argv = pipeline_argv(cfg, encoder, video, out_video, kwarg, audio)
    if print_only:
        print(shlex.join(argv))
        return 0

    print(f"dls: detector {cfg.detector.device}, tracker {cfg.dls.tracker}, encoder {encoder}\n{siren_note}",
          file=sys.stderr, flush=True)
    rc = subprocess.call(argv)
    if rc != 0:
        print(f"gst-launch-1.0 exited with code {rc}", file=sys.stderr)
        return rc
    print(summarize(out_json, fps))
    print(f"video: {out_video}\njsonl: {out_json}")
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Emergency vehicle detection (DL Streamer runner)")
    p.add_argument("video", type=Path, help="input MP4")
    p.add_argument("--out", type=Path, default=Path("out"))
    p.add_argument("--config", type=Path, default=Path("config.yaml"))
    p.add_argument("--no-validate", action="store_true", help="skip per-frame schema validation")
    p.add_argument("--print", action="store_true", help="print the gst-launch command and exit")
    a = p.parse_args(argv)
    return run(a.video, a.out, a.config, a.print, not a.no_validate)


if __name__ == "__main__":
    raise SystemExit(main())
