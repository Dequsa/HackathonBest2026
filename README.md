# akcja-spucha

Real-time **active emergency vehicle detection** on dashcam video, running locally on Intel hardware via OpenVINO (Edge AI Challenge hackathon). See [CLAUDE.md](CLAUDE.md) for requirements, scoring and design.

Working with an AI agent? Start at [AGENTS.md](AGENTS.md) (operating protocol, delegation rules, role briefs in `docs/agents/`) and [docs/STATUS.md](docs/STATUS.md) (what works, what is broken, what is next).

## Main pipeline: DL Streamer in Docker

```bash
./run.sh clips/input.mp4                 # builds the image on first use -> out/<name>_annotated.mp4 + .jsonl
./run.sh clips/input.mp4 --out results/  # other output folder
./run.sh clips/input.mp4 --print         # show the gst-launch-1.0 command
./run.sh --build                         # rebuild the image (after changing models/)
```

```
filesrc ! decodebin3 name=dec
  video: dec. ! gvadetect (YOLO11) ! [gvatrack] ! gvapython (tracking, flash x CLIP, JSONL, overlay)
              ! gvafpscounter ! encoder ! mp4mux ! filesink
  audio: dec. ! 16 kHz mono ! gvaaudiodetect (YAMNet, every 0.5 s) ! gvapython (siren on/off) ! fakesink
```
Both branches run live in one process: each video frame uses the siren state from audio windows that ended before it (`src/audio/live.py`). Clips without audio simply have no audio branch.
Image: `intel/dlstreamer:2026.2.0-ubuntu24` + PyYAML (see `Dockerfile`). `config.yaml` and `src/` are mounted, so edits apply without a rebuild; `models/` is baked in.
On Linux the iGPU (`/dev/dri`) and NPU (`/dev/accel`) are passed through when present (set `detector.device: GPU`); the encoder becomes `vah264enc`. On a Mac it runs under x86 emulation: CPU only, ~6 fps, fine for checking it works. DL Streamer settings: `dls:` in `config.yaml`.

## Dev runner (macOS / any CPU, no Docker)

Same detection logic (`src/pipeline.py`), OpenCV decode/encode instead of GStreamer. For tuning on a laptop:

```bash
uv sync
uv run python -m src.runners.dev clips/input.mp4 --out out/
```

The YOLO11n models (OpenVINO INT8 + FP16) are in `models/`, so no PyTorch is needed. To re-export them: `uv run --extra export python scripts/export_model.py --weights yolo11n.pt`. They're derived from [Ultralytics YOLO11n](https://github.com/ultralytics/ultralytics) (AGPL-3.0). Test videos go in `clips/` (git-ignored).

Outputs: `out/<name>_annotated.mp4` (with whole-pipeline FPS overlay) and `out/<name>.jsonl` (one record per frame).

**Audio (optional):** if the clip has an audio track, YAMNet listens for sirens every 0.5 s (DL Streamer: `gvaaudiodetect` branch; dev runner: ffmpeg + OpenVINO). A heard siren only lowers the bar for vehicles that already flash (fewer cycles needed, red lights allowed, small confidence bonus); it never raises an alert by itself. Without audio the pipeline behaves exactly as before. Check a clip's audio with `python -m src.audio clips/input.mp4`.
### Emergency-vehicle classifier (CLIP)

Alerts are gated on "is it an emergency-services vehicle?" and red lights count for those vehicles
(`classifier:` in `config.yaml`, details in [docs/emergency-classifier.md](docs/emergency-classifier.md)):

```bash
uv sync --extra export
uv run --extra export python scripts/export_clip.py   # once: CLIP image encoder -> models/clip_b32/
```

Set `classifier.enabled: false` to run without it.

## Try it on a random clip

```bash
uv run python scripts/play.py                  # debug viewer on a random clip from clips/
uv run python scripts/play.py dev              # dev run: annotated video + JSONL in out/
uv run python scripts/play.py --neg            # only clips without an emergency vehicle (--pos: with one)
uv run python scripts/play.py --clip koszalin  # a clip whose name contains "koszalin"
uv run python scripts/play.py --list           # list the clips
```

Add `--seed N` to get the same pick again; anything after `--` goes to the runner (e.g. `-- --start 5`).
Debug viewer keys: space play/pause, `.` step, click a vehicle, `d b m w l` layers, `r` reload `config.yaml`, `q` quit.

## Scoring changes on the labelled clips

```bash
uv run python scripts/eval_clips.py --tag base                                  # all pos_* / neg_* clips
uv run python scripts/eval_clips.py --tag try --set flash.max_hz=12 --compare base
```

YOLO boxes are cached in `out/cache/`, so later runs take a few minutes.

## Intel box (Ubuntu + DL Streamer, Docker)

Two commands. `setup_intel.sh` checks the laptop (Docker, iGPU / NPU drivers and access,
models, clips), builds the image, compiles YOLO / CLIP / YAMNet on GPU / NPU / CPU, does a test run
on one clip and saves the device split that works to `.intel_devices`. `run_on_intel.sh` then
runs every clip in `clips/`, prints a summary and plays each annotated video:

```bash
./setup_intel.sh                        # check + fix (asks before sudo); --yes: no questions
./run_on_intel.sh                       # all clips with the saved split (default: iGPU / NPU / CPU)
./run_on_intel.sh --devices cpu         # presets: split | gpu | cpu | config (= config.yaml)
./run_on_intel.sh --clip-device GPU clips/pos_uk*.mp4   # override one stage, chosen clips
./run_on_intel.sh --play end            # play after all clips; --play none: no playback
./run.sh clips/input.mp4 --print        # one clip; --print shows the gst-launch pipeline
```

Per-stage flags of `src/runners/dls.py` (all pass through both scripts): `--decode va|cpu|auto`,
`--detect-device`, `--clip-device`, `--siren-device`, `--encoder vah264enc|sw`, `--nireq`, `--preproc`.
Flash logic, tracker and JSON always run on the CPU in the gvapython callback.

## Layout

```
src/pipeline.py  per-frame core shared by both runners: tracking -> siren -> flash x CLIP -> overlay
src/flash/       pure detection logic (HSV mask, blobs, temporal decision)
src/detect/      OpenVINO wrappers: YOLO vehicles (dev runner; DL Streamer uses gvadetect), YAMNet siren score
src/audio/       audio decode (ffmpeg), siren hysteresis, SirenListener
src/tracking.py  IoU tracker + Kalman motion prediction (both runners; dls.tracker: gvatrack swaps in DL Streamer's), see docs/kalman-tracking.md
src/classify/    CLIP emergency-vehicle classifier, final alert decision
src/output/      JSON schema + JSONL writer + video annotation
src/runners/     dls.py + gva_callback.py (DL Streamer, main), dev.py (OpenCV + OpenVINO), debug_ui.py
Dockerfile       DL Streamer image; run.sh builds and runs it
config.yaml      every threshold
docs/            design notes; PROJECT-MAP.md (start here), DEEP-DIVE.md (methods), agents/, STATUS.md
tests/           synthetic-frame, schema and runner tests
```

## Tests

```bash
uv run pytest
```
