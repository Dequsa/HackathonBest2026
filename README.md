# akcja-spucha

Real-time **active emergency vehicle detection** on dashcam video, running locally on Intel hardware via OpenVINO (Edge AI Challenge hackathon). See [CLAUDE.md](CLAUDE.md) for requirements, scoring and design.

## Quick start (macOS / any CPU)

```bash
uv sync
uv run python -m src.runners.dev clips/input.mp4 --out out/
```

The YOLO11n models (OpenVINO INT8 + FP16) are in `models/`, so no PyTorch is needed. To re-export them: `uv run --extra export python scripts/export_model.py --weights yolo11n.pt`. They're derived from [Ultralytics YOLO11n](https://github.com/ultralytics/ultralytics) (AGPL-3.0). Test videos go in `clips/` (git-ignored).

Outputs: `out/<name>_annotated.mp4` (with whole-pipeline FPS overlay) and `out/<name>.jsonl` (one record per frame).

**Audio (optional):** if the clip has an audio track and `ffmpeg` is installed, YAMNet listens for sirens every 0.5 s. A heard siren only lowers the bar for vehicles that already flash (fewer cycles needed, red lights allowed, small confidence bonus); it never raises an alert by itself. Without audio the pipeline behaves exactly as before. Check a clip's audio with `python -m src.audio clips/input.mp4`.
### Emergency-vehicle classifier (CLIP + optional OCR)

Alerts are gated on "is it an emergency-services vehicle?" and red lights count for those vehicles
(`classifier:` / `ocr:` in `config.yaml`, details in [docs/emergency-classifier.md](docs/emergency-classifier.md)):

```bash
uv sync --extra export --extra ocr
uv run --extra export python scripts/export_clip.py   # once: CLIP image encoder -> models/clip_b32/
```

Set `classifier.enabled: false` to run without it; without the `ocr` extra the pipeline runs without OCR.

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

## Intel box (Ubuntu + DL Streamer)

```bash
python -c "import openvino as ov; print(ov.Core().available_devices)"
python -m src.runners.dls clips/input.mp4 --out out/ --print   # show the gst-launch pipeline
python -m src.runners.dls clips/input.mp4 --out out/
```

## Layout

```
src/flash/       pure detection logic (HSV mask, blobs, temporal decision), shared by both runners
src/detect/      OpenVINO wrappers: YOLO vehicles, YAMNet siren score
src/audio/       audio decode (ffmpeg), siren hysteresis, SirenListener for the runners
src/tracking.py  IoU tracker (dev runner; DL Streamer uses gvatrack)
src/classify/    CLIP emergency-vehicle classifier, OCR of lettering, final alert decision (dev runner)
src/detect/      OpenVINO YOLO wrapper (dev runner)
src/tracking.py  IoU tracker + Kalman motion prediction (dev runner; DL Streamer uses gvatrack), see docs/kalman-tracking.md
src/output/      JSON schema + JSONL writer + video annotation
src/runners/     dev.py (OpenCV + OpenVINO), dls.py + gva_callback.py (DL Streamer)
config.yaml      every threshold
tests/           synthetic-frame + schema tests
```

## Tests

```bash
uv run pytest
```
