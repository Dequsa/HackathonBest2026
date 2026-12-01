# akcja-spucha

Real-time **active emergency vehicle detection** on dashcam video, running locally on Intel hardware via OpenVINO (Edge AI Challenge hackathon). See [CLAUDE.md](CLAUDE.md) for requirements, scoring and design.

## Quick start (macOS / any CPU)

```bash
uv sync
uv run --extra export python scripts/export_model.py --weights yolo11n.pt   # once: YOLO -> OpenVINO INT8 in models/
uv run python scripts/export_yamnet.py                                       # once: YAMNet siren model -> models/yamnet/
uv run python -m src.runners.dev clips/input.mp4 --out out/
```

Outputs: `out/<name>_annotated.mp4` (with whole-pipeline FPS overlay) and `out/<name>.jsonl` (one record per frame).

**Audio (optional):** if the clip has an audio track and `ffmpeg` is installed, YAMNet listens for sirens every 0.5 s. A heard siren only lowers the bar for vehicles that already flash (fewer cycles needed, red lights allowed, small confidence bonus); it never raises an alert by itself. Without audio the pipeline behaves exactly as before. Check a clip's audio with `python -m src.audio clips/input.mp4`.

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
src/output/      JSON schema + JSONL writer + video annotation
src/runners/     dev.py (OpenCV + OpenVINO), dls.py + gva_callback.py (DL Streamer)
config.yaml      every threshold
tests/           synthetic-frame + schema tests
```

## Tests

```bash
uv run pytest
```
