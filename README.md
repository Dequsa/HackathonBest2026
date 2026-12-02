# akcja-spucha

Real-time **active emergency vehicle detection** on dashcam video, running locally on Intel hardware
(CPU / iGPU / NPU) via OpenVINO and DL Streamer (Edge AI Challenge hackathon).
Requirements, scoring and design: [CLAUDE.md](CLAUDE.md). Performance: [BENCHMARKS.md](BENCHMARKS.md).

Input: an MP4. Output: `<clip>_annotated.mp4` and `<clip>.jsonl` (one record per frame, the required schema:
`emergency_active`, `vehicles[].confidence`, `box_2d`, `lightbar_box_2d`).

## How it decides

An alert needs two independent pieces of evidence: **something on the roof flashes blue at 1-14 Hz**
(our own flash analysis, no neural net) **and CLIP says the vehicle looks like an emergency vehicle**.

| Step | What | Where it runs (laptop) |
|---|---|---|
| decode | `decodebin3` (VA-API) | iGPU |
| vehicles | YOLO11n INT8 (COCO car / bus / truck) | iGPU |
| tracking | our Kalman tracker (stable IDs through occlusion) | CPU |
| flash | roof band -> blue / bright masks -> 1 s series -> swing, cycles, Hz, left/right correlation | CPU |
| lightbar | our YOLO11n "lightbar" model on vehicle crops, async, assist only | NPU |
| emergency? | CLIP ViT-B/32 INT8, zero-shot prompts, only on suspicious vehicles | NPU |
| decision | flash x CLIP + filters (reflections, neighbours, nested boxes, spill) | CPU |
| siren | YAMNet on the audio track, every 0.5 s; shown on the video, +0.05 confidence to vehicles already alerting | CPU |
| output | JSONL + video overlay, `vah264enc` | CPU / iGPU |

The video overlay (`src/output/hud.py`) shows everything the jury scores: EMERGENCY ACTIVE / CLEAR,
whole-pipeline FPS, time to first alert, which device runs which model, per alert its confidence, CLIP p
and the reason (Hz, cycles, left/right correlation), the lightbar box, and the frame's JSON record.

## Intel laptop (Ubuntu + DL Streamer, Docker): the presentation setup

```bash
./setup_intel.sh        # checks drivers / devices / models, builds the image, picks the device split
./run_on_intel.sh       # every clip in clips/ -> out/intel_<date>/ (+ summary.txt); --play each|end
./bench_intel.sh        # FPS + callback ms: older commit vs now, and whether the JSONL is identical
./profile_intel.sh      # where FPS goes: variants without encode / callback / JSON bar / lightbar
./run.sh clips/x.mp4 --print   # one clip; --print shows the gst-launch pipeline
```

**Live demo UI (real time):** `./run_on_intel.sh --ui`, then open http://localhost:8765. Pick a clip and
press run: the DL Streamer pipeline processes it at the clip's own frame rate, like a dashcam feed
(`--realtime`: `identity sync=true` after decode), and the browser plays the annotated frames as they
come out, with the decision next to them: EMERGENCY ACTIVE / CLEAR, pipeline FPS, whether it keeps up
with real time, time to first alert, each alerting vehicle (confidence, Hz, cycles, CLIP p, lightbar box),
the frame's JSON and an alert timeline. "sound" plays the clip's audio in sync. Click or drag the
**timeline** to look at any processed frame with its info, while the run goes on or after it ends:
space plays / pauses the recording from there at clip speed (up to the live frame), ← → step a frame
(shift: 1 s), l jumps back to live. **Click a vehicle** (its card or the vehicle in the video) to see why it
alerts: each detector's numbers against its threshold (blue roof lights, whole-box brightness, red +
blue pass, CLIP p with its low/high bands, lightbar model, siren), the rule that decided, the
confidence formula, a zoomed crop with the roof band and lightbar box, and the light curve of the
last second (`src/ui/explain.py`, read-only: it never changes a decision). The usual
`<clip>_annotated.mp4` + `<clip>.jsonl` are still written (to `out/intel_<date>/`), also when stopped.
Uncheck "real-time" to run as fast as the hardware allows. Same UI without Docker (dev runner, CPU):
`uv run python -m src.ui.server --runner dev`. How it works: `src/ui/` (the callback streams each
frame + info to the server over a local socket from a background thread; it never slows the pipeline).

Per-stage flags of `src/runners/dls.py` (pass through the scripts): `--devices split|gpu|cpu|config`,
`--decode auto|va|cpu` (default auto = decodebin3), `--detect-device`, `--clip-device`, `--lightbar-device`,
`--siren-device`, `--encoder vah264enc|sw|none`, `--set section.key=value`.

## Any computer (development)

```bash
uv sync
uv run python -m src.runners.dev clips/pos_pl_koszalin_ambulance.mp4 --out out/   # OpenCV + OpenVINO
uv run python scripts/play.py                     # debug viewer on a random clip (click a vehicle)
uv run python -m src.runners.dls_sim clips/x.mp4 --out out/   # the DL Streamer callback without GStreamer
```

Same decisions as on the laptop (the logic lives in pure functions in `src/flash/` and `src/classify/`);
FPS here is CPU only and means nothing. Siren needs `ffmpeg` on the PATH.

All models are committed in `models/` (OpenVINO IR, no PyTorch needed): YOLO11n INT8, CLIP image encoder
INT8 + prompt embeddings, our lightbar YOLO11n INT8, YAMNet FP16. Re-export with `scripts/export_*.py`.
YOLO11n is derived from [Ultralytics YOLO11n](https://github.com/ultralytics/ultralytics) (AGPL-3.0).

Test clips are committed in `clips/` (`pos_*` with an active emergency vehicle, `neg_*` without;
`*_360p.mp4` are downscaled copies for the FPS comparison).

## Results (Intel Core Ultra 7 165U, 2026-12-02)

- 0 false alarms on the 8 negative clips; alerts on 18 of 19 positive clips (the miss is a pure glare
  with no visible vehicle).
- Whole pipeline 25-52 FPS depending on the clip (720p ~25-32, 360p ~34-52); Python callback 14-19 ms/frame.
- Code changes are checked for identical JSONL: `scripts/golden.py` (desktop), `./bench_intel.sh` (laptop).

## Layout

```
src/flash/        flash analysis: colour masks, roof band, pixel ownership, time series, lightbar box
src/classify/     CLIP classifier and the final decision + false-alarm filters
src/detect/       OpenVINO wrappers: YOLO, lightbar model (async), YAMNet
src/audio/        audio decode (ffmpeg), siren hysteresis, SirenListener
src/tracking.py   IoU + Kalman tracker
src/output/       JSON schema + validation, JSONL writer, video overlay (hud.py)
src/runners/      dls.py + gva_callback.py (DL Streamer), dev.py (OpenCV), dls_sim.py, debug_ui.py
scripts/          exports, golden / A-B / sweep / eval tools, lightbar dataset + training notebook
config.yaml       every threshold, with where it came from
data/answer_key/  vehicle-level labels for scripts/eval_vehicles.py
tests/            synthetic-frame, decision, schema, overlay, runner and audio tests
```

## Tests

```bash
uv run pytest      # ~110 tests; audio tests skip without ffmpeg
```
