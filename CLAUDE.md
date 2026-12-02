# CLAUDE.md

## Project

> **Branches:** `cyprian-up-to-date` holds the complete project (DL Streamer pipeline, lightbar model,
> video overlay, siren) and is to become the main branch. `main-v2` is the previous main; the old `main`
> is legacy. The old web UI (CPU dev runner) was removed; the live UI in `src/ui/` (`./run_on_intel.sh --ui`)
> watches the real DL Streamer run in real time. The overlay on the output video (`src/output/hud.py`)
> shows the same data.

Edge AI Challenge hackathon: real-time **active emergency vehicle detection** on dashcam video, running locally on Intel hardware (CPU / iGPU / NPU). No cloud inference.

The question for every frame: **"Is an active emergency vehicle present, and if so, where is it?"**
"Active" means its emergency lights are flashing. A parked ambulance with its lights off is NOT active.

## Hard requirements (do not break these)

- **Input:** path to an MP4 file (CLI argument).
- **Output 1:** annotated video, with an FPS overlay measured over the **entire pipeline** (decode → inference → logic → encode), not just inference.
- **Output 2:** per-frame JSON metadata, exactly this schema:

```json
{
  "emergency_active": true,
  "vehicles": [
    {
      "confidence": 0.87,
      "box_2d": [x_min, y_min, x_max, y_max],
      "lightbar_box_2d": [x_min, y_min, x_max, y_max]
    }
  ]
}
```

  - `emergency_active` is true **only** when flashing emergency lights are detected.
  - `vehicles` **must be empty** when `emergency_active` is false.
  - Boxes are in **pixels of the original frame**, not the model input resolution. Always rescale.
  - `confidence` is a float between 0 and 1.
  - `lightbar_box_2d` is the stretch goal (optional, worth bonus points).
  - Write JSONL: one object per line, line N = frame N. Don't add top-level keys to the required schema.
- **All inference runs locally** via OpenVINO on CPU, iGPU and/or NPU.

## Scoring priorities

- Innovation & creativity: 35 pts. Explainable, novel ideas matter more than raw speed.
- KPI performance (judged by eye on a hidden dashcam video): 25 pts.
  - Time-to-Alert latency (minimise), throughput FPS (maximise), F1 (maximise), false positive rate (minimise).
- Bonuses (up to 20): DL Streamer framework, OpenVINO for all inference, lightbar box stretch goal.
- Code quality & robustness: 10. Presentation: 10.

## Architecture

Language: **Python**. Heavy lifting (decode, inference) happens in Intel's C/C++ libraries; Python only glues them together. Don't rewrite things in Rust/C++ unless a profiler shows our own Python code is the bottleneck.

Pipeline as built (DL Streamer / GStreamer, `src/runners/dls.py`, `./run.sh clip.mp4 --print`):

```
filesrc → decodebin3 (VA-API, iGPU) → queue
  → gvadetect  (YOLO11n INT8, device=GPU, every frame) → queue
  → videoconvert (BGRx)
  → gvapython  (src/runners/gva_callback.py, CPU: our Kalman tracker, flash analysis,
                CLIP on the NPU, lightbar model async on the NPU, YAMNet siren on the CPU,
                decision, JSONL, video overlay) → queue
  → gvafpscounter → videoconvert → vah264enc (iGPU) → h264parse → mp4mux (fragmented) → filesink
```

(gvatrack was replaced by our Kalman tracker in the callback: it keeps IDs through occlusions. The
explicit VA decoder `--decode va` was slower and hung on the Core Ultra 7 165U, so decodebin3 is the default.)

Two implementations of the same logic:
1. **`dev` runner (works on macOS):** plain OpenCV `VideoCapture` + OpenVINO Python API on CPU. For developing and tuning the flash logic anywhere.
2. **`dls` runner (Intel Linux box only):** the DL Streamer pipeline above. DL Streamer is Ubuntu-only and doesn't run on macOS.

**Rule:** all detection logic lives in pure functions in `src/flash/` that take `(frame, boxes, track_ids)` and return results. Both runners call the same functions. No OpenCV window code, GStreamer code or file I/O inside them.

## Detection approach

### Phase 1: zero training (build this first, end-to-end)

1. Pretrained small YOLO (COCO) → `car`, `truck`, `bus` boxes. Export to OpenVINO IR and quantise to INT8.
2. Track vehicles (track ID per vehicle).
3. In the **top band** of each vehicle box (roof area):
   - Convert to HSV. Mask = blue hue AND high saturation AND high value. OpenCV hue is 0–179: blue ≈ 100–130, red ≈ 0–8 or 172–179.
   - Dilate the mask slightly, so a white-clipped LED centre with a blue halo still counts.
   - Frame differencing against the same track's ROI a few frames back. Only *changing* pixels matter; static blue (cars, sky, signs) is ignored.
   - `cv2.connectedComponentsWithStats` → blobs → bounding box = `lightbar_box_2d`.
4. Per-track ring buffer (~1 s of frames) of the light score.
5. Flashing decision:
   - large on/off swings (max − min above threshold)
   - enough on/off transitions within the window (rhythm roughly 1–5 Hz, often bursts)
   - bonus signals: left/right halves alternating (anti-phase), red/blue alternating
6. `emergency_active` = any track flashing. Report only flashing vehicles.

### Phase 2: train only where Phase 1 fails

- Hazard lights or blue signs causing false positives → train an **emergency vehicle class** (Intel Geti or YOLO fine-tune). Final decision = emergency class × flashing score.
- Lightbar box unstable, especially in daylight → train a small **lightbar detector**, run only on emergency-vehicle crops.

## Known false positives (always test against these)

| Source | How to reject |
|---|---|
| Brake lights | red, no rhythm; usually not in the roof band |
| Turn signals (look reddish on camera) | regular ~1–2 Hz, one side, corner of the vehicle, amber/red not blue |
| Hazard lights | both sides **in sync** at a slow, even rate; emergency lights usually alternate or burst |
| Third brake light | top centre, but steady |
| Traffic lights, neon, reflections | static, usually outside vehicle boxes |
| Blue cars / sky | static → removed by frame differencing |

Regional note: in Poland/EU emergency lights are **blue only**; in the US red + blue. Blue is the primary signal. Treat red-only flashing with heavy suspicion.

## Latency vs false positives

Time-to-Alert is a KPI, so don't wait for many flash cycles. Start with "≥ 2 clear on/off cycles" and tune on real clips. Every threshold goes in `config.yaml`, never hardcoded, so we can tune quickly at the event.

## Suggested repo layout

```
src/
  flash/          # pure detection logic (HSV mask, blobs, temporal analysis), shared by both runners
  runners/
    dev.py        # OpenCV + OpenVINO, works on macOS (CPU)
    dls.py        # DL Streamer pipeline, Intel Linux only
    gva_callback.py  # gvapython entry point, calls src/flash
  output/         # JSON writer, video annotation
models/           # OpenVINO IR files (.xml/.bin); the small YOLO11n IR is committed, don't commit large weights
clips/            # test videos (gitignored)
config.yaml       # thresholds, hue ranges, window sizes, devices
tests/
```

## Dev environment

- **macOS:** `pip install openvino opencv-python numpy`. CPU-only inference. Use for logic development. FPS numbers here mean nothing.
- **Intel box (Ubuntu):** DL Streamer + GPU/NPU drivers. Check devices first:
  `python -c "import openvino as ov; print(ov.Core().available_devices)"`
  Set this machine up early. Driver and install problems are the main time sink.

## Testing

- Keep a set of short clips in `clips/`: ambulances/police with lights on (day + night), parked emergency vehicles with lights off, cars with brake lights, turn signals and hazards, night city traffic.
- For each change, report per clip: alerts triggered, first alert frame (TTAL), false alerts.
- Unit-test `src/flash/` with synthetic frames (e.g. a blinking blue rectangle at a known rate).
- Validate every JSON line against the schema (empty `vehicles` when inactive, pixel coordinates within the frame).

## Conventions

- Python 3.10+, type hints, small pure functions.
- No magic numbers in logic code; thresholds come from `config.yaml`.
- Measure before optimising. Profile, then fix the actual bottleneck.
- Keep the pipeline runnable end-to-end at all times. A working simple version beats a half-finished clever one.

## Model routing (Claude Code)

Delegate work to subagents on the cheapest model that can do it well. Use the Agent tool's `model` parameter (`haiku` / `sonnet` / `opus`).

| Model | Use for | Examples |
|---|---|---|
| **Haiku** | Git and repo management | writing commit messages, `git add/commit/push`, branches, opening PRs, checking PR/CI status, `.gitignore`, moving/renaming files |
| **Sonnet** | Easy, well-defined tasks | small edits and bug fixes with a clear cause, adding a config key, writing or updating tests, docstrings/README, running tests and reporting results, simple scripts |
| **Opus** | Hard tasks and reasoning | designing or changing the flash-detection logic, tuning thresholds against false positives, debugging unclear failures, performance profiling, DL Streamer pipeline design, architecture decisions, reviewing tricky code |

Rules:
- If unsure whether a task is easy or hard, use Opus.
- Break mixed work apart: Opus designs/implements the logic, Sonnet adds tests and docs, Haiku commits and pushes.
- Give each subagent a self-contained brief (files, goal, what "done" looks like). It does not see this conversation.
- Check a subagent's result before reporting it as done.
