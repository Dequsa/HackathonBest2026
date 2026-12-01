# Project map — learn this repo in one sitting

A guide for a new teammate (human or agent): what every part does, which technology it uses,
how a frame actually flows through the code, and — the useful part — why the design works and
why it still misses or false-alarms.

Companion docs: [CLAUDE.md](../CLAUDE.md) (the task and scoring), [STATUS.md](STATUS.md) (live
numbers and next steps), [agents/](agents/README.md) (who owns what). For the formulas and
line-level walkthrough, see [DEEP-DIVE.md](DEEP-DIVE.md).

![Project map: one frame through the pipeline](project-map.png)

*Vector source: [project-map.svg](project-map.svg).*

> Read this top-to-bottom once. Sections 2, 5 and 8 are the ones worth re-reading.

---

## 0. In one paragraph

The system watches a dashcam video and answers one question per frame: *is an active emergency
vehicle present, and where?* “Active” means the emergency lights are **flashing**. A YOLO
detector finds vehicles, a tracker gives them stable IDs, and a cheap pure-Python/OpenCV stage
looks only at each vehicle's roof band, over ~1 second, for a bright blue light that switches
on and off. A zero-shot CLIP classifier then asks “is this even an emergency-services vehicle?”
and gates the alert; optional OCR and siren detection add evidence. The decision is written as
one JSON line per frame and drawn on an annotated MP4 whose FPS overlay measures the whole
pipeline.

---

## 1. The contract (what “correct” means)

| | |
|---|---|
| **Input** | path to an MP4; the CLI argument |
| **Output 1** | `<clip>_annotated.mp4` with boxes, banner, lightbar and a whole-pipeline FPS overlay |
| **Output 2** | `<clip>.jsonl`, one object per line, line N = frame N |

```json
{"emergency_active": true,
 "vehicles": [{"confidence": 0.87,
               "box_2d": [x_min, y_min, x_max, y_max],
               "lightbar_box_2d": [x_min, y_min, x_max, y_max]}]}
```

Rules that the code enforces (`src/output/schema.py`): exactly two top-level keys; `vehicles`
empty when inactive; boxes are 4 ints inside the frame; confidence in 0–1; `lightbar_box_2d`
optional. The dev runner validates every frame unless `--no-validate` is passed.

KPIs: **TTAL** (time to first alert), **FPS** (whole pipeline), **F1**, **false-positive rate**.
The scoring weights are in [CLAUDE.md](../CLAUDE.md) — note that innovation/explainability
(35 pts) outweighs raw speed (25 pts), which is why the design prefers interpretable checks.

---

## 2. One frame's journey

```
┌───────────────┐   ┌───────────────┐   ┌───────────────┐   ┌────────────────────┐
│ 1 DECODE      │   │ 2 DETECT      │   │ 3 TRACK       │   │ 4 FLASH ANALYSIS   │
│ frame BGR     │──►│ boxes + score │──►│ boxes + IDs   │──►│ per-track scores   │
│ H×W×3 uint8   │   │ frame pixels  │   │ stable, coast │   │ swing/cycles/Hz    │
└───────────────┘   └───────────────┘   └───────────────┘   └─────────┬──────────┘
                                                                      │ verdict
┌───────────────┐   ┌───────────────┐   ┌───────────────┐             │
│ 7 ENCODE      │◄──│ 6 OUTPUT      │◄──│ 5 GATE        │◄────────────┘
│ MP4 (VA-API)  │   │ JSONL + draw  │   │ CLIP / OCR    │   siren ──► lowers the bar
│ FPS overlay   │   │ 1 line/frame  │   │ p_emergency   │             (optional branch)
└───────────────┘   └───────────────┘   └───────────────┘
```

Data at each step:

| Step | Shape | Produced by |
|---|---|---|
| frame | `np.uint8[H,W,3]` BGR | `cv2.VideoCapture` (dev) / `decodebin3` + `gvapython` (DLS) |
| detections | `(x0,y0,x1,y1)` ints in frame px + score + class | `src/detect/yolo.py` / `gvadetect` |
| tracks | same boxes + integer ID | `src/tracking.py` / callback's `IouTracker` |
| history | per ID: `deque` of lit-share, left/right halves, ROI, brightness (~1 s) | `src/flash/analyzer.py` |
| verdict | `flashing, confidence, swing, cycles, hz, lr_corr, sharpness` | `src/flash/temporal.py` |
| gate | `p_emergency` (float, or `None` when too small) per track | `src/classify/clip.py` |
| result | `FrameResult(emergency_active, vehicles, all_tracks, siren)` | `src/flash/analyzer.py` / `src/classify/decision.py` |
| record | `{"emergency_active", "vehicles"}` | `src/output/schema.py` |

Two runners, one brain:

- **dev** (`src/runners/dev.py`) — OpenCV decode, per-frame Python loop, `cv2.VideoWriter`.
  Runs on macOS; this is where logic is developed.
- **dls** (`src/runners/dls.py` + `gva_callback.py`) — GStreamer/DL Streamer pipeline on the
  Intel laptop; the `gvapython` callback calls the same tracker, flash logic, decider and
  writer, so both paths emit the same JSON.

---

## 3. Technologies and why they are here

| Technology | Used for | Why this one | Cost / caveat |
|---|---|---|---|
| **YOLO11n** (COCO) | vehicle boxes: `car`, `bus`, `truck` (class IDs 2, 5, 7) | tiny, fast, good enough to *find* vehicles; the hard part is temporal, not detection | 640 input misses small/far vehicles; INT8 lowers confidence on small objects |
| **OpenVINO** | all inference: YOLO, CLIP, YAMNet, OCR | mandated (Edge AI bonus); CPU/iGPU/NPU; INT8/FP16 IR | device/plugin setup on the Intel box; NPU is finicky |
| **OpenCV** | decode/encode, HSV, morphology, connected components, resize, NMS, drawing | one dependency covers the whole pixel stack | Python-side per-frame calls add up (~7 ms image prep on i5) |
| **NumPy** | arrays, ring buffers, Pearson correlation, Kalman linear algebra | vectorised, simple | none for this scale |
| **HSV colour threshold** | blue light mask | “blue and bright and saturated” is cheap and explainable; paleness handled by a B>G,R rule | daylight clips wash LEDs to white; hue drifts |
| **Frame differencing** | keep only *changing* pixels | the single best static-scene filter: blue cars, signs, sky vanish | ego-motion makes static objects move too; reflections blink |
| **Morphological top-hat** | “is this a small bright spot?” | rejects large bright areas (paint, sky) without a classifier | thresholds tuned on limited clips |
| **Connected components** | lightbar bounding box | deterministic, no model, maps to `lightbar_box_2d` | unstable in daylight; small blobs |
| **IoU tracker + Kalman filter** | stable IDs across detector runs and occlusions | classic SORT-style; no training; box keeps moving when hidden | partial occlusion biases prediction; ID switch after long hide |
| **CLIP ViT-B/32** | `p_emergency` (“is this an ambulance/police/fire vehicle?”) | zero-shot, no labelled data, international, explainable via prompts | domain shift on small/night crops; 40 ms per crop on CPU; thresholds guesswork |
| **RapidOCR (PP-OCR)** | read POLICE / AMBULANCE / STRAŻ | strong extra evidence when lettering is visible; fuzzy matching | needs `ocr` extra + models; 20–170 ms per read; unreadable at distance |
| **YAMNet** | siren score from the audio track | AudioSet model knows sirens; audio is orthogonal evidence | optional; ffmpeg; only lowers the bar, never alerts alone |
| **DL Streamer / GStreamer** | Intel pipeline: `gvadetect`, `gvapython`, `gvafpscounter`, `vah264enc` | bonus points + hardware decode/encode on the laptop | Ubuntu only; the callback does tracking/drawing itself to stay in sync with dev |
| **JSONL** | per-frame metadata | streaming, append-only, line N = frame N | no header; validate against the schema |

---

## 4. Repository map

```
akcja-spucha/
├── AGENTS.md              agent operating protocol (roles, done criteria)
├── CLAUDE.md              the task, scoring, design constraints
├── config.yaml            EVERY threshold, grouped by stage
├── src/
│   ├── config.py          typed dataclasses mirroring config.yaml
│   ├── fps.py             rolling FPS over the whole pipeline
│   ├── tracking.py        IoU tracker + Kalman prediction
│   ├── flash/             pure detection logic (the core)
│   │   ├── color.py       roof band, HSV/pale-blue masks, top-hat, differencing
│   │   ├── blobs.py       connected components -> lightbar box, ROI<->frame mapping
│   │   ├── temporal.py    swing/cycles/Hz/correlation -> FlashVerdict
│   │   └── analyzer.py    per-frame orchestration + per-track history (FlashState)
│   ├── detect/
│   │   ├── yolo.py        letterbox, YOLO head decode, NMS, OpenVINO
│   │   └── yamnet.py      YAMNet wrapper -> siren score
│   ├── classify/
│   │   ├── clip.py        zero-shot emergency-vehicle probability
│   │   ├── ocr.py         RapidOCR + fuzzy keyword matching
│   │   └── decision.py    tiers, red-light gate, EMA, OCR scheduling, neighbour drop
│   ├── audio/
│   │   ├── decode.py      ffmpeg streaming decode (mono 16 kHz float32)
│   │   ├── siren.py       hysteresis/hold for the siren flag
│   │   └── listener.py    SirenListener used by both runners
│   ├── output/
│   │   ├── schema.py      build + validate the required JSON
│   │   └── writers.py     JsonlWriter + annotation
│   └── runners/
│       ├── dev.py         OpenCV + OpenVINO loop (macOS)
│       ├── dls.py         builds the gst-launch pipeline (Intel)
│       ├── gva_callback.py gvapython element: same logic as dev
│       └── debug_ui.py    interactive viewer with layers (src, roof, masks, history)
├── scripts/
│   ├── eval_clips.py      score labelled clips, --set overrides, --compare tags
│   ├── play.py            random clip -> debug viewer or dev run
│   ├── compare_detectors.py  640/960 x INT8/FP16 x threshold
│   ├── compare_trackers.py   old vs Kalman tracker, optional videos
│   ├── profile_pipeline.py   per-stage timing
│   ├── export_model.py       YOLO -> OpenVINO IR
│   ├── export_clip.py        CLIP image encoder + text embeddings
│   ├── export_yamnet.py      YAMNet -> OpenVINO
│   └── fetch_ocr_models.py   pinned PP-OCR ONNX + SHA-256
├── tests/                 97 tests: logic with synthetic frames, schema, audio, callback
├── docs/                  design notes; this map; STATUS; agent briefs
├── clips/                 test videos (git-ignored)
├── models/                yolo11n IR (committed), clip_b32 (local), yamnet/ocr (fetch)
└── out/                   annotated videos, JSONL, eval tags, cache (git-ignored)
```

### File-by-file, what to learn where

| File | Learn it for | Key symbols |
|---|---|---|
| `src/config.py` | how config becomes typed immutable objects; YAML lists become tuples | `Config`, `load_config`, `_build` |
| `src/flash/color.py` | HSV masks, pale-blue LEDs, top-hat contrast, differencing, ownership | `roof_band`, `emergency_color_mask`, `bright_mask`, `change_mask` |
| `src/flash/analyzer.py` | the whole per-frame algorithm and per-track memory | `FlashState`, `analyze_frame`, `prune` |
| `src/flash/temporal.py` | the flashing decision and its confidence | `decide`, `count_transitions`, `lr_correlation` |
| `src/flash/blobs.py` | lightbar box + coordinate mapping | `blobs_bbox`, `roi_to_frame` |
| `src/tracking.py` | IoU matching, Kalman predict/update, coasting, re-association | `BoxKalman`, `IouTracker` |
| `src/detect/yolo.py` | letterbox and YOLO output decoding (the classic mistake area) | `letterbox`, `decode`, `YoloDetector` |
| `src/classify/decision.py` | how flash × CLIP × red rule combine into the final alert | `EmergencyDecider`, `decide_vehicle`, `tier` |
| `src/classify/clip.py` | CLIP preprocessing and probability | `square_crop`, `emergency_probability` |
| `src/audio/*` | optional audio branch and hysteresis | `AudioReader`, `update_siren`, `SirenListener` |
| `src/output/schema.py` | the exact contract | `build_record`, `validate_record` |
| `src/runners/dev.py` | the reference loop order (this is the pipeline) | `run` |
| `src/runners/dls.py` | the GStreamer equivalent | `build_pipeline` |
| `scripts/eval_clips.py` | how success is measured | `run_clip`, `summary`, `drop_reason` |

---

## 5. Stage by stage

### 5.1 Decode and encode

**How.** Dev: `cv2.VideoCapture` reads BGR frames; `cv2.VideoWriter` writes `mp4v` at the source
FPS. DLS: `filesrc ! decodebin3` → `vah264enc`. FPS is sampled **after** the write
(`FpsMeter.tick()` at the end of the loop), so the overlay includes decode, inference, logic and
encode — that is the KPI, not inference speed.

**Why it works.** No frame queue, no threading: one frame in, one out, simple to reason about
and easy to profile.

**When it fails.** CPU `mp4v` encode costs ~10–12 ms/frame at 1080p on the i5 — more than the
detector. On the laptop the hardware encoder fixes this. Portrait clips (720×1280) are fine but
change the roof-band pixel budget.

### 5.2 Detector (YOLO11n on OpenVINO)

**How.** Letterbox to 640×640 (grey 114 padding, scale kept), RGB, `/255`, CHW. The model output
`[1, 4+80, N]` is transposed; per-anchor class = argmax, score = that class's probability;
filter `score >= conf_threshold` and class ∈ `{2,5,7}`; boxes are mapped back through the
letterbox scale/pad into **original-frame pixels**; `cv2.dnn.NMSBoxes` removes overlaps
(`src/detect/yolo.py:34-67`).

**Why it works.** Detection is the easy part: vehicles are big, common and COCO-labelled. The
detector also gives the roof band a reliable anchor — everything downstream depends on the box,
not on the image.

**When it fails.** Small/far vehicles under `conf_threshold` (0.35); INT8 quantisation reduces
confidence on small objects (the 960-input experiment exists for this); fast motion blur;
portrait videos where the vehicle is a thin sliver. If the detector never sees the vehicle, no
later stage can help — that is why the miss diagnosis starts by counting detections.

### 5.3 Tracker (IoU + Kalman)

**How.** Every frame each track's box is predicted forward (constant-velocity Kalman on
`cx,cy,w,h`). Detections are matched to the **predicted** boxes by IoU ≥ `iou_match` (greedy);
a second pass re-matches confirmed tracks by centre distance. Matched → Kalman update, box =
detection. Unmatched → `missed += 1`, size frozen on the first miss. Reported while
`missed <= coast_frames` (30, ~1 s) for confirmed tracks or `short_coast_frames` (6) for new
ones; forgotten after `max_missed_frames` (45). Boxes are clipped to the frame so the JSON stays
valid (`src/tracking.py`).

**Why it works.** Two separate wins: (a) stable IDs mean the flash history survives a missed
detection, so a tree or pole does not reset the 1 s window; (b) with `inference_interval > 1`
the tracker fills the skipped frames, which is how the pipeline can run the detector less often.
Coasting is what turns a 6-frame dropout into “the alert kept going”.

**When it fails.** A partially hidden vehicle produces a smaller box; the Kalman update learns
“shrinking” and prediction lags. A long occlusion (>45 frames) creates a new ID with an empty
history, so the alert arrives ~1 s late again. A coasted box can drift over static background,
which the flash logic then analyses.

### 5.4 Flash analysis — the core

Four layers, each cheap and explainable. All in `src/flash/`, all pure.

**(a) Roof band** (`color.py:15-26`). Take the top `roof_band_frac` (0.15) of the vehicle box,
extended `roof_extend_up_frac` (0.15) above it, clipped to the frame. This is the lightbar
prior: it removes brake lights, turn signals, grille lights and most body reflections in one
line, and it shrinks the area to process from ~200k px to a few thousand.

**(b) Colour mask** (`color.py:59-92`). In HSV, “blue” = hue 100–130 ∧ sat ≥ 120 ∧ val ≥ 170.
Daylight LEDs wash out to pale blue-white, so a second rule accepts pixels whose blue channel
exceeds both R and G by ≥ 30 and is ≥ 150. For that pale rule a top-hat contrast check (≥ 40)
keeps only *spots* brighter than their surroundings — otherwise blue sky reflected in glass and
blue paint pass. Mask is dilated by 2 px so a white-clipped LED centre with a blue halo still
counts.

**(c) Change mask and lightbar** (`color.py:111-115`, `analyzer.py:200-208`). The band is
resized to 96×32 once (ROI), and its V channel is compared with the same track's ROI from
`diff_lag_frames` (2) ago. Only pixels that changed by ≥ 40 count as “on”. The lightbar is the
connected component that is **blue AND moving** (`min_blob_area` 4), tracked in ROI coordinates
and mapped back onto the current box (`roi_to_frame`), held for 0.5 s after it was last seen.
Static blue therefore never becomes a lightbar.

**(d) Temporal verdict** (`temporal.py:67-109`). The per-frame score is the share of the ROI
that is lit. Over a window of `max(min_samples, round(window_s*fps))` ≈ 30 frames:

- `swing = max - min` must be ≥ `min_swing` (0.01);
- on/off transitions counted with hysteresis (0.6/0.4 of the window range) → `cycles`, must be
  ≥ `min_cycles` (2);
- rate must be in `[min_hz, max_hz]` = [1, 6] Hz;
- confidence = 50 % swing strength + 50 % cycle count, plus 0.15 if the left and right halves
  are anti-phase (alternating lights), minus 0.3 if they are in sync (hazard-like);
- `flashing = confidence >= min_confidence` (0.5).

Two subtleties worth knowing:

- Alternating left/right lights keep the *total* roughly constant, so the code takes the series
  with the largest swing among total/left/right (`temporal.py:82-85`). Without this, a perfectly
  alternating bar would look flat.
- Two independent checks run: the blue/red colour check on the roof band, and a colour-blind
  **brightness** check for overexposed near-white lights. The bright check only runs in dark
  scenes (mean brightness ≤ 100), because in daylight it mostly finds reflections of real lights
  on nearby cars; a bright flash counts only if some blue was seen in the area within the window.

**Why it works.** Flashing is the one property that static scene elements cannot fake over a
second: a blue car, sign or sky reflection does not switch on and off at 1–5 Hz. The rhythm
range and the anti-phase bonus encode the physical signature of emergency lights; the hazard
penalty encodes the main confuser.

**When it fails.** Fast passes give too few cycles in a 1 s window (the miss we measured has
exactly 1 cycle). Red-only vehicles need the CLIP gate (see 5.5). Reflections of a real light on
another car blink in step and are *not* distinguished by the defaults — the reflection checks
that would do it are implemented but off (`min_step_sharpness`, `reflection_sync_corr`). Very
bright daytime lights that clip to white are excluded because the bright check is night-only.

### 5.5 Emergency-vehicle gate (CLIP, optional OCR)

**How.** For a track whose lights are swinging (`suspect_swing_frac × min_swing`) or already
active, every `interval_frames` (10) the tracker's box is grown by 10 %, letterboxed square with
neutral grey (so a neighbour is not pulled in), resized to the CLIP input, normalised, and run
through the OpenVINO image encoder. Image embedding × precomputed text embeddings → softmax →
`p_emergency` = total probability of the emergency prompts. Smoothed per track with an EMA
(`ema` 0.5). Boxes shorter than `min_box_px` (24) return `None`.

**Decision** (`decision.py`):

| `p_emergency` | Blue flashing | Red flashing | Report? |
|---|---|---|---|
| ≥ `high` (0.5) | yes | yes, if `red_for_emergency` | yes, confidence = flash × p |
| `low`–`high` (0.2–0.5) | only if `mid_alerts` and flash conf ≥ 0.7 | no | default: no |
| < `low` | no | no | no |
| `None` (too small / not classified) | only if `unknown_alerts` | no | default: no |

If a `high` vehicle is reported, other reported vehicles within `neighbour_gap ×` its width are
dropped — an emergency vehicle's lights spill onto the cars beside it.

**Why it works.** The flash logic answers “are lights flashing?”, not “is this an emergency
vehicle?”. A blue-light bar on a bus or a tow truck flashes too. CLIP supplies the semantic
prior without training, and because red lights are only accepted for `p ≥ high`, the dangerous
US-style red signal cannot be triggered by ordinary brake lights. Precision-first: `mid_alerts`
and `unknown_alerts` are `false` on real clips because those bands were mostly false alarms.

**When it fails.** Domain shift: a night crop of a speeding fire truck may score 0.02–0.24 (we
measured median 0.017, max 0.243), so a real vehicle is gated out — the miss. Partially occluded
crops score mid (a bus behind a tree scored 0.21), which used to cause 2-frame false alarms.
Thresholds are still guesses. Each crop costs ~40 ms on CPU, so the interval and the
suspect gate are what keep it affordable.

**OCR (optional).** On flashing vehicles CLIP does not rate `high`, every 15 frames, at most 3
reads per track and 1 per frame, RapidOCR reads the crop and its mirror; a fuzzy keyword match
(POLICE, POLICJA, AMBULANCE, STRAŻ…) raises `p_emergency` to at least 0.9 for that track. A
missing word changes nothing.

### 5.6 Siren (optional)

**How.** ffmpeg streams the audio track as mono float32 at 16 kHz. Every `hop_s` (0.5 s), the
last 0.975 s window is passed to YAMNet; the score is the max over five siren classes.
Hysteresis: on at 0.25, stays on until the score < 0.12 **and** 2 s have passed since the last
strong score. While heard, for vehicles that already flash: fewer cycles required (1.5 instead
of 2), red allowed in the red pass (the blue pass stays blue-only), +0.1 confidence.

**Why it works.** It is evidence from a completely different sensor, but strictly one-way:
audio can lower the bar, never create an alert or a box. A wrong siren detection can only make
an already-flashing vehicle alert slightly earlier — a bounded failure. Without audio or ffmpeg
the pipeline is unchanged.

**When it fails.** Missing model (`models/yamnet/` is not in this checkout — tests skip), noise
or music that resembles a siren (bounded risk), and clips whose audio is dubbed/muted.

### 5.7 Decision, JSON and drawing

**How.** `build_record` drops inactive vehicles, rounds confidence to 4 decimals, emits
`lightbar_box_2d` only when known. `annotate` draws red boxes + “EMERGENCY conf”, a blue
lightbar box, the banner, the FPS and “SIREN HEARD”. The dev runner validates each record
before writing.

**Why it works.** The schema is a hard contract with the judge; validation makes a violation
loud instead of silent.

### 5.8 Render, FPS, and the DL Streamer path

**How.** Dev: `cv2.VideoWriter`. DLS: `vah264enc ! h264parse ! mp4mux`; the `gvapython`
callback receives `BGRx` frames, converts to BGR, runs `IouTracker` + `analyze_frame` /
`EmergencyDecider`, writes JSONL and annotates. There is deliberately **no `gvatrack` and no
`gvawatermark`** — the callback uses the dev tracker and drawing so both runners agree
(`src/runners/dls.py:27-42`).

**Why it works.** One source of truth for logic; GPU/NPU only where it pays (detector/encoder).

**When it fails.** `gvadetect` emits COCO labels; if the model metadata names differ, the
callback's whitelist (`car`, `bus`, `truck`) drops everything and the JSONL is empty. Frames
must arrive as `BGRx` or `cvtColor` fails. DL Streamer is not installed on macOS, so parity is
verified by tests and `--print`, not by running it here.

---

## 6. Truth table for “does this vehicle alert?”

```
flash verdict  ──►  blue   ─┐
                            ├─►  p_emergency tier  ──►  agent/neighbour rules  ──►  alert
red verdict (decider path)   ┘
siren (optional) ──► lowers cycles / enables red / +0.1 conf
```

- Blue flashing is necessary unless `p ≥ high` (then red counts) or a siren is heard (then red
  counts in the red pass).
- `mid` and `unknown` vehicles never alert by default, even with strong flashing.
- A vehicle is reported only while it is flashing or within `alert_hold_s` (1 s) of the last
  flash, and `vehicles` is empty when nothing is active.

---

## 7. Why it works — the five bets

1. **Temporal contrast beats object appearance.** Static blue is invisible to a differencer;
   a parked ambulance with lights off is correctly silent. This is the design's centre of
   gravity: everything else is support.
2. **Priors make it cheap.** Roof band, blue hue, 1–6 Hz rhythm. Each prior removes a class of
   false positives *and* shrinks the compute, which is why ~20–27 FPS is possible on a Mac CPU.
3. **History survives detection gaps.** Tracker + Kalman + `alert_hold_s` mean one missed
   detection does not reset the decision or flicker the output.
4. **Evidence is asymmetric.** Audio may only loosen; CLIP and OCR may only gate/boost. The
   system never invents an alert from weak evidence, which is why precision holds up.
5. **Every decision is explainable.** `FlashVerdict` exposes swing/cycles/Hz/correlation, the
   debug UI draws the masks and history, `eval_clips.py` reports *why* a vehicle dropped out.
   That is what lets tuning be evidence-driven instead of vibes.

---

## 8. Why it doesn't work (yet)

### 8.1 What we measured today

Re-running the scorer on the current tree (2026-12-01 17:56):

| Clip | Result | Evidence |
|---|---|---|
| `pos_us_speeding_fire_truck_dashcam` | missed | detections in 478/478 frames (max 8, tallest 659 px); blue swing max 1.15 %, **1 cycle**; red swing max 5.7 %, **1 cycle**; CLIP `p` median 0.017, max 0.243 |
| `neg_uk_red_light_day_dashcam` | clean now | 0 s false alarm (scoreboard said 5.7 s) |
| `neg_uk_road_rage_night_dashcam` | clean now | 0 s false alarm (scoreboard said 0.6 s) |

The two “false alarms” in `out/eval/scoreboard_after_fixes.md` were produced at 16:03, before
`2a2440e` (search only the top 15 % of the vehicle) and the 17:25 merge, so they do not describe
this tree. The scoreboard's FPS/lightbar columns also show it came from a different tool than
`eval_clips.py`. The current failure to fix is the **miss**, not those two negatives — settle it
with a full `base` run.

The miss has **two independent causes**, and fixing one is not enough:

1. **Rhythm**: 1 on/off cycle in the 1 s window → below `min_cycles = 2`. A vehicle passing
   fast, or lights that change once as it appears, cannot satisfy the rhythm test.
2. **Gate**: even if the rhythm passed, `p_emergency ≤ 0.243` (max) is always `mid`/`low`, so
   with `mid_alerts: false` the decider would drop it. US red-only lights also require `high`.

### 8.2 Structural limits (and the lever for each)

| Symptom | Why | Lever | How to verify |
|---|---|---|---|
| US red-only vehicle silent | red accepted only for `p ≥ high`; `use_red: false` in the flash config | raise CLIP scores (prompts/thresholds) so `p ≥ high`, or add an opt-in "red for mid" rule | inspect the `p` distribution per clip, then re-run the negatives |
| Fast pass silent | <2 cycles in a 1 s window | `min_cycles`, `window_s`, siren path | inspect swing/cycles in `play.py` for that clip |
| Far/small vehicle silent | detector confidence, `min_box_px` (24) gate, tiny roof band | 960 input, lower threshold, 960 INT8 | `scripts/compare_detectors.py` |
| Daytime blown-out lights missed | bright check is night-only | raise `bright_max_scene_brightness` (risk: reflections) | toggle on the day clip, watch negatives |
| Reflections false-alarm | differencing sees blinking reflections | `min_step_sharpness` 0.4, `reflection_sync_corr` 0.8 (off by default) | eval both tags on the full set |
| Hazard lights alert | sync penalty may not be enough | raise `hazard_sync_penalty`, lower `antiphase_bonus` | synthetic + real hazards |
| Occlusion loses the alert | Kalman drift, ID switch after 45 frames | longer coast, re-association gate | `scripts/compare_trackers.py --video` |
| CLIP misses real vehicles | domain shift, small/night crops, guessed thresholds | better prompts, shorter interval, GPU/NPU | score the clip with classifier off vs on |
| OCR reads nothing | lettering small/blurred/night; model files missing | larger detector input, mirror read, skip when < 80 px | `uv run python -m src.classify.ocr` on a crop |
| Siren never fires | `models/yamnet` missing in this checkout | `scripts/export_yamnet.py`, then test | `python -m src.audio clip.mp4` |
| JSONL empty in DL Streamer | label mismatch or `BGRx` caps missing | check `gva_callback.VEHICLE_LABELS`, `--print` | run one frame, inspect |
| FPS low | CPU encode, Python per-frame ops, OCR/CLIP | GPU encode (DLS), NPU/GPU CLIP, interval | `scripts/profile_pipeline.py` |

### 8.3 Process traps that make results look wrong

- **Stale numbers**: always re-run `eval_clips.py --tag base` on the current tree before
  comparing; a markdown scoreboard is not a tag.
- **No audio in eval**: `eval_clips.py` ignores the siren branch, so audio effects only show in
  the dev runner.
- **Mac FPS is not the KPI**: it measures the CPU-only dev path.
- **One clip is not a result**: the eval set has 26 labelled clips; tune on all of them.
- **`--set` only accepts real config fields**; unknown keys fail fast.

---

## 9. Config map — what to turn, and what it costs

| Section | Key knobs | Trade-off |
|---|---|---|
| `detector` | `conf_threshold`, `input_size`, `inference_interval`, `device` | recall vs speed; interval >1 relies on the tracker |
| `tracker` | `kalman`, `coast_frames`, `reassoc_dist`, `max_missed_frames` | occlusion survival vs ghost boxes |
| `flash` | `roof_band_frac`, hue ranges, `min_swing`, `min_cycles`, `min_hz/max_hz`, `min_confidence` | TTAL/recall vs false positives; the main tuning surface |
| `flash.bright_*` | `bright_max_scene_brightness`, `bright_val_min`, `bright_contrast_min` | catches blown-out night lights; risks reflections in daylight |
| `flash.reflection_*` | `min_step_sharpness`, `reflection_sync_corr`, `reflection_max_ratio` | drops reflections; risks dropping real synchronised lights |
| `flash.ignore_regions` | screen rectangles | removes logos/timestamps; per-clip |
| `classifier` | `high`, `low`, `mid_alerts`, `unknown_alerts`, `red_for_emergency`, `interval_frames`, `neighbour_gap` | precision vs recall; red acceptance |
| `ocr` | `enabled`, `min_box_px`, `interval_frames`, `max_attempts`, `boost` | evidence vs per-frame cost |
| `audio`/`siren` | `on_threshold`, `off_threshold`, `hold_s`, `hop_s` | siren sensitivity vs noise |
| `output` | `fps_overlay`, `draw_all_tracks` | presentation only |

Every key is a field in `src/config.py`; `config.yaml` must match, or `load_config` raises.

---

## 10. Where the time goes

| Stage | macOS CPU (dev) | i5-13420H CPU (from docs) |
|---|---|---|
| decode | ~5–8 ms | ~6 ms |
| detector (YOLO 640 INT8) | ~25–35 ms | ~17 ms |
| tracker + flash | ~5–8 ms | ~5–7 ms |
| CLIP (suspects only) | ~8 ms/frame averaged, ~40 ms per crop | same order |
| OCR (optional) | ~6 ms/frame averaged | 20–170 ms per read |
| encode (mp4v) | ~8–15 ms | ~10–12 ms |
| **whole pipeline** | **~20–27 FPS** | **~17 FPS** |

On the presentation laptop the detector goes to GPU (~5 ms) and encode to `vah264enc`, so the
budget shifts to Python and the flash logic. That is why the architecture insists on pure,
cheap functions in `src/flash/` and on profiling before optimising.

---

## 11. Tests — what each file guarantees

| Test file | Guarantees |
|---|---|
| `test_flash.py` | blinking blue detected within 1 s; alternating L/R detected; steady blue, no lights, too-fast flicker ignored; alert holds through gaps without flicker; lightbar follows a moving vehicle and expires; pale/washed-out thin bars detected; static pale blue ignored; ignore regions; ownership between overlapping vehicles; bright check (night only, blue confirmation, amber rejected); sharpness/reflection checks |
| `test_tracking.py` | coasting through dropouts, same ID, moving hidden vehicle keeps moving, predicted boxes stay in frame, re-association |
| `test_decision.py` | CLIP tier table, red only for `high`, mid/unknown defaults, OCR boost, neighbour drop, siren reaching the decider, classifier interval |
| `test_classify.py` | crop is square and keeps neighbours out, preprocessing, probability sums emergency prompts |
| `test_ocr.py` | accent/digit normalisation, fuzzy keyword matching, rendered + mirrored word read (**skipped** without OCR models) |
| `test_siren.py` | hysteresis/hold, red-only needs siren, siren alerts earlier, siren alone never flags; YAMNet and end-to-end (**2 skipped** without the YAMNet model) |
| `test_schema.py` | exact schema, empty vehicles when inactive, out-of-frame rejected, config loads, YOLO decode rescales |
| `test_gva_callback.py` | callback alerts + writes schema + draws, keeps a vehicle between detector runs |

Rule of thumb: logic changes need a synthetic test; config-only changes need an eval tag.

---

## 12. Learning path and experiments

**Read (≈45 min):** `src/runners/dev.py` → `src/flash/analyzer.py` → `src/flash/color.py` →
`src/flash/temporal.py` → `src/tracking.py` → `src/classify/decision.py`. Everything else is
support.

**Run:**

```bash
.venv/bin/python -m pytest -q                                   # 97 passed, 3 skipped
.venv/bin/python -m src.runners.dev clips/pos_pl_koszalin_ambulance.mp4 --out out/
.venv/bin/python scripts/play.py --clip koszalin                # debug viewer, layers d b m w l
.venv/bin/python scripts/eval_clips.py --tag base               # score all labelled clips
```

**Experiments that teach the most:**

1. **Break the rhythm.** `--set flash.min_cycles=3` → later alerts; `=1` → earlier and more
   false positives. Watch TTAL vs negatives.
2. **Turn the gate off.** `--set classifier.enabled=false` on the negatives → see what the
   flash logic alone lets through.
3. **Move the roof band.** `--set flash.roof_band_frac=0.35` → body reflections appear; `0.08`
   → small bars vanish.
4. **Try a reflection check.** `--set flash.min_step_sharpness=0.4` on the full set; notes in
   `VehicleResult.note` say what was dropped.
5. **Detector variants.** `scripts/compare_detectors.py clips/*.mp4 --device CPU` → 640 vs 960,
   INT8 vs FP16, threshold.
6. **Tracker variants.** `scripts/compare_trackers.py clips/*.mp4 --video` → watch the orange
   predicted boxes during occlusion.
7. **Audio.** Export YAMNet, then `python -m src.audio clip.mp4` and a dev run with sound.

**Debugging map — where to look first:**

| Symptom | Look at |
|---|---|
| no boxes at all | `yolo.py` letterbox/decode, `conf_threshold`, class IDs, DLS labels |
| boxes but never alert | `FlashVerdict.swing/cycles` vs thresholds, then `p_emergency` tier |
| alert too late | `min_cycles`, `window_s`, tracker warm-up, CLIP interval |
| alert flickers | `alert_hold_s`, tracker coasting |
| false alarm | which source flashed (`VehicleResult.source`), `note`, lightbar, CLIP tier |
| JSON invalid | `validate_record`, box clipping in tracker, frame size passed to `IouTracker` |
| low FPS | `scripts/profile_pipeline.py`, CLIP/OCR interval, encode |
| DLS empty JSONL | `gvadetect` labels, `BGRx` caps, callback imports |

---

## 13. Glossary

| Term | Meaning |
|---|---|
| **TTAL** | time to alert: seconds from clip start (or vehicle appearance) to the first alert |
| **HSV** | hue/saturation/value; OpenCV hue 0–179 |
| **Top-hat** | morphological op returning small bright spots: `image − opening(image)` |
| **Swing** | `max − min` of the lit-share series in the window |
| **Cycle** | one on→off→on transition pair; `count_transitions / 2` |
| **Hysteresis** | separate on/off thresholds so noise does not toggle the state |
| **IoU** | intersection over union of two boxes; the tracker's match score |
| **Kalman filter** | predicts state (position/size/velocity) and corrects it with measurements |
| **Coasting** | reporting a predicted box while the detector misses the vehicle |
| **CLIP** | image-text model; image embedding compared with text prompt embeddings |
| **Softmax / logit scale** | converts similarity scores into a probability distribution |
| **EMA** | exponential moving average (per-track smoothing of `p_emergency`) |
| **VA-API** | Linux hardware video decode/encode API used by the DLS pipeline |
| **JSONL** | JSON Lines: one object per line, line N = frame N |

---

## 14. Cheat sheet

```bash
# develop / inspect
.venv/bin/python -m src.runners.dev clips/X.mp4 --out out/ [--show]
.venv/bin/python scripts/play.py [--clip NAME] [--neg|--pos] [--list]
.venv/bin/python scripts/play.py -- --start 5        # args after -- go to the runner

# measure
.venv/bin/python scripts/eval_clips.py --tag base
.venv/bin/python scripts/eval_clips.py --tag try --set flash.min_cycles=1.5 --compare base
.venv/bin/python scripts/profile_pipeline.py clips/X.mp4 --device CPU --interval 1

# Intel
.venv/bin/python -m src.runners.dls clips/X.mp4 --out out/ --print
python -c "import openvino as ov; print(ov.Core().available_devices)"

# tests
.venv/bin/python -m pytest -q
```

Where to start when something is wrong: **check detections first, then the flash verdict, then
the CLIP tier, then the output writer.** In this project almost every “bug” is one of those four
gates.
