# Deep dive — how this program actually works

A code-level companion to the [project map](PROJECT-MAP.md). The map shows *what* is where;
this document explains *how* each method computes its answer, with the formulas, the data
structures, real numbers from this checkout, and the sharp edges you only see by reading the
source.

Read it with the code open. File references are relative to the repo root.

---

## 0. The mental model

The program answers three independent questions per frame, then combines them:

```
Q1  where are the vehicles?          YOLO11n + tracker          -> boxes with stable IDs
Q2  are their lights flashing?       src/flash (pure CV)       -> verdict + confidence per ID
Q3  is it an emergency vehicle?      CLIP (+ OCR)              -> p_emergency per ID
    (optional) is a siren heard?     YAMNet on the audio       -> boolean per frame
```

The final alert is essentially `Q2 AND Q3`, with two refinements: red lights are accepted only
when `Q3` is confident, and audio can only lower the bar for vehicles that already pass `Q2`.
Only Q1, Q3 and the siren/OCR extras use neural networks; the decision itself is classical
computer vision and signal processing, which is why it is inspectable.

The design bets, in order of importance:

1. **Flashing is a temporal property.** Static scene content cannot fake it; this replaces most
   appearance heuristics with a 1-second rhythm test.
2. **Priors shrink the problem.** Roof band, blue hue, 1–6 Hz — fewer pixels, fewer confusers.
3. **Cheap logic, expensive models only where needed.** YOLO once per frame, CLIP only on
   suspects every 10th frame, OCR only on flashing vehicles.
4. **Asymmetric evidence.** Audio/OCR can only soften the bar, never invent an alert.

---

## 1. End-to-end trace (dev runner)

`src/runners/dev.py:27-121` is the reference implementation. The order is deliberate:

```
load_config()                      config.yaml -> frozen dataclasses
VideoCapture(video)                -> src_fps, w, h
YoloDetector(cfg.detector)         OpenVINO compiled model
open_siren_listener(video, cfg)    -> listener | None, status string
IouTracker(cfg.tracker, frame_size=(w, h))
FlashState()                       per-track histories (empty)
EmergencyDecider(cfg, fps)         only if classifier.enabled

for idx, frame in enumerate(video):
    if idx % inference_interval == 0:
        boxes, ids = tracker.update([d.box for d in detector(frame)])
    else:
        boxes, ids = tracker.predict()

    siren = listener.heard_at((idx + 1) / src_fps) if listener else False

    if decider:
        result = decider.step(frame, boxes, ids, siren=siren)
    else:
        result = analyze_frame(frame, boxes, ids, state, src_fps, cfg.flash, siren=siren)
        prune(state, cfg.tracker.max_missed_frames)

    record = build_record(result); validate_record(record, w, h); jsonl.write(record)
    annotate(frame, result, fps, cfg.output.draw_all_tracks)
    if decider: decider.draw(frame)
    writer.write(frame)
    fps = meter.tick()              # after the write: whole-pipeline FPS
```

Ordering reasons:

- **Audio before analysis**: the siren flag for this frame must be known when the verdict is
  computed; `heard_at(t)` only reads audio up to `t`, so no future leakage.
- **JSON before drawing**: annotation cannot change the record.
- **FPS after encode**: this is the only number that answers the KPI honestly.
- **Validation before write**: a schema violation fails the run, not the judge.

The DL Streamer runner (`src/runners/dls.py`, `gva_callback.py`) performs the same sequence
inside a `gvapython` callback; see §3.16.

---

## 2. State: what lives between frames

Everything the pipeline remembers is in these objects. Nothing else is global.

### `FlashState` / `TrackHistory` (`src/flash/analyzer.py:22-52`)

| Field | Type | Length | Meaning |
|---|---|---|---|
| `state.frame_idx` | int | — | global frame counter, incremented once per `analyze_frame` |
| `state.tracks` | dict[int, TrackHistory] | live tracks | history keyed by track ID |
| `scores` | deque[float] | `win` | lit share of the roof band, per frame |
| `left` / `right` | deque[float] | `win` | same, per half of the band |
| `rois` | deque[ndarray] | `diff_lag_frames` | resized BGR band, for differencing |
| `bright` / `bright_left` / `bright_right` | deque[float] | `win` | blown-out-light series |
| `box_blue` | deque[float] | `win` | blue share over the whole box |
| `lightbar_roi` | box or None | — | lightbar in ROI coordinates |
| `lightbar_frame` | int | — | last frame a lightbar was found |
| `flash_frame` | int or None | — | last frame the track flashed |
| `flash_conf` | float | — | confidence at that frame |

`win = max(min_samples, round(window_s * fps))` → at 30 fps with the defaults, **30 samples**.
`prune()` deletes a track whose `last_frame` is older than `frame_idx - max_missed_frames`.

### `IouTracker` state (`src/tracking.py:81-95`)

| Field | Meaning |
|---|---|
| `_tracks[tid].box` | last detection, or the predicted box while missed |
| `.kf` | `BoxKalman` (8-state) or `None` if `tracker.kalman` is false |
| `.missed` | detector **runs** in a row without a match (not frames — see §7) |
| `.hits` | detector runs with a match; `>= min_hits_to_coast` = confirmed |
| `.ref_size` | largest side seen while matched; used by re-association |
| `_next_id` | monotonic ID source |

### `EmergencyDecider` state (`src/classify/decision.py:69-97`)

| Field | Meaning |
|---|---|
| `blue_state`, `red_state` | two independent `FlashState`s (blue-only and blue+red passes) |
| `p` | per-track EMA of CLIP `p_emergency` |
| `last_cls`, `last_ocr`, `ocr_tries` | scheduling counters |
| `words` | sticky OCR keyword per track |
| `frame_idx` | decider's own counter (used for intervals) |
| `_last_tracks` | last blue-pass results, for drawing `p_emerg` |

### `AudioReader` (`src/audio/decode.py:61-125`)

Streams from an ffmpeg pipe; keeps one 0.975 s buffer, the number of decoded samples, and an
EOF flag. Memory stays flat regardless of clip length.

---

## 3. The methods, one by one

### 3.1 Letterboxing (`src/detect/yolo.py:22-31`)

Scale by the longest side, pad with grey 114 to a square:

```
s      = size / max(h, w)
nw, nh = round(w*s), round(h*s)
pad_x  = (size - nw) // 2
pad_y  = (size - nh) // 2
out    = full(size, size, 114); out[pad_y:pad_y+nh, pad_x:pad_x+nw] = resize(frame)
```

| Input | scale | model content | padding |
|---|---|---|---|
| 1920×1080 | 1/3 | 640×360 | `(0, 140)` |
| 720×1280 (portrait) | 0.5 | 360×640 | `(140, 0)` |

**Consequence:** in a portrait 720×1280 clip a 147×127 px vehicle becomes **73×63 px** in the
model input. Small-object recall is inherently worse there; the 960-input experiment exists
for exactly this.

### 3.2 YOLO head decoding + NMS (`yolo.py:34-67`)

```python
preds = output[0].T                 # (N, 4+80)
class_ids = preds[:, 4:].argmax(1)
scores    = preds[arange(N), class_ids]
keep      = (scores >= conf) & isin(class_ids, {2,5,7})
x0 = (cx - w/2 - pad_x) / s         # back to frame pixels
...
NMSBoxes(...)                       # conf_threshold, nms_iou=0.5
clip to [0, w-1] × [0, h-1]
```

The head is assumed to already contain probabilities (Ultralytics export). `decode` maps every
box back through `(pad, scale)` before NMS, so NMS and the output work in original-frame
coordinates. **Why it matters:** forgetting the un-letterbox is the classic bug that makes boxes
drift towards the centre.

### 3.3 Data association: greedy IoU + re-association (`src/tracking.py:97-183`)

`iou(a,b) = |a∩b| / (|a| + |b| - |a∩b|)`.

Association is a greedy maximum-IoU matching, not Hungarian:

1. Build every `(iou, track, detection)` pair, sort descending.
2. Accept while `iou >= iou_match` (0.3) and neither side is used.
3. Second pass for unmatched **confirmed** tracks (`hits >= 3`): centre distance divided by the
   vehicle size must be `<= reassoc_dist * (1 + missed / coast_frames)` (gate widens while
   hidden), and the detection size must be within 0.25×–2× the reference size.
4. Unmatched detections spawn new tracks with `hits = 1`.

| Example | IoU | match at 0.3? |
|---|---|---|
| A=(0,0,100,100), B=(10,10,110,110) | 8100/11900 = 0.68 | yes |
| A=(0,0,100,100), B=(50,50,150,150) | 2500/17500 = 0.14 | no |

**Why greedy:** with <15 vehicles the optimal assignment is not worth the complexity; greedy
IoU is the SORT baseline and is deterministic. **Failure:** two identical vehicles crossing can
swap IDs; a vehicle hidden long enough gets a new ID and loses its flash history.

### 3.4 Kalman filter (`src/tracking.py:48-78`)

State `x = [cx, cy, w, h, vcx, vcy, vw, vh]`, constant velocity, `dt = 1` frame:

```
F = [[I, I], [0, I]]            (8×8)
H = [I, 0]                       (4×8)

predict:  x <- F x
          P <- F P Fᵀ + Q
          Q = diag([pos_std*w, pos_std*h, pos_std*w, pos_std*h,
                    vel_std*w, vel_std*h, vel_std*w, vel_std*h])²
update:   R = diag((pos_std * [w,h,w,h])²)
          S = H P Hᵀ + R
          K = P Hᵀ S⁻¹
          x <- x + K (z - H x)
          P <- (I - K H) P
```

Initialisation: `P = diag([2·pos_std·s, 10·vel_std·s])²` with `s = [w,h,w,h]` — position is
trusted more than the unknown initial velocity. Noise **scales with box size**, so a 600 px
truck and a 60 px car behave similarly.

Two practical additions:

- **`freeze_size()`** on the first miss zeroes `vw, vh`: a partial occlusion makes the box
  shrink, and without the freeze the filter would learn “this vehicle is getting smaller”.
- **`_advance()` is called every frame** (inside both `update()` and `predict()`), so predicted
  boxes move even while the detector is skipped. `update()` matches detections against these
  predicted boxes, then overwrites the box with the detection.

**1-D intuition** (position `p`, velocity `v`, `H=[1,0]`), starting `p=100, v=0`,
`P=diag(25,4)`, `Q=diag(4,1)`, measurement `z=106`, `R=9`:

```
predict:  p = 100, v = 0
          P = [[29,4],[4,4]] + [[4,0],[0,1]] = [[33,4],[4,5]]
update:   S = 33 + 9 = 42
          K = [33/42, 4/42] = [0.786, 0.095]
          p = 100 + 0.786·6 = 104.71
          v = 0   + 0.095·6 = 0.571   <- velocity is learned from the position error
```

Next frame the prediction starts from `p ≈ 105.3`, i.e. the box moves by itself. That is the
whole trick behind “the box keeps moving while the tree hides the vehicle”.

### 3.5 Roof band and ROI (`src/flash/color.py:15-32`)

```
top    = y0 - roof_extend_up_frac · bh        (0.15)
bottom = y0 + roof_band_frac · bh             (0.15)
band   = clip(top .. bottom, x0 .. x1)
ROI    = resize(band, (96, 32), INTER_AREA)
```

So the band is ~30 % of the vehicle height, mostly above the detected body. Examples:

| Vehicle box | Height | Band | Band size |
|---|---|---|---|
| (800,400)–(1100,600), 1080p | 200 | y 370–430 | 300 × 60 |
| (565,780)–(712,907), portrait | 127 | y 761–799 | 147 × 38 |

**Why:** lightbars sit on the roof; the band removes brake/turn/grille lights *and* cuts the
pixel work. `roof_band_frac = 0.35` was tried and caught body paint/reflections, hence 0.15.

### 3.6 Colour segmentation (`color.py:59-92`)

Computed on the **native band**, not on the resized ROI (a 2–3 px bar would vanish in the
resize). Two ways to be “lit”:

1. **Saturated light:** hue ∈ [100, 130] ∧ sat ≥ 120 ∧ val ≥ 170 (OpenCV H is 0–179).
2. **Pale daylight LED:** `B − max(G,R) ≥ 30` ∧ `B ≥ 150`. Daylight LEDs clip to pale
   blue-white and fail the saturation test.

The pale rule is gated by a **white top-hat**:

```
k = max(3, odd(round(min(H,W) · 0.15)))
tophat = V - opening(V, ellipse(k))
pale accepted only if tophat >= 40
```

Top-hat keeps small bright spots and rejects large bright/flat regions (paint, sky). The final
mask is dilated by `dilate_px = 2` (`5×5` kernel), so a white-clipped LED core with a blue halo
still counts.

| Parameter | Default | Effect if increased |
|---|---|---|
| `sat_min` | 120 | stricter colour → fewer reflections, misses pale LEDs |
| `val_min` | 170 | ignores dim lights (far/night) |
| `blue_excess_contrast_min` | 40 | rejects sky/paint reflections, may miss lit signs |
| `dilate_px` | 2 | merges blobs, raises coverage, blurs the lightbar box |

### 3.7 Differencing and lightbar (`color.py:111-115`, `analyzer.py:200-208`)

```
moving  = |V(roi_t) - V(roi_{t-2})| >= 40          (resized 96×32 BGR)
lit     = coverage_t > 0                            (colour mask, downscaled)
lightbar_mask = lit AND moving
blobs   = connectedComponentsWithStats(lightbar_mask, connectivity=8)
box     = union of components with area >= 4       (ROI coordinates)
```

The box is stored in **ROI coordinates** and mapped onto the current band (`roi_to_frame`), so
it follows the vehicle as the box moves; it is shown for `lightbar_hold_s` (0.5 s) after the
last observation. `blobs_bbox` is the union of **all** components, not only the largest.

**Why:** a static blue car never moves pixels, so it never becomes a lightbar; only the lit
pixels that also switch are reported. **Failure:** ego-motion moves every pixel, so the change
mask is noisy; the temporal verdict, not the lightbar, is what protects the alert.

### 3.8 Temporal verdict (`src/flash/temporal.py:67-109`)

This is the decision core. Input: three series of equal length (total, left half, right half).

```
if n < min_samples:  no verdict (all zeros)

arr = argmax over {scores, left, right} of (max - min)     # picks the most informative series
swing = max(arr) - min(arr)
on_t  = min + 0.6·swing ; off_t = min + 0.4·swing          # hysteresis
edges = on/off transitions of arr through on_t / off_t
cycles = edges / 2
hz     = cycles / (n / fps)
corr   = Pearson(left, right)                              # -1 anti-phase, +1 in sync
sharp  = mean of the top round(2·cycles) |Δarr| / swing     # 1 = instant switching
```

Gates, in order:

```
if min_step_sharpness > 0 and sharp < min_step_sharpness: reject   # drifting reflection
if swing < min_swing (0.01): reject
if cycles < min_cycles (2):  reject
if not (1 <= hz <= 6):       reject
```

Confidence:

```
swing_part = min(1, swing / (2·min_swing))
cycle_part = min(1, cycles / (min_cycles + 1))
conf = 0.5·swing_part + 0.5·cycle_part
if corr <= -0.3: conf += 0.15      # anti-phase: alternating lights
if corr >= +0.7: conf -= 0.3       # in sync: hazard lights
if siren:        conf += 0.10
flashing = conf >= min_confidence (0.5)
```

Why these choices:

- **Hysteresis** prevents noise around a threshold from inflating the edge count.
- **Max over total/left/right** is essential: an alternating left/right bar keeps the total
  almost constant, and would look flat if only the total were used.
- **Anti-phase vs sync** encodes the difference between alternating emergency lights and
  hazards.
- **Rate gate** rejects 50/60 Hz flicker and slow drifts.

### 3.9 Brightness check (`src/flash/analyzer.py:93-114, 212-226`)

A second, colour-blind detector for lights so overexposed they clip to white:

```
bright = (V >= 240) AND (S <= 80) AND (tophat >= 40)
```

It runs only when the scene is dark (`scene_brightness(frame) <= 100`), where clipping is
common; in daylight it mostly fires on reflections. Its series go through the same `decide()`
with `min_swing = 0.004`, and a bright flash is accepted only if some emergency colour was seen
in the search area within the window (`box_blue` max ≥ 0.01). Search area is the roof band by
default (`bright_region: roof`); `box` would scan the whole vehicle but is noisier.

**Caveat:** `blue_seen` is computed from the emergency-colour mask of the current pass. In the
blue pass that is blue only; in the red pass red counts too. The variable name is narrower than
its behaviour.

### 3.10 Ownership and ignore regions (`color.py:118-147`)

- `blank_other_vehicles`: a lit pixel inside another vehicle's box is assigned to that vehicle
  when it lies above this vehicle's own roof, or when the other vehicle is nearer
  (`other.y1 > own.y1`) and occludes it. This stops an ambulance's lights spilling onto the
  parked cars beside it.
- `blank_ignored`: zeroes mask pixels inside fractional screen rectangles (logos, timestamps).

### 3.11 Holds (`analyzer.py:240-250`)

```
if flashing:  flash_frame = idx; flash_conf = conf_now
active = flash_frame is not None and idx - flash_frame <= alert_hold (30 frames = 1 s)
confidence = conf_now if flashing else flash_conf
```

A vehicle stays “active” for up to 1 s after its last flash, with the last confidence. This is
what makes the output stable during an off-period instead of blinking every 250 ms. The
lightbar has a separate 0.5 s hold.

### 3.12 CLIP gate (`src/classify/clip.py`, `decision.py`)

**Crop and preprocess.** Grow the box by `crop_pad = 0.1` per side, clip to the frame, letterbox
to a square with grey 114, resize to 224 with bicubic, BGR→RGB, `/255`, normalise with CLIP
statistics (`mean [0.4815, 0.4578, 0.4082]`, `std [0.2686, 0.2613, 0.2758]`), CHW.

**Score.** `img_embedding` is normalised; `logits = logit_scale · img · textᵀ` with
`logit_scale = 100` (read from `models/clip_b32/labels.json`); softmax over the **21 prompts**
(5 emergency + 16 other); `p_emergency = sum of softmax over emergency prompts`.

**Scheduling.** A track is classified when its swing ≥ `suspect_swing_frac × min_swing`
(0.5 × 0.01 = 0.005) or it is active, and at most every `interval_frames` (10). `p` is smoothed:

```
p <- 0.5·p_new + 0.5·p_old        (ema)
```

Boxes shorter than 24 px return `None` (too small to judge).

**Tiers** (`decide_vehicle`):

| Tier | Condition | Result |
|---|---|---|
| high | `p >= 0.5` | alert if blue **or** red verdict is active; confidence = flash·p |
| mid | `0.2 <= p < 0.5` | alert only if `mid_alerts` (false) and blue conf ≥ 0.7 |
| low | `p < 0.2` | never |
| unknown | `p is None` | alert only if `unknown_alerts` (false) |

**Neighbour suppression.** If a `high` vehicle is reported, other reported vehicles within
`neighbour_gap × width` of it are dropped — lights spill onto adjacent cars.

**Cost.** One OpenVINO inference per crop, done in a Python loop; ~40 ms/crop on CPU. The
suspect gate and 10-frame interval are what keep this near 8 ms/frame on average.

### 3.13 OCR (`src/classify/ocr.py`)

RapidOCR (PP-OCR det + rec ONNX) on the OpenVINO backend; classifier/cls disabled.

1. Crop the vehicle (+5 %), skip if the shorter side < 80 px.
2. Run det + rec; keep lines with score ≥ 0.6.
3. Normalise: uppercase, NFKD strip accents, `Ł→L`, `0→O`, `1→I`, `5→S`, keep A–Z.
4. Match keywords: exact substring first (longest wins); otherwise fuzzy edit distance against
   windows of length `len(kw) ± tol`, where `tol = 0` (≤4 letters), `1` (≤7), `2` (≥8).
5. If no hit and `try_mirrored`, read the horizontally flipped crop (AMBULANCE on bonnets).
6. A hit sets `p_emergency >= 0.9` for that track, sticky.

Scheduling: only flashing vehicles that CLIP does not already rate high; every 15 frames, at
most 3 attempts per track and 1 read per frame, round-robin. Cost 20–170 ms per read.

### 3.14 Siren (`src/audio/*`, `src/detect/yamnet.py`)

- ffprobe finds the first audio stream; ffmpeg streams mono float32 at 16 kHz.
- `AudioReader.window(t)` returns the last 0.975 s ending at `t` (15600 samples), zero-padded
  at the start and frozen after EOF.
- Every `hop_s = 0.5 s`, YAMNet scores 521 AudioSet classes; the siren score is the max over
  five configured class names.
- Hysteresis: on at 0.25; stays on until score < 0.12 **and** 2 s since the last strong score.
- Fusion: while heard, `min_cycles` becomes 1.5, red is allowed in the red pass (the blue pass
  keeps `siren_enables_red = False`), and confidence gets +0.1.

Because the flag is only consumed by vehicles that already flash, a false siren cannot create
an alert. That asymmetry is the safety property.

### 3.15 Output (`src/output/*`)

`build_record` has two shapes only:

```python
{"emergency_active": False, "vehicles": []}
{"emergency_active": True,  "vehicles": [{"confidence": ..., "box_2d": [...],
                                          "lightbar_box_2d": [...]?}]}
```

`validate_record` enforces exactly two top-level keys, bool, empty-when-inactive, confidence
range, integer boxes inside the frame. JSONL is minified, one line per frame; the writer is a
context manager that closes the file.

### 3.16 DL Streamer variant (`src/runners/dls.py`, `gva_callback.py`)

```
filesrc → decodebin3 → gvadetect (YOLO) → videoconvert → BGRx
       → gvapython (EmergencyCallback) → gvafpscounter
       → videoconvert → vah264enc → h264parse → mp4mux → filesink
```

There is deliberately **no `gvatrack` and no `gvawatermark`**: the callback uses the same
`IouTracker`, `analyze_frame`/`EmergencyDecider`, writer and `annotate`, so the two runners
produce the same decisions. `gvadetect` supplies labels; `VEHICLE_LABELS = {car, bus, truck}`
filters them. The callback converts `BGRx` to BGR for analysis (the `BGRx` caps are set in the
pipeline) and writes into the same buffer for annotation.

---

## 4. Worked examples with real numbers

All numbers below are from this checkout (macOS, CPU), captured 2026-12-01.

### 4.1 Geometry: a passing ambulance

Koszalin clip: 720×1280 portrait, 30 fps. At the first alert the track box is
`(565, 780, 712, 907)`.

```
bh = 907 - 780 = 127
top    = 780 - 0.15*127 = 761
bottom = 780 + 0.15*127 = 799
band   = 147 × 38 px = 5 586 px
ROI    = 96 × 32
```

In the 640 model input this vehicle is `147·0.5 × 127·0.5 = 73 × 63` px — small, which is why
CLIP quality and the 960-input question matter.

### 4.2 What “swing = 0.01” means

Coverage is the share of the band that is lit, measured on the 96×32 ROI (3072 cells):

| Swing | ROI cells | Native band px (Koszalin) |
|---|---|---|
| 1 % (threshold) | ~31 | ~56 |
| 3.9 % (Koszalin at alert) | ~120 | ~219 |

A thin 2–3 px light bar is therefore a *small* fraction, and `min_swing = 0.01` is deliberately
low. Dilation by 5×5 increases the lit area substantially, which is why the numbers are small
but not tiny.

### 4.3 A passing verdict (Koszalin, track #3)

First alert: **frame 31, 1.03 s**, confidence 0.833. The 24-sample window at that frame:

```
0.0 ×15, 0.0095, 0.0033, 0.0037, 0.0111, 0.0243, 0.0156, 0.0392, 0.0
```

```
min = 0.0, max = 0.0392, swing = 0.0392
on_t = 0.0235, off_t = 0.0157
edges: ON@20 (0.0243), OFF@21 (0.0156), ON@22 (0.0392), OFF@23 (0.0)  -> 4 edges
cycles = 2.0
duration = 24/30 = 0.8 s      -> hz = 2.5
swing_part = min(1, 0.0392/0.02) = 1.0
cycle_part = min(1, 2/3) = 0.667
conf = 0.5·1.0 + 0.5·0.667 = 0.833        (no phase bonus: lr_corr = 0)
```

Notice how **hysteresis** shapes this: `0.0156` is only 0.0001 below `off_t`, but it is an OFF
edge because the window max (0.0392) sets the thresholds. And the two “cycles” happen in the
last 4 frames (0.13 s), yet the rate gate sees 2.5 Hz because `hz` divides by the whole 0.8 s
sample duration. Both are worth remembering when tuning.

### 4.4 A failing verdict (the missed fire truck)

Same computation on `pos_us_speeding_fire_truck_dashcam` (478 frames):

| Pass | Best swing | Cycles | Transitions | Max confidence | Series tail |
|---|---|---|---|---|---|
| blue | 0.0115 | 0.5 | 1 | 0.00 | `… 0, 0.0027, 0.0057` |
| red | 0.0570 | 0.5 | 1 | 0.00 | `… 0, 0.0285` |

Both have **one** edge in the window, so `cycles = 0.5 < 2`. The red pass sees a single strong
frame (a red light switching on as the truck passes), not a rhythm. And CLIP on the biggest box
scores `p` median 0.017, max 0.243 — below the 0.5 gate. **Two independent gates fail**, which
is why “raise recall” needs two changes, not one.

Note the swing/cycles discrepancy: `swing` is taken from whichever of total/left/right has the
largest range, while the printed series is the **total**. So a reported swing can exceed
`max(series) - min(series)` (0.0115 vs 0.0057 here). When debugging, look at all three series.

### 4.5 CLIP softmax, by hand

Toy logits for 4 prompts `[3.0, 1.0, 0.5, -1.0]`, first two emergency:

```
shift:  [0, -2, -2.5, -4]
exp:    [1.000, 0.135, 0.082, 0.018]   sum = 1.235
probs:  [0.810, 0.110, 0.066, 0.015]
p_emergency = 0.810 + 0.110 = 0.920     -> high tier
```

A 21-prompt set works the same way; only the mass on the emergency prompts matters.

---

## 5. Cost model

Measured with `scripts/profile_pipeline.py` on this Mac, 720×1280, 200 frames,
2.7 vehicles/detection, no CLIP (flash-only path):

| Stage | ms/frame | Share |
|---|---|---|
| decode | 0.43 | 1.0 % |
| preprocess (letterbox + RGB/CHW) | 0.83 | 1.9 % |
| **inference (YOLO11n INT8, CPU)** | **31.52** | **72.4 %** |
| postprocess (decode + NMS) | 0.75 | 1.7 % |
| track (IoU + Kalman, 2.7 veh) | 0.14 | 0.3 % |
| **flash logic** | **5.41** | **12.4 %** |
| output (JSON + annotation) | 0.14 | 0.3 % |
| encode (mp4v) | 4.34 | 10.0 % |
| **total** | **43.56** | **23.0 FPS** |

The dev runner with CLIP enabled adds ~8 ms/frame average (suspects only) and a second flash
pass (~4 ms on the i5 reference), which is why end-to-end runs land around 20–27 FPS here. On the i5 laptop the detector is
~17 ms and CPU encode ~10–12 ms, so the bottleneck mix changes; on the presentation laptop the
detector moves to GPU (~5 ms) and encode to `vah264enc`.

Complexity per frame: `O(V)` masks over roof bands, `O(T·D log(TD))` association, `O(ROI)`
connected components (3072 cells), `O(V)` CLIP calls at most. V = vehicles, T = tracks,
D = detections.

---

## 6. Parameter sensitivity

| Parameter | Raise it → | Main risk | Default |
|---|---|---|---|
| `min_cycles` | later alert, fewer FPs | misses fast passes | 2 |
| `window_s` | more context, more stable Hz | slower adaptation to bursts | 1.0 |
| `min_swing` | fewer weak lights | misses thin/far bars | 0.01 |
| `min_hz` / `max_hz` | narrower rhythm band | rejects real strobe patterns | 1 / 6 |
| `roof_band_frac` | more search area | body paint/reflections | 0.15 |
| `diff_threshold` | only stronger changes | misses dim switching | 40 |
| `dilate_px` | fatter mask | merges blobs, blurs lightbar | 2 |
| `min_confidence` | stricter alert | later/no alert | 0.5 |
| `alert_hold_s` | fewer flickers | alert lingers after lights off | 1.0 |
| `classifier.high` | red trusted less | US red-only misses | 0.5 |
| `classifier.low` | stricter mid band | suppresses uncertain real vehicles | 0.2 |
| `mid_alerts` / `unknown_alerts` | more recall | most false alarms on real clips | false |
| `neighbour_gap` | more neighbour suppression | drops a genuinely separate vehicle | 0.5 |
| `interval_frames` (CLIP) | cheaper | slower tier updates | 10 |
| `inference_interval` | faster | tracker predictions dominate; coast units change (§7) | 1 |
| `coast_frames` | longer survival | ghost boxes | 30 |
| `max_missed_frames` | longer memory | old IDs linger | 45 |
| `siren.on_threshold` | stricter siren | misses distant sirens | 0.25 |

Interactions to respect when tuning:

- `min_cycles`, `min_hz`, `window_s` are one system. Raising the window without the rate gate
  makes fast bursts look slow (see §4.3).
- `roof_band_frac` and `min_swing` trade search area against dilution: a taller band raises the
  denominator and lowers coverage, so the same lights produce smaller swing.
- `classifier.high` and `red_for_emergency` together decide whether US red lights exist at all.
- The bright check is gated by scene brightness; tuning its thresholds in daylight does nothing.

---

## 7. Sharp edges found by reading the code

Observations, not necessarily bugs. Each says what to check before changing behaviour.

1. **Coast windows count detector runs, not frames.** `missed` is incremented only in
   `update()` (`tracking.py:118-125`); `predict()` advances boxes without incrementing it.
   With `inference_interval = 3`, `coast_frames = 30` means 90 video frames (~3 s), not ~1 s as
   the config comment says. With interval 1 they coincide. *Check:* a unit test with
   `interval > 1`.
2. **Rate is computed over the sample count, not between edges.** `hz = cycles / (n/fps)`
   (`temporal.py:88-89`). A fast burst at the end of a mostly-empty window passes as a low rate
   (Koszalin: 2 cycles in 4 frames → 2.5 Hz). *Impact:* the rhythm gate is weaker than it looks;
   the cycle count is doing most of the work.
3. **Hysteresis thresholds are relative to the window min/max.** One bright frame sets the
   scale: in Koszalin, `off_t = 0.0157` and a sample of `0.0156` counted as OFF. Thin, noisy
   signals are therefore fragile. *Alternative:* absolute thresholds or a percentile.
4. **`swing` and the diagnostics series can disagree.** `decide` picks the max-range series
   among total/left/right, but `VehicleResult` keeps only the total. Miss example: 0.0115
   reported vs 0.0057 in the printed total series. *Check:* inspect `left`/`right` too.
5. **`blue_seen` is a misnomer.** In the red pass, red pixels satisfy it; in the blue pass only
   blue does (`analyzer.py:93-114`). Behaviour is fine; the name causes confusion when reading
   logs.
6. **The bright check needs a colour confirmation.** A red-only, blown-out light in the blue
   pass cannot qualify; in the red pass it can. This is the EU-first bias again.
7. **Reflection suppression is opt-in.** `min_step_sharpness = 0` and
   `reflection_sync_corr = 0` by default (`temporal.py:93`, `analyzer.py:232`). The mechanisms
   exist but are not active until measured.
8. **`_mark_reflections` indexes the pending tuple by position** (`pending[b][7] = …`). Adding
   a field to that list silently shifts the indices. A small dataclass would be safer.
9. **CLIP calls are one crop at a time.** `EmergencyClassifier.__call__` loops boxes and calls
   `embed` per box. Batching would cut overhead if suspect counts grow.
10. **No validation in the DLS path.** The dev runner validates every record; the callback
    writes `build_record` directly (`gva_callback.py:74`). A schema bug would pass silently on
    the laptop.
11. **Cleanup relies on `__del__`.** `dls.py` does not call `callback.close()`; a killed process
    could leave the JSONL unflushed. The dev runner closes the writer explicitly.
12. **Config defaults can differ from `config.yaml`.** `ClassifierConfig.enabled` defaults to
    `False` in `src/config.py` but is `true` in `config.yaml`. The file wins when present, but a
    missing section changes behaviour. Keep both in sync.

---

## 8. How to verify any claim here

- **Per-stage timing**: `scripts/profile_pipeline.py … --frames 200` (numbers above).
- **Temporal math**: run the dev pipeline over a clip and print `state.tracks[tid].scores`;
  that is exactly what produced §4.3/§4.4.
- **Tier/decision math**: `tests/test_decision.py` has a table-driven test of `decide_vehicle`.
- **Tracker truth**: `tests/test_tracking.py` covers coasting, same-ID re-association and frame
  clipping.
- **Schema**: `tests/test_schema.py` and the dev runner's per-frame validation.
- **What the model sees**: `scripts/play.py` debug viewer, keys `d b m w l` for layers, `n` for
  the next track.

---

## Appendix A — symbols

| Symbol | Meaning |
|---|---|
| `s` | letterbox scale |
| `band` | roof-band rectangle in frame pixels |
| `ROI` | 96×32 resized band |
| `swing` | window `max - min` of the lit share |
| `cycles` | on/off edge pairs / 2 |
| `hz` | `cycles / (n / fps)` |
| `corr` | Pearson correlation of left/right light series |
| `sharp` | mean of largest frame-to-frame jumps / swing |
| `p` | `p_emergency`, CLIP probability mass on emergency prompts |
| `z` | Kalman measurement `[cx, cy, w, h]` |
| `P`, `Q`, `R`, `K` | covariance, process noise, measurement noise, gain |

## Appendix B — file → method index

| File | Methods |
|---|---|
| `src/detect/yolo.py` | letterbox, YOLO head decode, NMS, frame rescale |
| `src/tracking.py` | IoU, greedy matching, re-association, Kalman, coasting, clipping |
| `src/flash/color.py` | roof band, HSV/pale-blue masks, top-hat, differencing, ownership |
| `src/flash/blobs.py` | connected components, union bbox, ROI→frame mapping |
| `src/flash/temporal.py` | hysteresis transitions, Pearson correlation, sharpness, confidence |
| `src/flash/analyzer.py` | per-frame orchestration, history, bright check, holds |
| `src/classify/clip.py` | crop/preprocess, embedding, softmax over prompts |
| `src/classify/decision.py` | tiers, red gate, EMA, neighbour drop, OCR scheduling |
| `src/classify/ocr.py` | OCR, normalisation, Levenshtein window matching |
| `src/audio/*` | streaming decode, YAMNet scoring, siren hysteresis |
| `src/output/*` | schema build/validate, JSONL, annotation |
| `src/runners/*` | dev loop, GStreamer pipeline, callback parity |

## Appendix C — further reading

- [PROJECT-MAP.md](PROJECT-MAP.md) — broader, with the visual map.
- [STATUS.md](STATUS.md) — current numbers and next steps.
- [kalman-tracking.md](kalman-tracking.md) — the tracker design and measured occlusion cases.
- [emergency-classifier.md](emergency-classifier.md) — CLIP/OCR design and limitations.
- `CLAUDE.md` — the task, scoring and hard requirements.
