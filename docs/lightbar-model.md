# Lightbar model (assist only)

A small YOLO11n detector trained on our clips finds the **lightbar on a vehicle crop**. It runs
asynchronously on the **NPU** (falls back to CPU where there is none) and only on tracks whose
lights already swing, at most every `lightbar.every_n_frames` frames per track.

**It never decides alone and never removes an alert.** The flash logic stays the judge of
"active". The model only helps:

| Where | What it does | Config |
|---|---|---|
| `lightbar_box_2d` | box from the model instead of the colour blobs (tighter, steadier at night) | `prefer_model_box` |
| Time-to-Alert | a sure lightbar (score ≥ `fast_min_score`) needs only `fast_min_cycles` flash cycles | `fast_min_*` |
| Confidence | `max(flash, blend)`: can only go up; a borderline flash on a clear lightbar counts | `fusion_weight` |
| CLIP gate | a blue-flashing vehicle CLIP can't judge (tiny / dark box → p unknown, or 'mid') alerts if the model saw its lightbar ≥ `vouch_min_hits` times. CLIP 'low' is never overridden | `vouch_*` |

`no_lightbar_penalty` stays 0: the model is weaker at night and on unseen vehicles, and a miss
must not hurt a real alert.

Code: `src/flash/lightbar.py` (pure helpers: crop geometry, hints, fusion, vouching),
`src/detect/lightbar.py` (OpenVINO `AsyncInferQueue`, `open_lightbar_stage` with CPU fallback),
wired into `analyze_frame`, `EmergencyDecider.step`, the dev runner and the gvapython callback.

## Model and data

`models/lightbar_int8_openvino_model/lightbar.xml` (INT8, static 1×3×224×224, 3 MB).
Data: 519 full frames from 50 clips labelled in Roboflow (321 with a lightbar, one box over the
whole bar, also in its dark phase), cut into vehicle crops with the run-time crop geometry,
split **by clip** (validation = 8 unseen clips, 3 at night).

On the 8 unseen clips (crops with a lightbar where the model finds it / false boxes):

| | first model (v0, 191 frames) | this model (v3, 321 frames) |
|---|---|---|
| all | 49 % / 3 of 122 | **70 %** / 4 of 122 |
| night | 48 % | **74 %** |
| day | 49 % | **68 %** |

Rebuild: `scripts/lightbar_dataset.py` (Roboflow YOLOv11 export → crops), train in Colab with
`scripts/lightbar_train_colab.ipynb` (60 epochs; 150 overfit), check with `scripts/lightbar_eval.py`.

## Effect in the pipeline (vs main-v2, 8 unseen clips, CPU)

| Clip | alert frames main-v2 → with model | first alert | lightbar box steadiness (IoU) |
|---|---|---|---|
| uk_police_night (night) | 71.0 → **74.6 %** | 0.57 → **0.43 s** | 0.42 → **0.49** |
| chp_camaro (day) | 18.3 → **34.1 %** | 3.93 → **2.20 s** | 0.49 → **0.68** |
| Endicott fire (night) | 40.0 → **44.6 %** | 4.73 → **4.40 s** | 0.38 → **0.48** |
| London ambulance (night) | 34.3 → **35.1 %** | 2.10 → **1.97 s** | 0.23 → **0.28** |
| NJ troopers (day) | 96.1 → 96.1 % | 0.65 s | 0.50 → **0.61** |
| fire_truck_e7d4 (day) | 83.7 → 83.7 % | 1.63 s | same |
| 2 negatives (night, day) | 0 → 0 % | – | – |

No clip got worse and no false alarms were added. A vouched vehicle is judged in a separate
pass that cannot change the other alerts or leave anything in the filters' memory (London: an
early vouched alert had put the ambulance under the 1 s spill hold). More alert segments on
some clips (earlier, extra alerts) show up as a few more gaps. On CPU the model costs a few
FPS; on the Intel laptop it runs on the NPU.

## On the Intel laptop (DL Streamer)

The model runs inside the gvapython callback (OpenVINO `AsyncInferQueue`), like CLIP.
`src/runners/dls.py --devices split` puts it on the **NPU** (`gpu` → GPU, `cpu` → CPU,
override with `--lightbar-device`). If the device is missing or fails to compile, it falls back
to CPU; if the compiled-model cache can't be written (the Docker image runs as `dlstreamer`
without write access to /app), it uses a temp dir. The model lives in `models/`, so rebuild the
image once after pulling: `./run_on_intel.sh --build`.

Checked without the laptop through `src/runners/dls_sim.py` (the same `EmergencyCallback`):
chp_camaro 91 → 170 alert frames, uk_police_night 214 → 225, same as the dev runner.
Not yet checked on the real NPU.
