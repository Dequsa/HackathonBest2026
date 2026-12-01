# Emergency-vehicle classifier (zero-shot CLIP)

Goal: per tracked vehicle, `p_emergency` in [0, 1] = "is this an emergency-services vehicle?"
(ambulance / police / fire, any country). It does **not** say whether lights are on; the flash
logic does that. Planned decision once wired in:

```
p_emergency high  -> alert on blue OR red flashing (enables US red lights)
p_emergency mid   -> alert on blue flashing only, stricter threshold
p_emergency low   -> no alert (hazards, blue signs, reflections on ordinary cars)
confidence = flash score x p_emergency
```

## How it works

- `scripts/export_clip.py` exports the CLIP ViT-B/32 image encoder to OpenVINO IR and encodes the
  prompts from `config.yaml` (`classifier:`) once into `text_embeds.npy`.
- `src/classify/clip.py` → `EmergencyClassifier(frame, boxes)`: square crop around each vehicle box
  (+10 %), CLIP preprocessing, image encoder, cosine similarity to all prompts, softmax, sum over the
  emergency prompts. Boxes shorter than `min_box_px` return `None` (too small to judge).
- Specific prompts (ambulance, police car, fire truck vs car, van, bus, tow truck…) work better than
  one generic "emergency vehicle"; only the yes/no split is used.
- Runtime needs only `openvino` + `numpy`. `torch`/`transformers` are export-only (`--extra export`).

```bash
uv run --extra export python scripts/export_clip.py   # once, and after editing prompts
uv run pytest tests/test_classify.py
```

## Status (TEST: thresholds not tuned on real clips)

Wired into the dev runner via `src/classify/decision.py` (`EmergencyDecider`), switched by
`classifier.enabled` in `config.yaml`. The flash logic itself (`src/flash/`) is unchanged; it is run
twice per frame (blue only, and blue + red) and the decider picks per vehicle. Red lights count only
for vehicles with `p_emergency >= high`, so the false-alarm risk from brake lights / hazards is limited
to vehicles CLIP already thinks are emergency vehicles. `p_emergency` is drawn under each classified
vehicle (red = high, orange = mid, grey = low). DL Streamer runner: not wired yet.

| Synthetic clip (1080p, 3 buses, blue bar flashing on one) | classifier off | classifier on |
|---|---|---|
| Alert frames / 300 | 280 (first at frame 20) | 0 (bus `p_emergency` 0.02-0.06 -> suppressed) |
| CLIP crops classified | - | 58 (every 10 frames per suspect track) |
| Extra cost per frame (i5 CPU) | - | ~12 ms (CLIP ~8 ms avg + second flash pass ~4 ms) |

### OCR of vehicle lettering (`src/classify/ocr.py`, `ocr:` in config)

RapidOCR (PP-OCR det + rec, ONNX) on OpenVINO, installed with `uv sync --extra ocr`. Runs only on
vehicles whose lights are flashing and that CLIP does not already rate "high", every 15 frames, at
most 3 reads per vehicle and 1 per frame; also reads the mirrored crop (AMBULANCE on bonnets).
A keyword match (multi-language list, accent-free, 1-2 OCR slips allowed) raises `p_emergency` to
at least 0.9 for that track. No match changes nothing.

| Check | Result |
|---|---|
| Rendered "POLICJA", mirrored "AMBULANCE" | read correctly |
| Read time per crop (i5 CPU, 640 px detector side) | ~20-50 ms for a single word, ~130-170 ms for a busy bus side |
| Synthetic bus with big "POLICJA" lettering | CLIP alone already gives `p_emergency` 0.71-0.92, OCR not needed |
| Ordinary bus, blue bar flashing | 3 reads total, no word, still no alert; ~6 ms/frame averaged over the clip |
| Real dashcam lettering (small, blurred, night) | **not tested yet** |

Cost levers if needed: longer `interval_frames` once a track's tier is stable, stricter
`suspect_swing_frac`, CLIP on NPU/GPU, `red_for_emergency: false`.

| Check | Result |
|---|---|
| Unit tests (crop, preprocess, probability) | pass |
| OpenVINO vs PyTorch/HF reference, `p_emergency` | within ~0.01 on test crops (FP16, cv2 vs PIL resize) |
| Non-emergency sanity (bus.jpg): bus / person / street | 0.009 / 0.004 / 0.07 |
| Time per crop, i5-13420H CPU / UHD iGPU (FP16) | ~42 ms / ~35 ms inference, ~2 ms preprocess |
| Positive cases (real emergency vehicles, PL + US) | **not tested yet: waiting for clips** |
| Presentation laptop (Core Ultra 7 165U) CPU/GPU/NPU timing | not measured yet |

## Known limitations

- Thresholds (`high`, `low`, `mid_min_flash_conf`) are guesses until tested on real clips.
- **Partially hidden vehicles get uncertain scores.** A bus coming out from behind a tree scored
  `p_emergency` 0.21 (mid tier, while 0.02-0.1 when fully visible); with strong blue flashing that
  gave 2 alert frames on an ordinary bus (synthetic clip with the Kalman tracker merged in).
  If real clips show this: raise `low` (e.g. 0.25) or skip classification of truncated boxes.
- Unknown `p` (box under `min_box_px`, or not yet a suspect) keeps the old blue-only rule, so far
  away vehicles are not gated and far away red-only (US) lights are not accepted.
- Cost on the i5 CPU: CLIP ~40 ms per crop, OCR ~20-170 ms per read; NPU/GPU on the presentation
  laptop not measured.
- Both runners use it: the DL Streamer callback runs the same tracker, classifier decision and siren as the dev runner (not yet run on the Intel laptop).
- `uv.lock` was written by uv 0.13 (lock format 5): if `uv sync` complains, run `uv self update`.
- rapidocr depends on `opencv-python-headless`, which would replace cv2 with a build without GUI
  (debug viewer windows). `pyproject.toml` overrides it away (`[tool.uv] override-dependencies`).

## Checklist

Data
- [ ] Vehicle crops from team clips, labelled `emergency` / `non_emergency` / `unsure`
- [ ] PL and US (+ other countries), day / night, near / far, lights on and off
- [ ] Hard negatives: blue/red cars, hazards, tow trucks, delivery vans with logos
- [ ] Split by video (no crops of one clip in both calibration and test)

CLIP quality
- [ ] Precision / recall overall, per country, day vs night
- [ ] Minimum box size where the score is reliable (sets `min_box_px`)
- [ ] Hard negatives with high `p_emergency` < 5 % (proposal)
- [ ] Real emergency vehicles with low `p_emergency` < 10 % (proposal; these would block alerts)
- [ ] Compare 2-3 prompt sets; pick high / low thresholds on calibration clips, confirm on test clips

Speed
- [ ] Timing on the presentation laptop: CPU / GPU / NPU
- [ ] INT8 (NNCF) if FP16 is too slow
- [ ] Run only on vehicles with flash activity, every N frames, cache per track ID

Integration (with the flash-logic owner)
- [ ] `classifier` thresholds + interval in `config.yaml`
- [ ] Decision rule above in the flash/decision code, red allowed only for high `p_emergency`
- [ ] TTAL not worse than without the classifier; pipeline FPS drop < 10 % (proposal)
- [ ] DL Streamer runner equivalent (`gvaclassify` / NPU)

Next (only if CLIP misses readable cases): OCR of "POLICE / POLICJA / AMBULANCE / FIRE …" as extra
positive evidence.
