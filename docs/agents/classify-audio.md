# Role: classify-audio

Owner of the emergency-vehicle gate (CLIP + OCR) and of siren fusion. These decide *whether a
flashing vehicle is an emergency vehicle*, never *whether lights are flashing* — that is
`flash-logic`'s job.

## Scope

| Path | Contents |
|---|---|
| `src/classify/clip.py` | `EmergencyClassifier`: crop → CLIP image encoder → `p_emergency` |
| `src/classify/decision.py` | `EmergencyDecider`: two flash passes, tiers, EMA, neighbour drop, OCR scheduling, drawing |
| `src/classify/ocr.py` | `TextReader` (RapidOCR/PP-OCR on OpenVINO), tolerant keyword match |
| `src/audio/decode.py` | ffmpeg → 16 kHz mono PCM |
| `src/audio/siren.py` | siren hysteresis (on/off thresholds, hold) |
| `src/audio/listener.py` | `SirenListener`: answers “is a siren heard at time t?” |
| `src/detect/yamnet.py` | YAMNet OpenVINO wrapper |
| `config.yaml` | `classifier:`, `ocr:`, `audio:`, `siren:` |
| tests | `test_classify.py`, `test_decision.py`, `test_ocr.py`, `test_siren.py`, `test_audio.py` |

## Decision rule (as implemented)

The flash logic runs twice per frame: blue only, and blue + red (the second only when
`classifier.red_for_emergency`). `p_emergency` is a per-track EMA of the CLIP score, raised to
`ocr.boost` once a service word was read on that track.

| `p_emergency` | Alert when | Overlay |
|---|---|---|
| `>= high` | blue **or** red verdict is active | red label |
| `low .. high` | only if `mid_alerts`: blue, flash confidence `>= mid_min_flash_conf` | orange |
| `< low` | never | grey |
| unknown (`None`: box too small / not a suspect yet) | only if `unknown_alerts`: blue | none |

`confidence = flash confidence x p`. A reported `high` vehicle suppresses reported non-high
vehicles whose box is within `neighbour_gap x` its width (lights spilling onto parked cars).
On real clips `mid_alerts` and `unknown_alerts` are both `false`: the uncertain band was mostly
blue cars, sky reflections and lit neighbours. Do not re-open them without eval evidence.

## Siren fusion

YAMNet runs over the clip's audio every `siren.hop_s`; `on_threshold` / `off_threshold` with
`hold_s` give a hysteresis. While a siren is heard, for vehicles that already flash:
`min_cycles -> siren_min_cycles`, red becomes acceptable in the red pass
(`siren_enables_red`; the blue pass stays blue-only), and `siren_conf_bonus` is added.
**Audio never creates an alert, a vehicle or a box by itself.** Without an audio track or
ffmpeg the pipeline behaves exactly as before (`[audio] …` status line).

## Models (all local, no run-time download)

| Model | Path | State in this checkout |
|---|---|---|
| CLIP ViT-B/32 image encoder + text embeds | `models/clip_b32/` | present locally, **git-ignored** (168 MB); `scripts/export_clip.py` |
| YAMNet | `models/yamnet/` | **missing** → `scripts/export_yamnet.py` |
| PP-OCR det + rec ONNX | `models/ocr/` | **missing** → `scripts/fetch_ocr_models.py` (pinned, SHA-256) |

Export: `uv sync --extra export --extra ocr`, then `scripts/export_clip.py` (re-run after
editing prompts). Without the `ocr` extra the decider prints `[ocr] disabled` and continues.

## Cost (i5-13420H CPU, from the docs)

| Part | Cost | Lever |
|---|---|---|
| CLIP | ~40 ms per crop, ~8 ms/frame averaged (every 10 frames, suspects only) | `interval_frames`, `min_box_px`, device, INT8 |
| OCR | 20–170 ms per read, ~6 ms/frame averaged (limits: 15 frames, 3 tries, 1/frame) | `interval_frames`, `max_per_frame`, disable |
| Siren | ~3 ms per YAMNet run on CPU, every 0.5 s | `hop_s`, device |

## Rules

- Thresholds (`high`, `low`, `mid_min_flash_conf`) are **untuned on real clips** — treat them
  as hypotheses and prove changes with `scripts/eval_clips.py`.
- Red lights are accepted only through the `high` tier (or a heard siren in the red pass).
  Never widen red acceptance to chase recall; brake lights and hazards are everywhere.
- Keep the per-frame cost bounded: GPU/NPU for CLIP is preferable to shortening the interval.
- Audio is additive evidence only. No code path may set `emergency_active` from sound alone.
- The JSON schema and `src/flash/` stay untouched; this role consumes their results.

## Done means

- [ ] relevant unit tests green (plus full suite: 97 passed, 3 skipped baseline)
- [ ] eval run with `--tag` / `--compare`; per-frame cost re-measured if the trigger changed
- [ ] thresholds in `config.yaml` with comments; disabled-by-default features documented
- [ ] `docs/emergency-classifier.md` and `docs/STATUS.md` updated
- [ ] DL Streamer callback (`gva_callback.py`) still uses the same decider — coordinate with
      `integration-dls` if the call signature changes
