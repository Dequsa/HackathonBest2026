# Role: flash-logic

Owner of detection quality. Everything that decides “are these lights flashing, and where?”
lives here.

## Scope

| Path | Contents |
|---|---|
| `src/flash/analyzer.py` | per-frame orchestration, per-track history, alert hold, lightbar bookkeeping |
| `src/flash/color.py` | roof band, blue/red/bright masks, frame differencing, scene brightness |
| `src/flash/blobs.py` | connected components → lightbar box, ROI ↔ frame mapping |
| `src/flash/temporal.py` | swing, cycles, Hz, left/right correlation, sharpness, `decide()` |
| `src/config.py` | `FlashConfig` dataclass (must match `config.yaml`) |
| `config.yaml` → `flash:` | every threshold and its comment |
| `tests/test_flash.py` | synthetic-frame unit tests |

`src/runners/debug_ui.py` draws the layers used to debug this code; keep it working.

## Mental model

```
vehicle box → roof band (top roof_band_frac, extended up) → ROI 96x32
  → blue mask (hue+saturation+value, plus pale-LED "blue excess" + top-hat contrast)
  → frame differencing (diff_lag_frames, diff_threshold)  → lit coverage score per frame
  → ring buffer (window_s) → swing, on/off cycles, Hz, left/right anti-phase
  → verdict + confidence; alert_hold_s keeps a vehicle flagged between bursts
  → lightbar box from the biggest blue blob, tracked in ROI coordinates
```

A second, independent check looks for near-white brightness flicker in the roof band (or the
whole box), for lights so overexposed they clip to white at night; it only counts when some
blue was seen in the search area within the window (`bright_check:` keys).

Two reflection checks are implemented but **off by default** (0 = off):
`min_step_sharpness` (a real LED switches within a frame or two; reflections drift) and
`reflection_sync_corr` / `reflection_max_ratio` (two vehicles in sync, the weaker one is a
reflection). They are candidates for the current false alarms — measure, don't assume.

## Rules

- `src/flash/` is pure: no file I/O, no OpenCV windows, no config loading, no GStreamer.
  Input `(frame, boxes, track_ids, state, fps, cfg)`, output `FrameResult`.
- Every new threshold goes to `config.yaml` **and** `FlashConfig` in `src/config.py`, with a
  comment saying what it does and where it was tuned.
- Keep per-track state in `FlashState`; never store frames or boxes globally.
- The lightbar is a stretch goal: a wrong box below a correct alert is better than a late alert.
- Preserve the JSON contract: this code never writes JSON, it returns results.

## Method

1. Reproduce on a specific clip: `uv run python scripts/play.py --clip koszalin` (viewer layers
   `d b m w l`, `r` reloads config).
2. Change **one** threshold/mechanism; add or update a synthetic unit test if the behaviour is new.
3. Measure: `uv run python scripts/eval_clips.py --tag <change> --compare base`. Never tune on
   the clip you are staring at only — check the whole `pos_*`/`neg_*` set.
4. Keep a base tag from a clean tree so comparisons mean something.

## Known traps (from `CLAUDE.md` and the eval)

- Brake lights / hazards / turn signals are red and rhythmic; EU emergency lights are blue.
  Red counts only for CLIP-confirmed emergency vehicles (`classify-audio` role owns that gate).
- Sky, glass and paint reflections are blue and drift with ego-motion — differencing and
  top-hat contrast are the defences; `neg_uk_red_light_day_dashcam` and
  `neg_uk_road_rage_night_dashcam` are the current false alarms.
- `min_swing` was tuned where a thin bar at 360p is ~2% of the roof band; a 1080p clip behaves
  differently. Check resolution before moving it.
- Occluded vehicles keep a predicted box (Kalman); do not let the flash logic treat the moving
  background inside a coasted box as flashing.
- TTAL matters: fewer cycles = earlier alert = more false positives. Report both sides.

## Done means

- [ ] `.venv/bin/python -m pytest -q` green (add tests for new mechanisms)
- [ ] eval run with `--tag` and `--compare`, per-clip table in the report
- [ ] no unexplained regression on `pos_*`; false-alarm seconds on `neg_*` measured
- [ ] every threshold in `config.yaml` with a comment; no magic numbers
- [ ] `docs/STATUS.md` metrics updated; relevant doc/comments updated
- [ ] JSON schema untouched; dev runner `--validate` still passes
