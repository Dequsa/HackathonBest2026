# STATUS — live project state

Owner: root agent. Update after every meaningful change. Everything below was verified on
**2026-12-01**; anything older is marked.

## Snapshot

| Fact | Value |
|---|---|
| Working branch | `reflection-checks` — `20753fe`, 1 commit ahead of `upstream/main` |
| `main` / `upstream/main` | `f640e5a` |
| Tests | 97 passed, 3 skipped (`.venv/bin/python -m pytest -q`, Python 3.14, macOS) |
| Clips | 28 in `clips/`, 26 labelled (`pos_*` 19, `neg_*` 7), 2 unlabelled (`short`, `test1`) |
| Models present | `models/yolo11n_int8_openvino_model/`, `models/yolo11n_openvino_model/` (committed); `models/clip_b32/` exists locally but is **git-ignored** (168 MB) |
| Models missing | `models/yamnet/`, `models/ocr/` → siren and OCR report disabled in this checkout |
| Remote | `upstream` only (`Dequsa/HackathonBest2026`); no `origin` |

New and uncommitted at the time of writing: `AGENTS.md`, `docs/PROJECT-MAP.md`
(+ `docs/project-map.svg` / `.png`), `docs/DEEP-DIVE.md`, `docs/agents/`, `docs/STATUS.md`.

## Branch map

| Branch | State |
|---|---|
| `main` | current integration branch, DL Streamer runner brought up to dev-runner parity (`bd73a27`) |
| `reflection-checks` | **unmerged**: `min_step_sharpness`, `reflection_sync_corr`/`reflection_max_ratio`, off by default |
| `better-detection`, `brightness-flicker`, `merge-brightness` | fully merged into `main`, safe to delete |
| `upstream/feat/emergency-classifier`, `feat/kalman-tracking`, `feat/siren-audio`, `fix/merge-repair` | fully merged into `main` |
| `upstream/feat/dls-decider` | 4 commits ahead but **stale**: based on older `main`, would delete newer files (e.g. `scripts/eval_clips.py`); contains an INT8 CLIP model (88 MB). `main`'s `bd73a27` already carries a DLS runner — do not merge blindly |
| `upstream/feature/npu-lightbar` | 1 commit ahead (`19a4083`, optional NPU lightbar detector); conflicts with `main` — see `docs/rozpoznawanie-sluzb-i-tracking.md` §10 |
| `upstream/feature/lightbar-box-stable` | 1 commit ahead (`b17e213`, accumulate lit pixels over a flash cycle); unmerged |

## Metrics — last full scoreboard

Source: `out/eval/scoreboard_after_fixes.md` (20 clips, written 16:03, macOS CPU, CLIP enabled).
It predates `2a2440e` (lights only in the top 15 % of the vehicle), `bd73a27` and the merge
`f640e5a` (17:25–17:26), and it was produced by a tool other than `eval_clips.py` (that script
has no FPS or lightbar columns). Treat it as historical, not as the current behaviour.

| KPI | Value |
|---|---|
| Positives alerted | 16 / 17 |
| Median first alert | 3.6 s |
| Median coverage | 61 % |
| Negatives with any alarm | 2 / 3 |
| False-alarm time | 5.4 s of 68 s, 8 alert stretches |
| Whole-pipeline FPS | median 23 (Mac CPU — not the KPI machine) |

Failures to fix:

| Clip | Symptom | Hypotheses |
|---|---|---|
| `pos_us_speeding_fire_truck_dashcam` | **missed**, 0 % coverage | detector misses the truck / CLIP tier too low / lights out of the roof band |
| `neg_uk_red_light_day_dashcam` | false alarm from 5.7 s, 23 %, max conf 0.73 | red light reflection on a car, or a CLIP-misclassified vehicle |
| `neg_uk_road_rage_night_dashcam` | false alarm from 0.6 s, 13 %, max conf 0.83 | bright clipping / reflections at night |

### Re-measured on the current tree (17:56, `eval_clips.py`)

| Clip | Result now | Note |
|---|---|---|
| `pos_us_speeding_fire_truck_dashcam` | **still 0 %**, no alert | not a detector failure — see diagnosis below |
| `neg_uk_red_light_day_dashcam` | **clean**, 0 s | scoreboard predates the current `main` |
| `neg_uk_road_rage_night_dashcam` | **clean**, 0 s | scoreboard predates the current `main` |

Missed-clip diagnosis (replaying the cached detections through the flash logic and CLIP): the detector sees
vehicles in 478/478 frames (up to 8 boxes, tallest 659 px), so detection is not the cause.
The blue pass never exceeds 1.15 % swing / 1 cycle; the red pass reaches 5.7 % swing but still
only 1 cycle in a 1 s window. CLIP on the biggest boxes scores `p` median 0.017, max 0.243 —
always below `classifier.high` (0.5). Two independent gates therefore fail: the flash rhythm
never reaches 2 cycles, and the CLIP gate would suppress it even if it did. Re-check both
before "fixing" one.

Never scored: `pos_Instant Karma For Passing Stopped School Bus`,
`pos_Right Place Right Time …`, `neg_A Motorway Mistake …`, `neg_BMW Driver Awareness …`,
`neg_Impatience Comes At A Price …`, `neg_SUV Crosses Two Lanes …` (added after the scoreboard).

No saved eval tags exist in this checkout (`out/evals/` is absent), so `--compare` needs a
fresh `base` run first — a scoreboard markdown is not a comparison tag.

## Now

| ID | Task | Role | Done when |
|---|---|---|---|
| T1 | Score all 26 labelled clips on the current tree → `base` tag | `eval` | per-clip table + aggregate in this file; confirms/extents the scoreboard |
| T2 | Evaluate the two reflection checks (`min_step_sharpness` 0.4, `reflection_sync_corr` 0.8) against the 2 false-alarm clips and the whole set | `flash-logic` + `eval` | each check accepted/rejected with numbers; defaults set or the branch dropped |
| T3 | Diagnose the missed speeding fire truck | `flash-logic` | annotated video frames + reason from `drops`; fix or documented cause |
| T4 | Tune `classifier.high` / `low` / `mid_min_flash_conf` on real clips | `classify-audio` | thresholds proven on pos/neg set; no TTAL regression |

## Next

1. **Intel laptop end-to-end** (`integration-dls`): run `src.runners.dls` in the container,
   measure whole-pipeline FPS on CPU/GPU/NPU, validate the JSONL. Not yet done on real hardware
   per `docs/rozpoznawanie-sluzb-i-tracking.md` §9.5; siren/OCR models must be exported first.
2. **Export the missing models** on the laptop: `scripts/export_yamnet.py`,
   `scripts/fetch_ocr_models.py`, then re-run the classifier tests.
3. **PR hygiene** (`housekeeping`): open PRs for the unmerged work, starting with
   `reflection-checks` once T2 decides. Order from `docs/rozpoznawanie…` §10.
4. **Fix stale docs**: `docs/rozpoznawanie-sluzb-i-tracking.md` §2 (“not merged”) and the
   duplicated `README.md` layout block.
5. **Lightbar stretch goal**: decide whether `npu-lightbar` is merged or dropped; if merged,
   re-check `docs/agents/integration-dls.md` parity and the NPU budget.
6. **Latency**: measure TTAL on the presentation laptop; only then tune `min_cycles` /
   `window_s`.

## Blocked / unknowns

- **`DO-desquosa.md` results**: the file still says `(tu wklej)`; the requested tests
  (960/INT8/FP16 comparison, CLIP on/off, Kalman tracker on real clips) have no results yet.
  External dependency — do not fake them.
- **Intel laptop access**: not reachable from this machine. The DLS item under “Next” can only
  be planned here.
- **No `origin` remote**: pushing requires adding one or using `upstream` with permission —
  ask the user before pushing or opening PRs.
- **Hidden judging clip**: unknown content/region. Tuning must hold on the whole labelled set,
  not on one clip.

## Open questions for the user

1. Which set is the acceptance set for tuning: the 26 labelled clips, the DO-desquosa tests, or
   the hidden judge? (They disagree today: 16/17 vs unknown.)
2. Final deployment region — PL/EU blue-only, or US red+blue? It decides `use_red`,
   `red_for_emergency` and how much weight CLIP carries.
3. Should `mid_alerts` / `unknown_alerts` ever be re-enabled, or stay `false` (safer)?
4. Is the lightbar box worth the NPU split, or should the stable-box branch be dropped?

## How to refresh

```bash
git status -sb && git log --oneline --decorate -5
.venv/bin/python -m pytest -q
uv run python scripts/eval_clips.py --tag base                 # after logic/config changes
uv run python scripts/eval_clips.py --tag <change> --compare base
```

Then update: Snapshot (branch/commit/tests), Metrics (new aggregate + failures), Now/Next
(remove finished items, add new ones), and the models/remote lines if they changed.
