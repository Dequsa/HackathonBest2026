# Role: eval

Measurement role. The job is trustworthy numbers, not code. Read-only on `src/` unless the
task explicitly says otherwise.

## Scope

| Path | Contents |
|---|---|
| `scripts/eval_clips.py` | the scorer; may be fixed if it measures something wrong |
| `out/evals/<tag>.json` | raw results, one file per tag (git-ignored) |
| `out/cache/` | cached YOLO boxes per clip + detector config (git-ignored) |
| `out/eval/scoreboard*.md` | older hand-written scoreboards, kept for reference |

## What the scorer does

- Globs `clips/*.mp4`, keeps only names starting `pos_` or `neg_`.
- Detects once per frame (boxes cached by model + input size + threshold + NMS + classes), runs
  the same tracker/flash/CLIP path as the dev runner. **No audio** — siren results are not
  exercised here.
- Per clip: first alert (s), coverage (share of frames alerted), alert seconds, number of alert
  stretches, and for positives a `drops` histogram of why a flagged vehicle stopped being
  reported (`too few samples`, `swing too small`, `too few cycles`, `rate above max_hz`,
  `confidence too low`, `classifier (CLIP tier)`, `vehicle lost`).

Commands:

```bash
uv run python scripts/eval_clips.py --tag base                       # all labelled clips
uv run python scripts/eval_clips.py --tag sharp04 \
    --set flash.min_step_sharpness=0.4 --compare base                # one variant
uv run python scripts/eval_clips.py --tag noclip --set classifier.enabled=false
```

`--set SECTION.KEY=VALUE` only accepts fields that exist in `src/config.py`; values are parsed
as YAML (numbers, booleans, `[lists]`).

In the DSH sandbox (`uv` cannot write `~/.cache/uv`) prefix the commands with
`.venv/bin/python` instead of `uv run python`.

## Reporting

Always report a comparison, never a single number in isolation:

| clip | first alert | coverage | alert s | stretches | main drop reason | vs base |
|---|---|---|---|---|---|---|

Then the aggregate line from the script (`pos_alerted`, `median_first_s`, `median_coverage`,
`neg_with_alarm`, `false_alarm_s`, `neg_seconds`) plus a one-paragraph verdict: did the change
help the target failure without moving the others, and is the FPS cost acceptable.

## Rules

- Do not tune thresholds to a single clip. Any change must be judged on the whole `pos_*` /
  `neg_*` set, and the report must name every clip whose first alert or coverage moved by more
  than ~2 points / 0.1 s.
- Keep tags meaningful (`base`, `sharp04`, `sync08`, `noclip`). `--compare` needs the base tag
  to still exist.
- `eval_clips.py` does not measure FPS or the lightbar box. The FPS column in
  `out/eval/scoreboard*.md` came from elsewhere — do not attribute it to the scorer. For FPS
  use the dev runner's `last_fps=` line or `scripts/profile_pipeline.py`; macOS numbers are for
  regressions only, never for the KPI.
- First run per detector config is slow (minutes); afterwards the cache makes it fast. Do not
  delete `out/cache/` casually — it is the reason iteration is cheap.
- Never edit `src/flash/`, `src/classify/` or `src/runners/` to make a number look better.
  If the scorer itself is wrong, fix it and say so.

## Baseline to compare against

`out/eval/scoreboard_after_fixes.md` (20 clips, 2026-12-01): 16/17 positives alerted, median
first alert 3.6 s, median coverage 61 %, 2/3 negatives with an alarm, 5.4 s of false-alarm time
in 68 s, median FPS 23 (Mac CPU). It predates the clips added later — 6 labelled clips have
never been scored (see `docs/STATUS.md`). It is a markdown report, not an eval tag:
`out/evals/` is absent in this checkout, so `--compare` requires a fresh `--tag base` run before
any delta can be reported.

## Done means

- [ ] all labelled clips scored, tag saved under `out/evals/`
- [ ] `--compare` output included in the report
- [ ] regressions identified by clip and explained (or explicitly unexplained)
- [ ] no changes outside `scripts/eval_clips.py` (unless asked)
- [ ] `docs/STATUS.md` metrics refreshed by the lead after the report
