# AGENTS.md — agent operating protocol

How AI agents work in this repo. This file does **not** restate the task: read
[CLAUDE.md](CLAUDE.md) for the requirements, scoring and detection design. Live state:
[docs/STATUS.md](docs/STATUS.md). Role briefs: [docs/agents/](docs/agents/).

Applies to the DSH root agent and to every subagent it spawns.

## Read order

1. `CLAUDE.md` — hard requirements, KPIs, architecture, known false positives.
2. `docs/STATUS.md` — what is verified, what is broken, what is next.
3. `docs/agents/<role>.md` — the brief for the work, before starting or delegating it.

## Invariants (never break)

- **Output contract**: one JSON object per frame in `<clip>.jsonl`, exactly the schema in
  `CLAUDE.md`; `vehicles` empty when `emergency_active` is false; boxes in original-frame
  pixels; no extra top-level keys. The dev runner validates every frame by default.
- **FPS overlay** measures the whole pipeline (decode → inference → logic → encode).
- **All thresholds in `config.yaml`**, read through `src/config.py`. No magic numbers in logic.
- **`src/flash/` stays pure**: `analyze_frame(frame, boxes, track_ids, state, fps, cfg)` in,
  results out. No file I/O, OpenCV windows, GStreamer or config loading inside it. Both
  runners call the same functions.
- **Inference only through OpenVINO, locally.** No cloud calls.
- **Keep the pipeline runnable** end to end after every change.

## Commands

| What | Command |
|---|---|
| Tests | `.venv/bin/python -m pytest -q` (this sandbox; normally `uv run pytest -q`) |
| Dev run | `uv run python -m src.runners.dev clips/pos_pl_koszalin_ambulance.mp4 --out out/` |
| Debug viewer | `uv run python scripts/play.py [--clip NAME] [--neg] [--list]` |
| Score labelled clips | `uv run python scripts/eval_clips.py --tag base` |
| Compare a change | `uv run python scripts/eval_clips.py --tag hz12 --set flash.max_hz=12 --compare base` |
| Check a clip's audio | `uv run python -m src.audio clips/NAME.mp4` |
| Inspect DL Streamer pipeline | `uv run python -m src.runners.dls clips/NAME.mp4 --out out/ --print` |
| Profile the pipeline | `uv run python scripts/profile_pipeline.py clips/NAME.mp4 --device GPU --interval 1` |

Notes:
- `uv` cannot write `~/.cache/uv` inside this session sandbox; use `.venv/bin/python` here.
  On a normal machine `uv run …` is the documented path.
- `scripts/eval_clips.py` caches YOLO boxes in `out/cache/`, so only the first run per
  detector config is slow. Eval uses the same decision path as the dev runner (CLIP if
  enabled) and **no audio**.
- Clips are named `pos_*` (must alert) / `neg_*` (must stay silent); everything else is
  ignored by the eval. `clips/` and `out/` are git-ignored.

## Agent roles

Delegate by **scope**, not by model tier: DSH exposes one route (`deepseek-flash`). The
Claude Code `haiku`/`sonnet`/`opus` table in `CLAUDE.md` does not apply here.

| Role | Brief | Owns | Call when |
|---|---|---|---|
| `flash-logic` | [docs/agents/flash-logic.md](docs/agents/flash-logic.md) | `src/flash/*`, `flash:` in `config.yaml`, `tests/test_flash.py` | tuning thresholds, FP/FN, lightbar box, temporal decision |
| `eval` | [docs/agents/eval.md](docs/agents/eval.md) | `scripts/eval_clips.py` runs, `out/evals/*`, result tables | measuring a change, new clips, regression hunting |
| `integration-dls` | [docs/agents/integration-dls.md](docs/agents/integration-dls.md) | `src/runners/dls.py`, `src/runners/gva_callback.py`, `docs/intel-setup.md` | DL Streamer, Intel laptop, GStreamer, parity |
| `classify-audio` | [docs/agents/classify-audio.md](docs/agents/classify-audio.md) | `src/classify/*`, `src/audio/*`, `src/detect/yamnet.py`, config sections `classifier:`/`ocr:`/`audio:`/`siren:` | CLIP/OCR gating, siren fusion, per-frame cost |
| `housekeeping` | [docs/agents/housekeeping.md](docs/agents/housekeeping.md) | git, branches, PRs, README/docs, `.gitignore`, small refactors | commits, branch/PR, stale docs, repo hygiene |

Rules for delegation:

- One role per child. Give it the brief path, exact files, commands, acceptance criteria and
  what is **out of scope**. It does not see this conversation.
- Never let two children edit the same file in the same round.
- Children do not commit, push or open PRs unless the task says so (that is `housekeeping`).
- Merging branches is `housekeeping` (merge, run tests, report). If the merge has big conflicts in
  logic (`src/flash/`, `src/classify/`, `src/tracking.py`, `src/pipeline.py`, thresholds in
  `config.yaml`), stop and let the root agent reconcile it. In Claude Code: Sonnet merges, Opus
  takes big conflicts.
- The root agent keeps the design decisions, the final review and the report to the user.
- Verify before believing: reread the diff, run the tests, compare eval tags yourself.

## Work loop

1. Pick one item from `docs/STATUS.md` → “Now” (or the user's request). Write todos.
2. For behaviour work: state the hypothesis, the files, the test, the eval tag.
3. Delegate implementation / tests / eval where it saves context; keep one thread on the
   critical path yourself.
4. Verify: diff review, `.venv/bin/python -m pytest -q`, eval `--compare`, schema check.
5. Update `docs/STATUS.md` (metrics, Now/Next), config comments and user-facing docs.
6. Commit small (conventional, imperative). Branch from `upstream/main`.

## Definition of done (behaviour change)

- [ ] tests green (baseline: 97 passed, 3 skipped)
- [ ] `eval_clips.py --tag <new> --compare <base>` run, with the per-clip table in the report
      and every regression explained
- [ ] every new threshold in `config.yaml`, with a comment
- [ ] `docs/STATUS.md` metrics refreshed; relevant doc updated
- [ ] JSON schema untouched; runner validation passes
- [ ] no clips, `out/`, or new large weights committed

## Environment

- **macOS dev box**: CPU-only OpenVINO. Logic development is valid, FPS numbers are not.
- **Intel laptop** (`STACK (1).md`, `docs/intel-setup.md`): Ubuntu 26.04, `CPU, GPU, NPU`,
  DL Streamer in Docker. Never `apt upgrade`; never run Intel's
  `DLS_install_prerequisites.sh` there.
- This clone has only the `upstream` remote (`Dequsa/HackathonBest2026`) — no `origin`.
- Committed models: `models/yolo11n_*`. `models/clip_b32/` is present locally but **git-ignored**
  on this branch (168 MB; export with `scripts/export_clip.py`; `feat/dls-decider` commits an
  INT8 copy). Missing locally: `models/yamnet/` and `models/ocr/` (export/fetch with
  `scripts/export_yamnet.py`, `scripts/fetch_ocr_models.py`); until then siren and OCR report
  disabled.

## Repo map

```
src/flash/      pure detection logic: colour masks, blobs, temporal verdict, lightbar box
src/detect/     OpenVINO wrappers (YOLO vehicles, YAMNet siren)
src/audio/      ffmpeg decode, siren hysteresis, SirenListener
src/tracking.py IoU tracker + Kalman prediction (both runners; the DLS callback uses it directly)
src/classify/   CLIP emergency vehicle gate, OCR lettering, final alert decision
src/output/     JSON schema + JSONL writer + video annotation
src/runners/    dev.py (OpenCV+OpenVINO), dls.py + gva_callback.py (DL Streamer), debug_ui.py
config.yaml     every threshold
scripts/        eval_clips, play, compare_detectors, compare_trackers, exporters, profiler
tests/          synthetic-frame, schema and logic tests
docs/           design notes; PROJECT-MAP.md = learning guide; agents/ = role briefs; STATUS.md = live state
```
