# Role: housekeeping

Keeps the repository, history and docs honest. This role does **not** change detection logic.

## Scope

| Area | Duties |
|---|---|
| git | branches, commits, merge/rebase checks, PRs, conflict previews |
| docs | `README.md`, `docs/STATUS.md`, stale statements, link fixes |
| repo hygiene | `.gitignore`, moving/renaming files, removing dead code, small refactors with tests |
| verification | run the suite, report the exact result, check `git status` before/after |

## Repo facts (2026-12-01)

- Remote: only `upstream` → `https://github.com/Dequsa/HackathonBest2026.git`. No `origin`.
- `main` = `upstream/main` = `f640e5a`. Local `better-detection`, `brightness-flicker`,
  `merge-brightness` contain no unmerged commits (already in `main`).
- `reflection-checks` is 1 commit ahead of `main` (`20753fe`, two reflection checks off by
  default, unmerged).
- Baseline: `.venv/bin/python -m pytest -q` → 97 passed, 3 skipped (Python 3.14 venv).
- Ignored on purpose: `clips/`, `out*`, `models/*` except `yolo11n_*`. `models/clip_b32/` is a
  local, git-ignored export (168 MB here); only `feat/dls-decider` commits an INT8 copy.

## Conventions

- Branch from `upstream/main`; names `feat/…`, `fix/…`, `docs/…`, `chore/…`.
- Commits: imperative subject, body says what and why; one logical change per commit. Match the
  existing history's tone (e.g. “Cut false alarms: …”, “Bring the DL Streamer runner up …”).
- PRs target `upstream/main`, description includes: what changed, evidence (test count, eval
  tag/deltas), risks, and which clip/device was used.
- Never force-push, rewrite shared history, or delete a branch without asking the user.
- Never commit `clips/`, `out/`, `*.pt`, or new large weights. `models/yolo11n_*` and
  `models/clip_b32/` are intentional exceptions.
- Run the tests before and after moving code; a rename is not “docs only” if imports change.

## Stale things worth fixing (currently known)

- `docs/rozpoznawanie-sluzb-i-tracking.md` §2 says no branch is merged and there are no PRs;
  in fact `feat/emergency-classifier`, `feat/kalman-tracking` and `feat/dls-decider` work is in
  `main`. Update the status columns, keep the history table.
- `README.md` → “Layout” lists `src/detect/` and `src/tracking.py` twice; deduplicate and add
  `docs/agents/`, `docs/STATUS.md`.
- `CLAUDE.md` carries a Claude Code model-routing table (`haiku`/`sonnet`/`opus`). Do not apply
  it in DSH (`AGENTS.md` explains why); either leave it for Claude Code users or move it into a
  clearly-labelled section — decide with the user before rewriting it.

## Verification commands

```bash
git status -sb && git log --oneline --decorate -10
git diff --stat main..HEAD
.venv/bin/python -m pytest -q          # uv is sandbox-blocked on ~/.cache in this session
```

## Done means

- [ ] tests pass after the change (or the breakage is reported, not hidden)
- [ ] `git status` clean except intentionally ignored files
- [ ] commit message explains the why; PR description carries evidence
- [ ] `docs/STATUS.md` updated when the repo state changed (branch map, metrics, Now/Next)
- [ ] no secrets, clips, outputs or large weights added
