# Agent role briefs

One file per role. The root agent (and any human) can hand a whole brief, or an excerpt, to a
subagent together with the concrete task. The briefs are self-contained: paths, commands,
rules, and what “done” means.

| Role | Brief | One-line mission |
|---|---|---|
| `flash-logic` | [flash-logic.md](flash-logic.md) | Own detection quality: colour masks, roof band, temporal verdict, lightbar box; tune thresholds against the labelled clips. |
| `eval` | [eval.md](eval.md) | Measure, don't change: run `eval_clips.py`, report per-clip and aggregate numbers, flag regressions. |
| `integration-dls` | [integration-dls.md](integration-dls.md) | Keep the DL Streamer runner in parity with the dev runner and make it work on the Intel laptop. |
| `classify-audio` | [classify-audio.md](classify-audio.md) | Own the CLIP/OCR emergency-vehicle gate and the siren fusion, with bounded per-frame cost. |
| `housekeeping` | [housekeeping.md](housekeeping.md) | Keep git, branches, PRs and docs truthful and tidy. |

## Brief template

When delegating, prefix the child's prompt with this and fill it in. Do not give it the whole
conversation history.

```markdown
Role: <role> — read docs/agents/<role>.md and AGENTS.md first; they are your contract.
Repo: /Users/kacper/Documents/Hackathon/akcja-spucha (branch <branch>).
Goal: <one sentence, observable outcome>.
Context: <facts it cannot derive: previous eval tag, hypothesis, user request>.
Files you own this round: <exact paths>.
Out of scope: <paths/areas it must not touch>.
Commands to run: <tests, eval tag, dev run>.
Acceptance: <checklist copied from the brief + task specifics>.
Report back: summary, files changed, commands + results, numbers, risks, open questions.
Do not commit, push or open a PR unless told to.
```

## Handoff contract

A child's answer must include:

1. **What changed** — file list with one line each.
2. **Evidence** — exact commands and their output (tests count, eval tag and summary).
3. **Numbers** — per-clip deltas for eval work, not adjectives.
4. **Risks / open questions** — anything it could not verify, and what it assumed.

The root agent verifies before reporting: reads the diff, reruns the tests, recompares the eval
tags. A child's claim without a command behind it is treated as unverified.

## Ground rules for all roles

- Never edit `CLAUDE.md` requirements, the JSON schema, or another role's files without asking.
- Never commit `clips/`, `out/`, or new large weights.
- Never change more than one threshold or mechanism per measurement, so the cause is clear.
- If a task is ambiguous, state the assumption in the report instead of guessing silently.
