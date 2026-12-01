"""Run the debug viewer or the dev runner on a random clip from clips/.

    uv run python scripts/play.py                 # debug viewer, random clip
    uv run python scripts/play.py dev             # dev run (annotated video + JSONL in out/), random clip
    uv run python scripts/play.py --neg           # only clips without an emergency vehicle (neg_*)
    uv run python scripts/play.py dev --pos       # only clips with one (pos_*)
    uv run python scripts/play.py --clip koszalin # first clip whose name contains "koszalin"
    uv run python scripts/play.py --list          # list the clips and exit

Anything after "--" goes to the runner unchanged, e.g.
    uv run python scripts/play.py ui -- --start 5 --ignore-region 0.86,0,1,0.11
"""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

VIDEO_EXTS = {".mp4", ".mov", ".mkv", ".avi", ".webm"}


def find_clips(folder: Path, kind: str | None, name_part: str | None) -> list[Path]:
    clips = sorted(p for p in folder.iterdir() if p.suffix.lower() in VIDEO_EXTS)
    if kind:
        clips = [p for p in clips if p.name.startswith(f"{kind}_")]
    if name_part:
        clips = [p for p in clips if name_part.lower() in p.name.lower()]
    return clips


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    extra = argv[argv.index("--") + 1 :] if "--" in argv else []
    argv = argv[: argv.index("--")] if "--" in argv else argv

    p = argparse.ArgumentParser(description="Debug viewer or dev run on a random clip from clips/")
    p.add_argument("mode", nargs="?", choices=["ui", "dev"], default="ui",
                   help="ui = debug viewer (default), dev = annotated video + JSONL")
    which = p.add_mutually_exclusive_group()
    which.add_argument("--pos", action="store_true", help="only pos_* clips (emergency vehicle present)")
    which.add_argument("--neg", action="store_true", help="only neg_* clips (no emergency vehicle)")
    p.add_argument("--clip", help="pick a clip whose name contains this text instead of a random one")
    p.add_argument("--seed", type=int, help="random seed, to get the same pick again")
    p.add_argument("--clips-dir", type=Path, default=ROOT / "clips")
    p.add_argument("--out", type=Path, default=ROOT / "out", help="dev mode output folder")
    p.add_argument("--list", action="store_true", help="list matching clips and exit")
    p.add_argument("--dry-run", action="store_true", help="print the command instead of running it")
    a = p.parse_args(argv)

    kind = "pos" if a.pos else "neg" if a.neg else None
    clips = find_clips(a.clips_dir, kind, a.clip)
    if a.list:
        for c in clips:
            print(c.name)
        return 0
    if not clips:
        print(f"No matching clips in {a.clips_dir}", file=sys.stderr)
        return 1
    clip = clips[0] if a.clip else random.Random(a.seed).choice(clips)
    print(f"[play] {a.mode}: {clip.name}  ({len(clips)} matching clips)")

    if a.mode == "ui":
        args = [str(clip), *extra]
        module = "src.runners.debug_ui"
    else:
        args = [str(clip), "--out", str(a.out), *extra]
        module = "src.runners.dev"
    if a.dry_run:
        print("python -m", module, " ".join(f'"{x}"' if " " in x else x for x in args))
        return 0

    if a.mode == "ui":
        from src.runners.debug_ui import main as run_ui
        return run_ui(args)
    from src.runners.dev import main as run_dev
    return run_dev(args)


if __name__ == "__main__":
    raise SystemExit(main())
