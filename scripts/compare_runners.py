"""Dev runner (OpenCV + OpenVINO) vs DL Streamer runner on the same clips: speed and alerts.

    python3 scripts/compare_runners.py clips/pos_*.mp4 clips/neg_*.mp4 --device GPU

Run inside the DL Streamer container on the presentation laptop (docs/dls-test.md). Per clip:
  fps        frames / wall-clock seconds of the whole run (includes model loading, so short
             clips understate steady-state FPS; the on-video overlay shows the running value)
  alerts     frames with emergency_active
  first      first alert frame (TTAL)
  agree      share of frames where both runners say the same emergency_active
Written to out/compare_runners.md. Outputs of each run: out/cmp_dev/, out/cmp_dls/.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import yaml

OUT = Path("out")


def run(cmd: list[str], log: Path) -> tuple[float, int]:
    t = time.perf_counter()
    with log.open("w", encoding="utf-8") as f:
        rc = subprocess.call(cmd, stdout=f, stderr=subprocess.STDOUT)
    return time.perf_counter() - t, rc


def dls_config(base: Path, device: str, tracker: str, dest: Path) -> Path:
    """The DLS runner reads device/tracker from config: write a temporary copy with both set."""
    raw = yaml.safe_load(base.read_text(encoding="utf-8")) or {}
    raw.setdefault("detector", {})["device"] = device
    raw.setdefault("dls", {})["tracker"] = tracker
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")
    return dest


def alerts(jsonl: Path) -> list[bool]:
    if not jsonl.exists():
        return []
    return [json.loads(line)["emergency_active"] for line in jsonl.read_text(encoding="utf-8").splitlines() if line]


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("videos", type=Path, nargs="+")
    p.add_argument("--device", default="GPU", help="YOLO device for both runners")
    p.add_argument("--config", type=Path, default=Path("config.yaml"))
    p.add_argument("--tracker", choices=("kalman", "gvatrack"), default="kalman")
    a = p.parse_args()

    dls_cfg = dls_config(a.config, a.device, a.tracker, OUT / "cmp_dls" / "config.yaml")
    rows = []
    for v in a.videos:
        res = {}
        for name, cmd in (
            ("dev", [sys.executable, "-m", "src.runners.dev", str(v), "--out", str(OUT / "cmp_dev"),
                     "--config", str(a.config), "--device", a.device]),
            ("dls", [sys.executable, "-m", "src.runners.dls", str(v), "--out", str(OUT / "cmp_dls"),
                     "--config", str(dls_cfg)]),
        ):
            (OUT / f"cmp_{name}").mkdir(parents=True, exist_ok=True)
            secs, rc = run(cmd, OUT / f"cmp_{name}" / f"{v.stem}.log")
            al = alerts(OUT / f"cmp_{name}" / f"{v.stem}.jsonl")
            res[name] = dict(rc=rc, secs=secs, al=al)
            print(f"{v.name} {name}: rc={rc} frames={len(al)} {secs:.1f}s", file=sys.stderr, flush=True)
        d, s = res["dev"]["al"], res["dls"]["al"]
        n = min(len(d), len(s))
        agree = sum(x == y for x, y in zip(d, s)) / n if n else 0.0
        for name in ("dev", "dls"):
            r = res[name]
            al = r["al"]
            first = next((i for i, x in enumerate(al) if x), None)
            rows.append((v.name, name, r["rc"], len(al), len(al) / r["secs"] if r["secs"] else 0.0,
                         sum(al), "-" if first is None else first, agree))

    lines = ["| clip | runner | exit | frames | fps | alerts | first | agree |", "|---|---|---|---|---|---|---|---|"]
    for c, name, rc, n, fps, al, first, agree in rows:
        lines.append(f"| {c} | {name} | {rc} | {n} | {fps:.1f} | {al} | {first} | {agree:.0%} |")
    text = "\n".join(lines)
    print(text)
    (OUT / "compare_runners.md").write_text(text + "\n", encoding="utf-8")
    print(f"\nSaved {OUT / 'compare_runners.md'}; logs in out/cmp_dev/*.log, out/cmp_dls/*.log", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
