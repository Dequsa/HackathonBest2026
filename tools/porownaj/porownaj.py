"""Porównanie dwóch wersji projektu na tych samych klipach, obok siebie.

    .\\tools\\porownaj\\porownaj.ps1 A B [opcje]      (z folderu repo, Windows)
    uv run --with imageio-ffmpeg python tools/porownaj/porownaj.py A B [opcje]

A i B to: gałąź / tag / commit (np. main, fix/no-floating-boxes, 38a3edf),
"." = aktualny katalog roboczy z niezacommitowanymi zmianami, albo ścieżka do folderu z projektem.
Dodatkowo można podać inny config: --config-a / --config-b (to samo A i B, różne configi też działa).

Każda wersja jest uruchamiana (src.runners.dev) na tych samych klipach, po kolei (uczciwe FPS),
wyniki są zapamiętywane (ten sam commit + config + klip = nie liczy drugi raz).
Na końcu powstaje strona index.html: tabela wyników + filmy A i B obok siebie, zsynchronizowane,
z paskiem czasu pokazującym, w których klatkach każda wersja alarmuje.

Repo nie jest zmieniane: wersje z gita są wypakowywane (git archive) do osobnego folderu.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import threading
import time
from datetime import datetime
from pathlib import Path

import cv2

HERE = Path(__file__).resolve().parent
# Default set: every positive clip + only these 2 negatives (night + day). --wszystkie = every clip.
NEGATIVES = ["neg_uk_road_rage_night_dashcam", "neg_uk_red_light_day_dashcam"]
QUICK = ["pos_pl_koszalin_ambulance", "pos_uk_catford_police", "pos_us_fdny_ambulance", "pos_uk_police_night",
         "pos_us_exeter_ambulance_night_dashcam", *NEGATIVES]


# ---------------------------------------------------------------- versions
def git(repo: Path, *args: str, binary: bool = False):
    out = subprocess.run(["git", "-C", str(repo), *args], capture_output=True, check=True)
    return out.stdout if binary else out.stdout.decode("utf-8", "replace").strip()


def resolve(repo: Path, spec: str) -> str | None:
    try:
        return git(repo, "rev-parse", "--verify", "-q", spec + "^{commit}") or None
    except subprocess.CalledProcessError:
        return None


def link_or_copy(src: Path, dst: Path) -> None:
    """Share models/ with the repo instead of copying (models/clip_b32 alone is ~170 MB)."""
    if dst.exists():
        return
    try:
        if os.name == "nt":
            if src.is_dir() and subprocess.run(["cmd", "/c", "mklink", "/J", str(dst), str(src)],
                                               capture_output=True).returncode == 0:
                return  # directory junction: no admin rights needed
        else:
            os.symlink(src, dst, target_is_directory=src.is_dir())  # macOS / Linux
            return
    except OSError:
        pass
    (shutil.copytree if src.is_dir() else shutil.copy2)(src, dst)


class Version:
    def __init__(self, spec: str, repo: Path, work: Path, config: str | None):
        self.spec = spec
        p = Path(spec)
        if spec == ".":
            self.dir = repo
            head = git(repo, "rev-parse", "--short=10", "HEAD")
            diff = git(repo, "diff", "HEAD", binary=True) + git(repo, "ls-files", "--others", "--exclude-standard", binary=True)
            dirty = hashlib.md5(diff).hexdigest()[:6] if diff.strip() else ""
            self.key = f"wt_{head}{'_' + dirty if dirty else ''}"
            self.label = f"katalog roboczy ({git(repo, 'rev-parse', '--abbrev-ref', 'HEAD')}{' + zmiany' if dirty else ''})"
            self.subject = git(repo, "log", "-1", "--format=%s")
        elif p.is_dir() and (p / "src").is_dir():
            self.dir = p.resolve()
            self.key = "dir_" + hashlib.md5(str(self.dir).encode()).hexdigest()[:8]
            self.label, self.subject = f"folder {self.dir.name}", str(self.dir)
            self.key += "_" + str(int(time.time()))  # folders are not cached
        else:
            sha = resolve(repo, spec)
            if sha is None and resolve(repo, f"origin/{spec}"):  # branch exists only on GitHub
                print(f"  {spec}: brak lokalnej gałęzi, używam origin/{spec}")
                spec = self.spec = f"origin/{spec}"
                sha = resolve(repo, spec)
            if sha is None:
                raise SystemExit(f"Nie znam wersji '{spec}': to nie gałąź, tag, commit ani folder z projektem. "
                                 f"Zrób 'git fetch' i sprawdź nazwę ('git branch -a').")
            try:  # local branch behind GitHub? (easy to compare a stale main by mistake)
                remote = git(repo, "rev-parse", "--verify", "-q", f"origin/{spec}^{{commit}}")
                if remote and remote != sha:
                    print(f"  UWAGA: lokalna gałąź {spec} ({sha[:7]}) różni się od origin/{spec} ({remote[:7]}). "
                          f"Najnowsza wersja z GitHuba: podaj origin/{spec} albo zrób git pull.")
            except subprocess.CalledProcessError:
                pass
            self.key = sha[:10]
            self.label = f"{spec} ({sha[:7]})"
            self.subject = git(repo, "log", "-1", "--format=%s", sha)
            self.dir = work / "wersje" / sha[:10]
            if not (self.dir / "src").is_dir():
                print(f"  wypakowuję {spec} ({sha[:7]}) ...")
                self.dir.mkdir(parents=True, exist_ok=True)
                tarfile.open(fileobj=io.BytesIO(git(repo, "archive", sha, binary=True))).extractall(self.dir)
            # models/ and clips/ are mostly gitignored: borrow them from the repo
            (self.dir / "models").mkdir(exist_ok=True)
            for m in (repo / "models").iterdir():
                if m.name != "ov_cache":
                    link_or_copy(m, self.dir / "models" / m.name)
        cfg = Path(config) if config else Path("config.yaml")
        self.config = cfg if cfg.is_absolute() else (self.dir / cfg)
        if not self.config.exists():
            raise SystemExit(f"Brak configu {self.config}")
        if config:
            self.key += "_cfg" + hashlib.md5(self.config.read_bytes()).hexdigest()[:6]
            self.label += f" + {Path(config).name}"


# ---------------------------------------------------------------- running
def run_clip(v: Version, clip: Path, out: Path, device: str | None) -> dict:
    meta_f = out / "meta.json"
    if meta_f.exists():
        return json.loads(meta_f.read_text(encoding="utf-8"))
    out.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(clip))
    n_frames, fps = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), cap.get(cv2.CAP_PROP_FPS) or 30.0
    cap.release()
    cmd = [sys.executable, "-X", "utf8", "-m", "src.runners.dev", str(clip), "--out", str(out), "--config", str(v.config)]
    if device:
        cmd += ["--device", device]
    env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1")
    t0 = time.time()
    proc = subprocess.Popen(cmd, cwd=v.dir, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env)
    lines: list[str] = []
    done_at: list[float] = []

    def reader():
        for raw in proc.stdout:
            line = raw.decode("utf-8", "replace").rstrip()
            lines.append(line)
            if line.startswith("jsonl:"):
                done_at.append(time.time())
    th = threading.Thread(target=reader, daemon=True)
    th.start()
    limit = 120 + 8 * n_frames / fps
    status = "ok"
    while proc.poll() is None:
        time.sleep(0.5)
        if done_at and time.time() - done_at[0] > 15:  # finished but hangs on exit (known issue)
            proc.kill()
            status = "ok (zawiesił się przy wyjściu, ubity)"
        elif time.time() - t0 > limit:
            proc.kill()
            status = "PRZEKROCZONY CZAS"
    th.join(timeout=5)
    wall = (done_at[0] if done_at else time.time()) - t0
    (out / "log.txt").write_text("\n".join(lines), encoding="utf-8")
    summary = next((l for l in lines if l.startswith("frames=")), "")
    last_fps = float(m.group(1)) if (m := re.search(r"last_fps=([\d.]+)", summary)) else None
    if proc.returncode not in (0, None) and not done_at:
        status = f"BŁĄD (kod {proc.returncode}) - zobacz log.txt"
    meta = dict(status=status, wall_s=round(wall, 1), frames_expected=n_frames, src_fps=fps, last_fps=last_fps)
    if done_at:
        meta_f.write_text(json.dumps(meta), encoding="utf-8")
    return meta


# ---------------------------------------------------------------- metrics
def iou(a, b) -> float:
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    i = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i
    return i / u if u > 0 else 0.0


def metrics(jsonl: Path, meta: dict, positive: bool, size: tuple[int, int]) -> tuple[dict, dict]:
    recs = [json.loads(l) for l in jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
    W, H = size
    act = [bool(r.get("emergency_active")) for r in recs]
    n = len(recs)
    first = next((i for i, a in enumerate(act) if a), None)
    segments = sum(1 for i, a in enumerate(act) if a and (i == 0 or not act[i - 1]))
    lb_frames = sum(1 for r in recs if r["emergency_active"] and any(v.get("lightbar_box_2d") for v in r["vehicles"]))
    schema_err = 0
    box_iou, lb_iou = [], []
    prev_box = prev_lb = None
    for r in recs:
        vs = r.get("vehicles", [])
        if (not r["emergency_active"] and vs) or any(
                not (0 <= v["confidence"] <= 1) or not (0 <= v["box_2d"][0] <= v["box_2d"][2] <= W and 0 <= v["box_2d"][1] <= v["box_2d"][3] <= H)
                for v in vs):
            schema_err += 1
        top = max(vs, key=lambda v: v["confidence"]) if vs else None
        b = top["box_2d"] if top else None
        lb = top.get("lightbar_box_2d") if top else None
        if b and prev_box:
            box_iou.append(iou(b, prev_box))
        if lb and prev_lb:
            lb_iou.append(iou(lb, prev_lb))
        prev_box, prev_lb = b, lb
    fps = meta.get("last_fps")
    m = {
        "klatki": n,
        "alarm_pct": round(100 * sum(act) / n, 1) if n else 0,
        "pierwszy_alarm_s": round(first / meta["src_fps"], 2) if first is not None else None,
        "pierwszy_alarm_klatka": first,
        "przerwy_alarmu": max(0, segments - 1),
        "belka_pct": round(100 * lb_frames / max(1, sum(act)), 1) if sum(act) else None,
        "stab_ramki": round(sum(box_iou) / len(box_iou), 3) if box_iou else None,
        "stab_belki": round(sum(lb_iou) / len(lb_iou), 3) if lb_iou else None,
        "fps": fps,
        "czas_s": meta["wall_s"],
        "bledy_json": schema_err,
        "status": meta["status"],
        "pozytywny": positive,
    }
    tl = {
        "a": "".join("1" if a else "0" for a in act),
        "lb": "".join("1" if (r["emergency_active"] and any(v.get("lightbar_box_2d") for v in r["vehicles"])) else "0" for r in recs),
        "conf": [round(max((v["confidence"] for v in r["vehicles"]), default=0), 2) for r in recs],
        "nv": [len(r["vehicles"]) for r in recs],
    }
    return m, tl


# ---------------------------------------------------------------- video for the browser
def to_h264(src: Path, dst: Path) -> bool:
    if dst.exists():
        return True
    try:
        import imageio_ffmpeg
    except ImportError:
        print("  (brak imageio-ffmpeg - filmy nie będą odtwarzane w przeglądarce; uruchom przez porownaj.ps1)")
        return False
    ff = imageio_ffmpeg.get_ffmpeg_exe()
    dst.parent.mkdir(parents=True, exist_ok=True)
    r = subprocess.run([ff, "-y", "-loglevel", "error", "-i", str(src), "-an", "-c:v", "libx264", "-preset", "veryfast",
                        "-crf", "26", "-g", "10", "-pix_fmt", "yuv420p", "-vf", "scale='if(gt(iw,ih),min(960,iw),-2)':'if(gt(iw,ih),-2,min(720,ih))'",
                        "-movflags", "+faststart", str(dst)], capture_output=True)
    if r.returncode:
        print("  ffmpeg:", r.stderr.decode(errors="replace")[-300:])
    return r.returncode == 0


def slug(s: str) -> str:
    return (re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_")[:50] or "klip") + "_" + hashlib.md5(s.encode()).hexdigest()[:4]


# ---------------------------------------------------------------- main
def main() -> int:
    ap = argparse.ArgumentParser(description="Porównaj dwie wersje projektu na klipach")
    ap.add_argument("a", help="wersja A: gałąź / commit / '.' / folder")
    ap.add_argument("b", help="wersja B")
    ap.add_argument("--repo", type=Path, default=Path.cwd(), help="repo projektu (domyślnie bieżący folder)")
    ap.add_argument("--clips", nargs="*", help="klipy (pliki lub wzorce, np. clips/pos_*.mp4); "
                    "domyślnie wszystkie pozytywne z clips/ + 2 negatywne")
    ap.add_argument("--szybko", action="store_true", help=f"tylko {len(QUICK)} klipów (5 pozytywnych + 2 negatywne)")
    ap.add_argument("--wszystkie", action="store_true", help="wszystkie klipy z clips/, łącznie ze wszystkimi negatywnymi")
    ap.add_argument("--config-a"), ap.add_argument("--config-b")
    ap.add_argument("--device", help="CPU / GPU / NPU / AUTO (dla obu wersji)")
    ap.add_argument("--out", type=Path, help="folder wyników (domyślnie ../porownania obok repo)")
    ap.add_argument("--bez-otwierania", action="store_true")
    a = ap.parse_args()

    repo = Path(git(a.repo.resolve(), "rev-parse", "--show-toplevel"))
    work = (a.out or repo.parent / "porownania").resolve()
    if a.clips:
        clips = []
        for c in a.clips:
            p = Path(c)
            clips += sorted(p.parent.glob(p.name)) if any(ch in c for ch in "*?[") else [p]
        clips = [c if c.is_absolute() else (Path.cwd() / c) for c in clips]
    else:
        clips = sorted((repo / "clips").glob("*.mp4"))
        if a.szybko:
            clips = [c for c in clips if c.stem in QUICK]
        elif not a.wszystkie:
            clips = [c for c in clips if c.stem.lower().startswith("pos") or c.stem in NEGATIVES]
    clips = [c.resolve() for c in clips if c.exists()]
    if not clips:
        raise SystemExit("Nie znaleziono klipów")

    print("Wersje:")
    va = Version(a.a, repo, work, a.config_a)
    vb = Version(a.b, repo, work, a.config_b)
    for tag, v in (("A", va), ("B", vb)):
        print(f"  {tag}: {v.label} - {v.subject}")
    stamp = datetime.now().strftime("%Y%m%d_%H%M")
    name = slug(f"{a.a}_vs_{a.b}")[:40] + "_" + stamp
    cmp_dir = work / name
    (cmp_dir / "video").mkdir(parents=True, exist_ok=True)

    data = {"A": {"label": va.label, "subject": va.subject}, "B": {"label": vb.label, "subject": vb.subject},
            "created": datetime.now().strftime("%Y-%m-%d %H:%M"), "clips": []}
    t_all = time.time()
    for i, clip in enumerate(clips, 1):
        cap = cv2.VideoCapture(str(clip))
        size = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
        src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        cap.release()
        sid = slug(clip.stem)
        entry = {"name": clip.stem, "id": sid, "fps": src_fps, "w": size[0], "h": size[1],
                 "positive": clip.stem.lower().startswith("pos")}
        for tag, v in (("A", va), ("B", vb)):
            out = work / "wyniki" / v.key / sid
            print(f"[{i}/{len(clips)}] {tag} {clip.stem[:60]} ...", end=" ", flush=True)
            meta = run_clip(v, clip, out, a.device)
            jsonl = out / f"{clip.stem}.jsonl"
            if not jsonl.exists():
                print(meta["status"])
                entry[tag] = {"m": {"status": meta["status"]}, "tl": None, "video": None}
                continue
            m, tl = metrics(jsonl, meta, entry["positive"], size)
            print(f"{m['status']}, alarm {m['alarm_pct']}%, 1. alarm {m['pierwszy_alarm_s']} s, {m['fps']} FPS")
            vid = cmp_dir / "video" / f"{sid}_{tag}.mp4"
            ok = to_h264(out / f"{clip.stem}_annotated.mp4", vid)
            entry[tag] = {"m": m, "tl": tl, "video": f"video/{vid.name}" if ok else None}
        data["clips"].append(entry)

    (cmp_dir / "data.js").write_text("window.DATA = " + json.dumps(data, ensure_ascii=False) + ";\n", encoding="utf-8")
    shutil.copy(HERE / "viewer.html", cmp_dir / "index.html")
    print(f"\nGotowe w {time.time() - t_all:.0f} s: {cmp_dir / 'index.html'}")
    if not a.bez_otwierania:
        page = cmp_dir / "index.html"
        if os.name == "nt":
            os.startfile(page)
        else:  # macOS: open, Linux: xdg-open
            subprocess.run(["open" if sys.platform == "darwin" else "xdg-open", str(page)], check=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
