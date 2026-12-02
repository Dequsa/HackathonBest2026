"""Emergency-vehicle classifier, step 2: label crops fast by grouping them by look.

    D=datasets/train_desktop
    uv run python scripts/probe_label.py group  --data $D --k 150   # 1. groups + sheets/group_*.jpg
    #   write $D/group_labels.csv:  group,label   with label E (emergency) / N (not) / M (mixed) / U (unusable)
    uv run python scripts/probe_label.py split  --data $D           # 2. M groups -> smaller groups + sheets
    #   add the new groups (e.g. 17.0, 17.1 ...) to group_labels.csv
    uv run python scripts/probe_label.py review --data $D           # 3. review.html: check / fix every crop
    #   open $D/review.html, fix labels by clicking, press "Save labels.csv", move it to $D/labels.csv

"Emergency" = a police, ambulance or fire-service vehicle, whether or not its lights are on (the
flash logic decides about the lights). Groups come from k-means on the normalised CLIP
embeddings (scripts/probe_embed.py), so near-identical crops (the same ambulance a second later)
land together and one decision labels many crops.
"""

from __future__ import annotations

import argparse
import csv
import html
import json
from pathlib import Path

import cv2
import numpy as np

THUMB = 80
PANEL_COLS, PANEL_ROWS = 5, 4      # crops shown per group on a sheet
SHEET_COLS, SHEET_ROWS = 2, 3      # groups per sheet
LABEL_NAMES = {"E": "emergency", "N": "not", "U": "unsure"}


def load(data: Path) -> tuple[list[dict], np.ndarray, np.ndarray]:
    with open(data / "crops.csv", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    emb = np.load(data / "embeddings.npy")
    emb = emb / np.linalg.norm(emb, axis=1, keepdims=True)
    return rows, emb, np.load(data / "zeroshot.npy")


def kmeans(x: np.ndarray, k: int, iters: int = 40, seed: int = 0) -> np.ndarray:
    """Spherical k-means (cosine) with k-means++ start. Returns the group of each row."""
    rng = np.random.default_rng(seed)
    k = min(k, len(x))
    centers = [x[rng.integers(len(x))]]
    d = 1.0 - x @ centers[0]
    for _ in range(1, k):
        prob = np.clip(d, 0, None) ** 2
        c = x[rng.choice(len(x), p=prob / prob.sum())] if prob.sum() > 0 else x[rng.integers(len(x))]
        centers.append(c)
        d = np.minimum(d, 1.0 - x @ c)
    c = np.stack(centers)
    assign = np.zeros(len(x), int)
    for _ in range(iters):
        new = (x @ c.T).argmax(axis=1)
        if (new == assign).all():
            break
        assign = new
        for j in range(k):
            m = x[assign == j]
            if len(m):
                v = m.mean(axis=0)
                c[j] = v / np.linalg.norm(v)
    return assign


def read_groups(data: Path) -> dict[int, str]:
    with open(data / "groups.csv", newline="", encoding="utf-8") as f:
        return {int(r["crop"]): r["group"] for r in csv.DictReader(f)}


def write_groups(data: Path, groups: dict[int, str]) -> None:
    with open(data / "groups.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["crop", "group"])
        for i in sorted(groups):
            w.writerow([i, groups[i]])


def read_group_labels(data: Path) -> dict[str, str]:
    path = data / "group_labels.csv"
    if not path.exists():
        return {}
    with open(path, newline="", encoding="utf-8") as f:
        return {r["group"].strip(): r["label"].strip().upper() for r in csv.DictReader(f) if r.get("group")}


def members_by_group(groups: dict[int, str]) -> dict[str, list[int]]:
    out: dict[str, list[int]] = {}
    for i, g in groups.items():
        out.setdefault(g, []).append(i)
    return out


def panel(data: Path, rows: list[dict], emb: np.ndarray, zs: np.ndarray, g: str, idx: list[int],
          show_all: bool) -> np.ndarray:
    """One group: crops from nearest to farthest from its centre (the far ones show impurity)."""
    centre = emb[idx].mean(axis=0)
    order = [idx[j] for j in np.argsort(-(emb[idx] @ centre))]
    n = PANEL_COLS * PANEL_ROWS
    pick = order if (show_all or len(order) <= n) else [order[j] for j in np.linspace(0, len(order) - 1, n).astype(int)]
    rows_n = max(1, -(-len(pick) // PANEL_COLS)) if show_all else PANEL_ROWS
    grid = np.full((rows_n * THUMB, PANEL_COLS * THUMB, 3), 40, np.uint8)
    for j, i in enumerate(pick[: rows_n * PANEL_COLS]):
        r, c = divmod(j, PANEL_COLS)
        grid[r * THUMB:(r + 1) * THUMB, c * THUMB:(c + 1) * THUMB] = cv2.resize(cv2.imread(str(data / rows[i]["file"])), (THUMB, THUMB))
        if show_all:
            cv2.putText(grid, str(i), (c * THUMB + 2, r * THUMB + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 255, 255), 1)
    head = np.full((22, grid.shape[1], 3), 0, np.uint8)
    cv2.putText(head, f"G{g}  n={len(idx)}  p0={zs[idx].mean():.2f}", (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                (0, 255, 255), 1)
    return np.vstack([head, grid, np.full((6, grid.shape[1], 3), 0, np.uint8)])


def draw_sheets(data: Path, rows, emb, zs, groups: dict[str, list[int]], prefix: str, show_all: bool = False) -> int:
    out = data / "sheets"
    out.mkdir(exist_ok=True)
    for old in out.glob(f"{prefix}_*.jpg"):
        old.unlink()
    # Most likely emergency first (today's zero-shot score), so similar decisions sit together.
    keys = sorted(groups, key=lambda g: -float(zs[groups[g]].mean()))
    per = SHEET_COLS * SHEET_ROWS
    pages = 0
    for k in range(0, len(keys), per):
        panels = [panel(data, rows, emb, zs, g, groups[g], show_all) for g in keys[k:k + per]]
        h = max(p.shape[0] for p in panels)
        panels = [np.vstack([p, np.zeros((h - p.shape[0], p.shape[1], 3), np.uint8)]) for p in panels]
        while len(panels) % SHEET_COLS:
            panels.append(np.zeros_like(panels[0]))
        sep = np.zeros((h, 8, 3), np.uint8)
        lines = [np.hstack([panels[j], sep, panels[j + 1]]) for j in range(0, len(panels), 2)]
        cv2.imwrite(str(out / f"{prefix}_{k // per + 1:02d}.jpg"), np.vstack(lines), [cv2.IMWRITE_JPEG_QUALITY, 88])
        pages += 1
    return pages


def cmd_group(a) -> None:
    rows, emb, zs = load(a.data)
    assign = kmeans(emb, a.k)
    groups = {i: str(int(g)) for i, g in enumerate(assign)}
    write_groups(a.data, groups)
    pages = draw_sheets(a.data, rows, emb, zs, members_by_group(groups), "group")
    sizes = np.bincount(assign)
    print(f"{len(rows)} crops -> {len(set(assign))} groups (size {sizes.min()}-{sizes.max()}, median {int(np.median(sizes))}), "
          f"{pages} sheets in {a.data / 'sheets'}")


def cmd_split(a) -> None:
    rows, emb, zs = load(a.data)
    groups = read_groups(a.data)
    labels = read_group_labels(a.data)
    members = members_by_group(groups)
    new: dict[str, list[int]] = {}
    for g, lab in labels.items():
        if lab != "M" or g not in members:
            continue
        idx = members[g]
        k = max(2, min(8, len(idx) // 6))
        sub = kmeans(emb[idx], k, seed=1)
        for j, i in enumerate(idx):
            groups[i] = f"{g}.{sub[j]}"
            new.setdefault(groups[i], []).append(i)
    write_groups(a.data, groups)
    pages = draw_sheets(a.data, rows, emb, zs, new, "split", show_all=True)
    print(f"split {sum(1 for v in labels.values() if v == 'M')} mixed groups into {len(new)} smaller ones, "
          f"{pages} sheets (sheets/split_*.jpg, every crop numbered)")


def cmd_crops(a) -> None:
    """Sheets of single crops from crop_labels.csv (the model's pre-labels), sorted by its score:
    each crop numbered, red border = pre-labelled emergency. For checking crop by crop."""
    rows, _, _ = load(a.data)
    with open(a.data / "crop_labels.csv", newline="", encoding="utf-8") as f:
        items = sorted(((int(r["crop"]), r["label"], float(r.get("p_probe") or 0)) for r in csv.DictReader(f)),
                       key=lambda t: -t[2])
    out = a.data / "sheets"
    out.mkdir(exist_ok=True)
    for old in out.glob("crops_*.jpg"):
        old.unlink()
    cols, per, t = 10, 80, 90
    for k in range(0, len(items), per):
        chunk = items[k:k + per]
        sheet = np.full((-(-len(chunk) // cols) * (t + 4), cols * (t + 4), 3), 0, np.uint8)
        for j, (i, lab, pr) in enumerate(chunk):
            r, c = divmod(j, cols)
            img = cv2.resize(cv2.imread(str(a.data / rows[i]["file"])), (t, t))
            color = (40, 40, 230) if lab == "E" else (90, 90, 90)
            cv2.rectangle(img, (0, 0), (t - 1, t - 1), color, 3)
            cv2.putText(img, f"{i}", (3, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 255, 255), 1)
            cv2.putText(img, f"{pr:.2f}", (3, t - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (255, 255, 255), 1)
            sheet[r * (t + 4):r * (t + 4) + t, c * (t + 4):c * (t + 4) + t] = img
        cv2.imwrite(str(out / f"crops_{k // per + 1:02d}.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 90])
    print(f"{len(items)} crops on {-(-len(items) // per)} sheets (sheets/crops_*.jpg), highest score first")


def cmd_review(a) -> None:
    rows, emb, zs = load(a.data)
    groups = read_groups(a.data)
    glabels = read_group_labels(a.data)
    overrides = {}
    over = a.data / "crop_labels.csv"  # optional per-crop fixes: crop,label (E/N/U)
    if over.exists():
        with open(over, newline="", encoding="utf-8") as f:
            overrides = {int(r["crop"]): r["label"].strip().upper() for r in csv.DictReader(f)}
    members = members_by_group(groups)
    order = {"E": 0, "M": 1, "U": 2, "N": 3}
    keys = sorted(members, key=lambda g: (order.get(glabels.get(g, "U"), 2), -float(zs[members[g]].mean())))
    items = []
    for g in keys:
        lab = glabels.get(g, "U")
        crops = [dict(i=i, f=rows[i]["file"], l=overrides.get(i, lab if lab in LABEL_NAMES else "U")) for i in members[g]]
        items.append(dict(g=g, l=lab, crops=crops))
    page = REVIEW_HTML.replace("__DATA__", json.dumps(items)).replace("__TITLE__", html.escape(a.data.name))
    (a.data / "review.html").write_text(page, encoding="utf-8")
    n = sum(len(x["crops"]) for x in items)
    counts = {k: sum(c["l"] == k for x in items for c in x["crops"]) for k in "ENU"}
    print(f"review.html: {len(items)} groups, {n} crops (E {counts['E']}, N {counts['N']}, U {counts['U']}) -> "
          f"open {a.data / 'review.html'}")


REVIEW_HTML = """<!doctype html><html><head><meta charset="utf-8"><title>Label review: __TITLE__</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
:root{--bg:#16181c;--fg:#e8e8e8;--muted:#9aa0a6;--e:#e5484d;--n:#3a3f47;--u:#d4a72c;--card:#1f2227}
body{margin:0;background:var(--bg);color:var(--fg);font:14px/1.4 system-ui,sans-serif}
header{position:sticky;top:0;background:#0f1113;padding:10px 16px;display:flex;gap:16px;align-items:center;flex-wrap:wrap;z-index:2;border-bottom:1px solid #2a2e35}
button{background:#2b3038;color:var(--fg);border:1px solid #3a3f47;border-radius:6px;padding:5px 10px;cursor:pointer}
button.save{background:#2f6f3e;border-color:#3d8a50;font-weight:600}
main{padding:12px 16px}
.g{background:var(--card);border-radius:8px;margin:0 0 12px;padding:8px 10px}
.gh{display:flex;gap:8px;align-items:center;margin-bottom:6px;color:var(--muted)}
.gh b{color:var(--fg)}
.crops{display:flex;flex-wrap:wrap;gap:4px}
.crops img{width:72px;height:72px;border:3px solid var(--n);border-radius:4px;cursor:pointer}
.crops img.E{border-color:var(--e)} .crops img.U{border-color:var(--u);opacity:.6}
.legend span{display:inline-block;padding:1px 8px;border-radius:4px;margin-right:6px}
</style></head><body>
<header><b>Label review: __TITLE__</b>
<span class="legend"><span style="background:var(--e)">emergency</span><span style="background:var(--n)">not</span><span style="background:var(--u);color:#000">unsure</span></span>
<span id="counts"></span>
<span style="color:var(--muted)">Click a crop to cycle emergency → not → unsure. Group buttons set every crop.</span>
<button class="save" onclick="save()">Save labels.csv</button></header>
<main id="m"></main>
<script>
const DATA = __DATA__;
const NEXT = {E:"N", N:"U", U:"E"};
const NAMES = {E:"emergency", N:"not", U:"unsure"};
function counts(){const c={E:0,N:0,U:0};DATA.forEach(g=>g.crops.forEach(x=>c[x.l]++));
  document.getElementById("counts").textContent=`emergency ${c.E} · not ${c.N} · unsure ${c.U}`;}
function render(){const m=document.getElementById("m");m.innerHTML="";
  DATA.forEach((g,gi)=>{const d=document.createElement("div");d.className="g";
    d.innerHTML=`<div class="gh"><b>Group ${g.g}</b> ${g.crops.length} crops · pre-label ${g.l}
      <button onclick="setAll(${gi},'E')">all emergency</button><button onclick="setAll(${gi},'N')">all not</button>
      <button onclick="setAll(${gi},'U')">all unsure</button></div><div class="crops"></div>`;
    const box=d.querySelector(".crops");
    g.crops.forEach((x,ci)=>{const im=document.createElement("img");im.loading="lazy";im.src=x.f;im.className=x.l;
      im.title=`#${x.i} ${NAMES[x.l]}`;im.onclick=()=>{x.l=NEXT[x.l];im.className=x.l;im.title=`#${x.i} ${NAMES[x.l]}`;counts();};
      box.appendChild(im);});
    m.appendChild(d);});counts();}
function setAll(gi,l){DATA[gi].crops.forEach(x=>x.l=l);render();}
function save(){const lines=["crop,file,label"];
  DATA.forEach(g=>g.crops.forEach(x=>lines.push(`${x.i},${x.f},${NAMES[x.l]}`)));
  const a=document.createElement("a");a.href=URL.createObjectURL(new Blob([lines.join("\\n")+"\\n"],{type:"text/csv"}));
  a.download="labels.csv";a.click();}
render();
</script></body></html>
"""


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("group", "split", "crops", "review"):
        s = sub.add_parser(name)
        s.add_argument("--data", type=Path, required=True)
        if name == "group":
            s.add_argument("--k", type=int, default=150)
    a = p.parse_args()
    {"group": cmd_group, "split": cmd_split, "crops": cmd_crops, "review": cmd_review}[a.cmd](a)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
