"""Run the exported OpenVINO lightbar model on crop images and compare with the labels.

    uv run python scripts/lightbar_eval.py <model.xml> <crops_split_dir> <sheet.jpg> [conf]
Prints precision / recall at IoU 0.1 / 0.3 / 0.5 and how many crops with / without a lightbar
got a box; draws ground truth (green) and predictions (red) on a sheet.
"""
import sys
from pathlib import Path

import cv2
import numpy as np
import openvino as ov

xml, split, sheet = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
CONF = float(sys.argv[4]) if len(sys.argv) > 4 else 0.25
S = 224
model = ov.Core().compile_model(str(xml), "CPU")


def predict(img):
    h, w = img.shape[:2]
    r = S / max(h, w)
    nw, nh = int(round(w * r)), int(round(h * r))
    canvas = np.full((S, S, 3), 114, np.uint8)
    px, py = (S - nw) // 2, (S - nh) // 2
    canvas[py:py + nh, px:px + nw] = cv2.resize(img, (nw, nh))
    blob = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB).transpose(2, 0, 1)[None].astype(np.float32) / 255
    out = model(blob)[0][0].T  # (N, 5): cx, cy, w, h, score
    out = out[out[:, 4] >= CONF]
    boxes = []
    for cx, cy, bw, bh, s in out:
        boxes.append([(cx - bw / 2 - px) / r, (cy - bh / 2 - py) / r, (cx + bw / 2 - px) / r, (cy + bh / 2 - py) / r, float(s)])
    if not boxes:
        return []
    b = np.array(boxes)
    keep = cv2.dnn.NMSBoxes(b[:, :4].tolist(), b[:, 4].tolist(), CONF, 0.5)
    return [boxes[i] for i in np.array(keep).flatten()]


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    i = ix * iy; u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i
    return i / u if u > 0 else 0


stats = {t: dict(tp=0, fp=0, fn=0) for t in (0.1, 0.3, 0.5)}
img_level = dict(pos_hit=0, pos=0, neg_fp=0, neg=0)
tiles = []
for p in sorted((split / "images").glob("*.jpg")):
    img = cv2.imread(str(p)); H, W = img.shape[:2]
    gt = []
    for l in (split / "labels" / (p.stem + ".txt")).read_text().splitlines():
        if l.strip():
            _, cx, cy, w, h = map(float, l.split())
            gt.append([(cx - w / 2) * W, (cy - h / 2) * H, (cx + w / 2) * W, (cy + h / 2) * H])
    pr = predict(img)
    for t, s in stats.items():
        used = set()
        for b in sorted(pr, key=lambda b: -b[4]):
            m = max(((iou(b, g), j) for j, g in enumerate(gt) if j not in used), default=(0, -1))
            if m[0] >= t:
                s["tp"] += 1; used.add(m[1])
            else:
                s["fp"] += 1
        s["fn"] += len(gt) - len(used)
    if gt:
        img_level["pos"] += 1; img_level["pos_hit"] += bool(pr)
    else:
        img_level["neg"] += 1; img_level["neg_fp"] += bool(pr)
    if len(tiles) < 40 and (gt or pr):
        v = img.copy()
        for g in gt:
            cv2.rectangle(v, (int(g[0]), int(g[1])), (int(g[2]), int(g[3])), (0, 255, 0), max(1, W // 100))
        for b in pr:
            cv2.rectangle(v, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), (0, 0, 255), max(1, W // 150))
            cv2.putText(v, f"{b[4]:.2f}", (int(b[0]), max(10, int(b[1]) - 3)), cv2.FONT_HERSHEY_SIMPLEX, max(.4, W / 500), (0, 0, 255), 1)
        s = 200 / max(H, W); v = cv2.resize(v, (int(W * s), int(H * s)))
        t = np.zeros((215, 200, 3), np.uint8); t[15:15 + v.shape[0], :v.shape[1]] = v
        cv2.putText(t, p.stem[4:30], (2, 11), cv2.FONT_HERSHEY_SIMPLEX, .32, (0, 255, 255), 1)
        tiles.append(t)
for t, s in stats.items():
    P = s["tp"] / max(1, s["tp"] + s["fp"]); R = s["tp"] / max(1, s["tp"] + s["fn"])
    print(f"IoU>={t}: precision {P:.2f} recall {R:.2f}  (tp {s['tp']} fp {s['fp']} fn {s['fn']})")
print(f"wycinki z belka, w ktorych model cos znalazl: {img_level['pos_hit']}/{img_level['pos']}; "
      f"wycinki bez belki z falszywa ramka: {img_level['neg_fp']}/{img_level['neg']}")
while len(tiles) % 8:
    tiles.append(np.zeros_like(tiles[0]))
cv2.imwrite(sheet, np.vstack([np.hstack(tiles[i:i + 8]) for i in range(0, len(tiles), 8)]))
