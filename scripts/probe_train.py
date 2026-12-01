"""Emergency-vehicle classifier, step 4: train a linear probe on CLIP embeddings.

    D=datasets/train_desktop
    uv run python scripts/probe_train.py --data $D                         # leave-one-video-out check
    uv run python scripts/probe_train.py --data $D --save models/clip_probe/probe.npz
    uv run python scripts/probe_train.py --data $D --prelabel-mixed        # pre-label crops of mixed groups

Model: p_emergency = sigmoid(w . e + b), e = the L2-normalised CLIP image embedding that the
pipeline already computes for every classified vehicle. One weight per CLIP feature, trained by
L2-regularised logistic regression (Newton's method), classes balanced. Labels come from
<data>/labels.csv (crop,file,label = emergency / not / unsure, saved by review.html) or, before
that exists, from the group labels (E / N groups; M and U left out).

The check trains on all videos but one and scores the one left out, for every video, and compares
with today's zero-shot prompts on the same crops.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def load(data: Path) -> tuple[list[dict], np.ndarray, np.ndarray]:
    with open(data / "crops.csv", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    emb = np.load(data / "embeddings.npy")
    return rows, emb / np.linalg.norm(emb, axis=1, keepdims=True), np.load(data / "zeroshot.npy")


def labels_for(data: Path, n: int) -> tuple[np.ndarray, str]:
    """+1 emergency, 0 not, -1 unknown/unsure for every crop."""
    y = np.full(n, -1, int)
    final = data / "labels.csv"
    if final.exists():
        with open(final, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                y[int(r["crop"])] = {"emergency": 1, "not": 0}.get(r["label"], -1)
        return y, "labels.csv"
    with open(data / "groups.csv", newline="", encoding="utf-8") as f:
        group = {int(r["crop"]): r["group"] for r in csv.DictReader(f)}
    with open(data / "group_labels.csv", newline="", encoding="utf-8") as f:
        glab = {r["group"]: r["label"].strip().upper() for r in csv.DictReader(f)}
    over = {}
    if (data / "crop_labels.csv").exists():
        with open(data / "crop_labels.csv", newline="", encoding="utf-8") as f:
            over = {int(r["crop"]): r["label"].strip().upper() for r in csv.DictReader(f)}
    for i, g in group.items():
        lab = over.get(i, glab.get(g, "U"))
        y[i] = {"E": 1, "N": 0}.get(lab, -1)
    return y, "group_labels.csv" + (" + crop_labels.csv" if over else "")


def fit(x: np.ndarray, y: np.ndarray, l2: float = 1.0, iters: int = 30) -> tuple[np.ndarray, float]:
    """Class-balanced, L2-regularised logistic regression by Newton's method. Returns (w, b)."""
    n, d = x.shape
    xb = np.hstack([x, np.ones((n, 1))])
    pos = max(1, int(y.sum()))
    sw = np.where(y == 1, n / (2 * pos), n / (2 * max(1, n - pos)))  # each class weighs the same
    reg = np.full(d + 1, l2)
    reg[-1] = 0.0  # don't shrink the bias
    theta = np.zeros(d + 1)
    for _ in range(iters):
        p = 1.0 / (1.0 + np.exp(-(xb @ theta)))
        grad = xb.T @ (sw * (p - y)) + reg * theta
        hess = (xb * (sw * p * (1 - p))[:, None]).T @ xb + np.diag(reg)
        step = np.linalg.solve(hess, grad)
        theta -= step
        if np.abs(step).max() < 1e-7:
            break
    return theta[:d], float(theta[d])


def predict(x: np.ndarray, w: np.ndarray, b: float) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-(x @ w + b)))


def auc(p: np.ndarray, y: np.ndarray) -> float:
    """Chance a random emergency crop scores above a random other crop."""
    pos, neg = p[y == 1], p[y == 0]
    if not len(pos) or not len(neg):
        return float("nan")
    order = np.argsort(np.concatenate([pos, neg]))
    ranks = np.empty(len(order))
    ranks[order] = np.arange(1, len(order) + 1)
    return float((ranks[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def scores(p: np.ndarray, y: np.ndarray, thr: float = 0.5) -> dict:
    tp = int(((p >= thr) & (y == 1)).sum())
    fp = int(((p >= thr) & (y == 0)).sum())
    fn = int(((p < thr) & (y == 1)).sum())
    tn = int(((p < thr) & (y == 0)).sum())
    return dict(acc=round((tp + tn) / max(1, len(y)), 3),
                emergency_found=round(tp / max(1, tp + fn), 3),    # recall
                ordinary_called_emergency=round(fp / max(1, fp + tn), 3),  # false positive rate
                auc=round(auc(p, y), 3), tp=tp, fp=fp, fn=fn, tn=tn)


def video_of(row: dict) -> str:
    return row["slug"]


def with_augmented(x: np.ndarray, y: np.ndarray, train: np.ndarray,
                   aug: tuple[np.ndarray, np.ndarray] | None) -> tuple[np.ndarray, np.ndarray]:
    """Training rows: the original crops in `train`, plus the augmented copies of those crops."""
    if aug is None:
        return x[train], y[train]
    xa, src = aug
    use = train[src]
    return np.vstack([x[train], xa[use]]), np.concatenate([y[train], y[src][use]])


def cross_check(x: np.ndarray, y: np.ndarray, zs: np.ndarray, rows: list[dict], l2: float,
                aug: tuple[np.ndarray, np.ndarray] | None = None) -> None:
    keep = y >= 0
    vids = np.array([video_of(r) for r in rows])
    out = np.full(len(y), np.nan)
    for v in sorted(set(vids[keep])):
        test = keep & (vids == v)
        train = keep & (vids != v)
        if y[train].min() == y[train].max():
            continue
        w, b = fit(*with_augmented(x, y, train, aug), l2)
        out[test] = predict(x[test], w, b)
    m = keep & ~np.isnan(out)
    print(f"leave-one-video-out on {int(m.sum())} labelled crops "
          f"({int(y[m].sum())} emergency, {int((y[m] == 0).sum())} not), threshold 0.5:")
    print(f"  trained probe : {json.dumps(scores(out[m], y[m]))}")
    print(f"  zero-shot CLIP: {json.dumps(scores(zs[m], y[m]))}")
    print("  per video (probe / zero-shot accuracy):")
    for v in sorted(set(vids[m])):
        s = m & (vids == v)
        print(f"    {v[:40]:40} n={int(s.sum()):4d}  {scores(out[s], y[s])['acc']:.3f} / {scores(zs[s], y[s])['acc']:.3f}")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--l2", type=float, default=1.0, help="regularisation strength")
    p.add_argument("--save", type=Path, help="train on all labelled crops and save the probe here (.npz)")
    p.add_argument("--augment", action="store_true",
                   help="also train on the dashcam-style copies from scripts/probe_augment.py")
    p.add_argument("--prelabel-mixed", action="store_true",
                   help="train on E/N groups, pre-label crops of M groups -> crop_labels.csv + sheet")
    a = p.parse_args()
    rows, x, zs = load(a.data)
    y, source = labels_for(a.data, len(rows))
    print(f"{len(rows)} crops, labels from {source}: {int((y == 1).sum())} emergency, "
          f"{int((y == 0).sum())} not, {int((y < 0).sum())} unlabelled/unsure")

    if a.prelabel_mixed:
        with open(a.data / "groups.csv", newline="", encoding="utf-8") as f:
            group = {int(r["crop"]): r["group"] for r in csv.DictReader(f)}
        with open(a.data / "group_labels.csv", newline="", encoding="utf-8") as f:
            mixed = {r["group"] for r in csv.DictReader(f) if r["label"].strip().upper() == "M"}
        idx = np.array([i for i, g in group.items() if g.split(".")[0] in mixed])
        keep = y >= 0
        w, b = fit(x[keep], y[keep], a.l2)
        pm = predict(x[idx], w, b)
        with open(a.data / "crop_labels.csv", "w", newline="", encoding="utf-8") as f:
            wr = csv.writer(f)
            wr.writerow(["crop", "label", "p_probe"])
            for i, pi in zip(idx, pm):
                wr.writerow([int(i), "E" if pi >= 0.5 else "N", round(float(pi), 3)])
        print(f"pre-labelled {len(idx)} crops of {len(mixed)} mixed groups: {int((pm >= 0.5).sum())} E, "
              f"{int((pm < 0.5).sum())} N ({int(((pm > 0.2) & (pm < 0.8)).sum())} unsure-ish, 0.2-0.8) "
              f"-> crop_labels.csv")
        return 0

    aug = None
    if a.augment:
        xa = np.load(a.data / "aug_embeddings.npy")
        aug = (xa / np.linalg.norm(xa, axis=1, keepdims=True), np.load(a.data / "aug_source.npy"))
        print(f"+ {len(aug[1])} augmented copies for training")
    cross_check(x, y, zs, rows, a.l2, aug)
    if a.save:
        keep = y >= 0
        w, b = fit(*with_augmented(x, y, keep, aug), a.l2)
        a.save.parent.mkdir(parents=True, exist_ok=True)
        np.savez(a.save, w=w.astype(np.float32), b=np.float32(b), l2=a.l2,
                 n_emergency=int(y[keep].sum()), n_not=int((y[keep] == 0).sum()))
        print(f"saved {a.save} (trained on {int(keep.sum())} crops)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
