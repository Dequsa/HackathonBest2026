"""Train the lightbar detector and export it to OpenVINO INT8 with a static input (NPU-friendly).

Run on the machine with the RTX (Gigabyte A16), then copy models/lightbar_int8_openvino_model/
to the presentation laptop:

    uv run --extra export python scripts/train_lightbar.py --source datasets/lightbar --device 0

--source is a folder with images/ and labels/ (YOLO format, class 0 = lightbar), as written by
scripts/extract_crops.py after manual review. Images without a label file are negatives.
Export only (already trained):  --export-only runs/lightbar/train/weights/best.pt
"""

from __future__ import annotations

import argparse
import random
import shutil
from pathlib import Path

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp"}


def make_split(source: Path, val_frac: float, seed: int) -> Path:
    """Split by clip (filename prefix before _t), so near-identical frames don't leak into val."""
    images = sorted(p for p in (source / "images").iterdir() if p.suffix.lower() in IMG_EXT)
    if not images:
        raise SystemExit(f"No images in {source / 'images'}")
    clips = sorted({p.name.split("_t")[0] for p in images})
    random.Random(seed).shuffle(clips)
    n_val = max(1, round(len(clips) * val_frac)) if len(clips) > 1 else 0
    val_clips = set(clips[:n_val])
    train = [p for p in images if p.name.split("_t")[0] not in val_clips]
    val = [p for p in images if p.name.split("_t")[0] in val_clips] or train[: max(1, len(train) // 10)]

    (source / "train.txt").write_text("\n".join(str(p.resolve()) for p in train) + "\n")
    (source / "val.txt").write_text("\n".join(str(p.resolve()) for p in val) + "\n")
    data = source / "data.yaml"
    data.write_text(
        f"path: {source.resolve().as_posix()}\ntrain: train.txt\nval: val.txt\nnames:\n  0: lightbar\n"
    )
    print(f"split: {len(train)} train / {len(val)} val images, val clips: {sorted(val_clips) or 'random 10%'}")
    return data


def export(weights: Path, data: Path | None, imgsz: int, fp: bool) -> Path:
    from ultralytics import YOLO

    kwargs = dict(format="openvino", imgsz=imgsz, dynamic=False, batch=1, int8=not fp, half=fp)
    if data is not None and not fp:
        kwargs["data"] = str(data)  # calibration images for INT8
    exported = Path(YOLO(str(weights)).export(**kwargs))
    dest = Path("models") / ("lightbar_fp16_openvino_model" if fp else "lightbar_int8_openvino_model")
    if dest.exists():
        shutil.rmtree(dest)
    shutil.move(str(exported), dest)
    # Stable file names so config.yaml doesn't change between trainings.
    for ext in (".xml", ".bin"):
        src = next(dest.glob(f"*{ext}"))
        if src.name != f"lightbar{ext}":
            src.rename(dest / f"lightbar{ext}")
    print(f"Exported to {dest}/lightbar.xml (static 1x3x{imgsz}x{imgsz})")
    return dest


def main() -> int:
    p = argparse.ArgumentParser(description="Train + export the lightbar detector")
    p.add_argument("--source", type=Path, default=Path("datasets/lightbar"))
    p.add_argument("--model", default="yolo11n.pt", help="pretrained start point")
    p.add_argument("--imgsz", type=int, default=224, help="must match lightbar.input_size in config.yaml")
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--device", default="0", help="'0' = first CUDA GPU, 'cpu' otherwise")
    p.add_argument("--val-frac", type=float, default=0.2)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--fp", action="store_true", help="export FP16 instead of INT8")
    p.add_argument("--export-only", type=Path, default=None, help="skip training, export these weights")
    a = p.parse_args()

    data = make_split(a.source, a.val_frac, a.seed) if (a.source / "images").exists() else None
    if a.export_only:
        export(a.export_only, data, a.imgsz, a.fp)
        return 0
    if data is None:
        raise SystemExit(f"{a.source}/images not found")

    from ultralytics import YOLO

    model = YOLO(a.model)
    model.train(
        data=str(data), imgsz=a.imgsz, epochs=a.epochs, batch=a.batch, device=a.device,
        project="runs/lightbar", name="train", exist_ok=True, seed=a.seed,
        fliplr=0.5, mosaic=0.5, hsv_h=0.005,  # keep hue augmentation tiny: colour is the signal
    )
    best = Path("runs/lightbar/train/weights/best.pt")
    export(best, data, a.imgsz, a.fp)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
