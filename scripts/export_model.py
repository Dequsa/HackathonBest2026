"""Export a pretrained Ultralytics YOLO to OpenVINO IR (INT8) into models/.

    uv run --extra export python scripts/export_model.py --weights yolo11n.pt
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--weights", default="yolo11n.pt")
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--fp", action="store_true", help="export FP16 instead of INT8")
    a = p.parse_args()

    from ultralytics import YOLO

    exported = Path(YOLO(a.weights).export(format="openvino", imgsz=a.imgsz, int8=not a.fp, half=a.fp))
    name = exported.name
    if a.imgsz != 640:  # e.g. yolo11n_960_int8_openvino_model; don't overwrite the committed 640 IR
        stem = Path(a.weights).stem
        name = name.replace(stem, f"{stem}_{a.imgsz}", 1)
    dest = Path("models") / name
    if dest.exists():
        shutil.rmtree(dest)
    shutil.move(str(exported), dest)
    print(f"Exported to {dest}. Point detector.model_xml in config.yaml at the .xml inside it.")


if __name__ == "__main__":
    main()
