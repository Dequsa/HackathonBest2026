"""Fine-tune YOLO11n with an emergency_vehicle class and export it to OpenVINO INT8 (option C).

    uv run --extra export python scripts/yolo_train.py                    # train (Apple GPU) + export
    uv run --extra export python scripts/yolo_train.py --epochs 30 --device cpu

Starts from the COCO-pretrained yolo11n.pt (same size and speed as today's detector), trains on
datasets/yolo_emergency/data.yaml (scripts/yolo_dataset.py): 0 vehicle, 1 emergency_vehicle.
The INT8 OpenVINO model lands in models/yolo11n_emergency_int8_openvino_model/; switch to it with
  detector.model_xml: models/yolo11n_emergency_int8_openvino_model/<name>.xml
  detector.class_ids: [0, 1]     detector.emergency_class: 1     classifier.source: detector
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", type=Path, default=ROOT / "datasets" / "yolo_emergency" / "data.yaml")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--device", default="mps", help="mps (Apple GPU), cpu, or 0 for an NVIDIA GPU")
    p.add_argument("--name", default="emergency")
    p.add_argument("--weights", default="yolo11n.pt", help="start from these weights (e.g. an earlier best.pt)")
    p.add_argument("--export-only", type=Path, help="skip training, export this best.pt")
    a = p.parse_args()

    from ultralytics import YOLO

    if a.export_only:
        best = a.export_only
    else:
        model = YOLO(a.weights)
        model.train(data=str(a.data), epochs=a.epochs, imgsz=a.imgsz, batch=a.batch, device=a.device,
                    project=str(ROOT / "runs"), name=a.name, exist_ok=True, patience=10, workers=4,
                    plots=False, verbose=False)
        best = ROOT / "runs" / a.name / "weights" / "best.pt"
    exported = Path(YOLO(str(best)).export(format="openvino", int8=True, data=str(a.data), imgsz=a.imgsz))
    dest = ROOT / "models" / f"yolo11n_{a.name}_int8_openvino_model"
    if dest.exists():
        shutil.rmtree(dest)
    shutil.move(str(exported), dest)
    print(f"exported -> {dest}  (xml: {next(dest.glob('*.xml')).name})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
