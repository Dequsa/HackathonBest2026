"""Cut vehicle crops from clips for labelling the lightbar model.

    uv run python scripts/extract_crops.py clips/*.mp4 --out datasets/lightbar

Crops are exactly what the model sees at run time (src.flash.lightbar.crop_box).
Writes:
  <out>/images/<clip>_t<track>_f<frame>.jpg
  <out>/labels/<same>.txt   YOLO pseudo-label (class 0 = lightbar) from the colour/flash
                            heuristic, only where it found one. CHECK AND FIX THESE by hand
                            (CVAT / Roboflow / Intel Geti, YOLO format import).
Crops without a label file are negatives (vehicles without a lightbar) - also check them.
Suspicious tracks (roof light already flickering) are sampled more often than the rest.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import load_config  # noqa: E402
from src.detect.yolo import YoloDetector  # noqa: E402
from src.flash import FlashState, analyze_frame, prune  # noqa: E402
from src.flash.lightbar import crop_box, to_rel  # noqa: E402
from src.tracking import IouTracker  # noqa: E402


def extract(video: Path, out: Path, args: argparse.Namespace) -> tuple[int, int]:
    cfg = load_config(args.config)
    det_cfg = cfg.detector if args.device is None else replace(cfg.detector, device=args.device)
    detector, tracker, state = YoloDetector(det_cfg), IouTracker(cfg.tracker), FlashState()
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    (out / "images").mkdir(parents=True, exist_ok=True)
    (out / "labels").mkdir(parents=True, exist_ok=True)

    last_saved: dict[int, int] = {}
    per_track: dict[int, int] = {}
    saved = labelled = idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        boxes, ids = tracker.update([d.box for d in detector(frame)])
        result = analyze_frame(frame, boxes, ids, state, fps, cfg.flash)
        prune(state, cfg.tracker.max_missed_frames)

        for v in result.all_tracks:
            suspicious = v.light_swing >= cfg.lightbar.candidate_min_swing
            step = args.every if suspicious else args.every * args.negative_factor
            if idx - last_saved.get(v.track_id, -step) < step or per_track.get(v.track_id, 0) >= args.max_per_track:
                continue
            crop = crop_box(v.box, frame.shape, cfg.lightbar)
            if crop is None or min(crop[2] - crop[0], crop[3] - crop[1]) < args.min_size:
                continue
            name = f"{video.stem}_t{v.track_id}_f{idx:06d}"
            cv2.imwrite(str(out / "images" / f"{name}.jpg"), frame[crop[1] : crop[3], crop[0] : crop[2]])
            if v.lightbar_box is not None:
                x0, y0, x1, y1 = (min(1.0, max(0.0, c)) for c in to_rel(v.lightbar_box, crop))
                if x1 > x0 and y1 > y0:
                    (out / "labels" / f"{name}.txt").write_text(
                        f"0 {(x0 + x1) / 2:.6f} {(y0 + y1) / 2:.6f} {x1 - x0:.6f} {y1 - y0:.6f}\n"
                    )
                    labelled += 1
            last_saved[v.track_id] = idx
            per_track[v.track_id] = per_track.get(v.track_id, 0) + 1
            saved += 1
        idx += 1
    cap.release()
    return saved, labelled


def main() -> int:
    p = argparse.ArgumentParser(description="Extract vehicle crops for lightbar labelling")
    p.add_argument("videos", nargs="+", type=Path)
    p.add_argument("--out", type=Path, default=Path("datasets/lightbar"))
    p.add_argument("--config", type=Path, default=Path("config.yaml"))
    p.add_argument("--device", default=None, help="detector device override")
    p.add_argument("--every", type=int, default=5, help="frames between crops of a suspicious track")
    p.add_argument("--negative-factor", type=int, default=6, help="non-suspicious tracks sampled N x less often")
    p.add_argument("--max-per-track", type=int, default=30)
    p.add_argument("--min-size", type=int, default=24, help="skip crops smaller than this (px)")
    a = p.parse_args()

    (a.out).mkdir(parents=True, exist_ok=True)
    (a.out / "classes.txt").write_text("lightbar\n")
    for v in a.videos:
        saved, labelled = extract(v, a.out, a)
        print(f"{v.name}: {saved} crops, {labelled} with a pseudo-label")
    print(f"Now review {a.out}/images + labels (YOLO format, class 0 = lightbar).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
