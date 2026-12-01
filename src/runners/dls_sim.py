"""Run the DL Streamer callback without GStreamer (any OS): same decisions, same drawing.

    python -m src.runners.dls_sim clips/input.mp4 --out out/ [--show] [--device CPU]

Stands in for the DL Streamer pipeline of src/runners/dls.py:
  filesrc/decodebin3  -> OpenCV VideoCapture
  gvadetect           -> our YoloDetector (same yolo11n IR, same threshold, COCO labels)
  gvapython           -> the very same EmergencyCallback from src/runners/gva_callback.py,
                         fed BGRx frames and region objects shaped like gstgva's
  vah264enc/filesink  -> OpenCV VideoWriter
So the annotated video and JSONL show what the Intel laptop produces (boxes, alerts,
p_emerg); FPS does not (no GPU video path here). Small differences can come from
DL Streamer's own decoding/resizing.
"""

from __future__ import annotations

import argparse
import sys
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np

from src.config import load_config
from src.detect.yolo import YoloDetector
from src.runners.gva_callback import EmergencyCallback

COCO = {0: "person", 1: "bicycle", 2: "car", 3: "motorcycle", 5: "bus", 7: "truck", 9: "traffic_light"}
WINDOW = "dls_sim (q: quit, space: pause)"


class _Rect:
    def __init__(self, box: tuple[int, int, int, int]) -> None:
        self.x, self.y, self.w, self.h = box[0], box[1], box[2] - box[0], box[3] - box[1]


class _Region:
    """What gstgva's RegionOfInterest offers to the callback."""

    def __init__(self, box: tuple[int, int, int, int], class_id: int) -> None:
        self._box, self._cid = box, class_id

    def label(self) -> str:
        return COCO.get(self._cid, str(self._cid))

    def label_id(self) -> int:
        return self._cid

    def rect(self) -> _Rect:
        return _Rect(self._box)

    def object_id(self) -> int:
        return 0  # gvadetect without gvatrack gives no IDs (dls.py --tracker ours)


class _Frame:
    def __init__(self, bgrx: np.ndarray, regions: list[_Region]) -> None:
        self._img, self._regions = bgrx, regions

    def regions(self) -> list[_Region]:
        return self._regions

    @contextmanager
    def data(self, flag: object = None):  # flag: Gst.MapFlags in the real binding (ignored here)
        yield self._img


def run(video: Path, out_dir: Path, config: Path, device: str | None, show: bool, show_width: int) -> int:
    cfg = load_config(config)
    det_cfg = replace(cfg.detector, class_ids=tuple(range(80)))  # gvadetect passes every class
    if device:
        det_cfg = replace(det_cfg, device=device)
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        print(f"Cannot open {video}", file=sys.stderr)
        return 1
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    out_dir.mkdir(parents=True, exist_ok=True)
    out_video = out_dir / f"{video.stem}_annotated.mp4"
    out_json = out_dir / f"{video.stem}.jsonl"
    writer = cv2.VideoWriter(str(out_video), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

    detector = YoloDetector(det_cfg)
    # dls_sim stands in for gvadetect, so hand the callback every frame's boxes (no skipped frames).
    callback = EmergencyCallback(str(config), str(out_json), fps, video=str(video))
    callback.interval = 1
    n = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        regions = [_Region(d.box, d.class_id) for d in detector(frame)]
        bgrx = cv2.cvtColor(frame, cv2.COLOR_BGR2BGRA)
        callback.process_frame(_Frame(bgrx, regions))
        out = cv2.cvtColor(bgrx, cv2.COLOR_BGRA2BGR)
        writer.write(out)
        n += 1
        if show:
            if n == 1:
                cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
                cv2.resizeWindow(WINDOW, show_width, int(h * show_width / w))
            cv2.imshow(WINDOW, out)
            key = cv2.waitKey(1) & 0xFF
            if key == ord(" "):
                key = cv2.waitKey(0) & 0xFF
            if key in (ord("q"), 27):
                break
    if show:
        cv2.destroyAllWindows()
    cap.release()
    writer.release()
    callback.close()
    alerts = out_json.read_text(encoding="utf-8").count('"emergency_active":true')
    print(f"frames={n} alert_frames={alerts}")
    print(f"video: {out_video}\njsonl: {out_json}")
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="DL Streamer callback without GStreamer")
    p.add_argument("video", type=Path)
    p.add_argument("--out", type=Path, default=Path("out/dls_sim"))
    p.add_argument("--config", type=Path, default=Path("config.yaml"))
    p.add_argument("--device", default=None, help="override detector.device (CPU on Windows)")
    p.add_argument("--show", action="store_true", help="live window")
    p.add_argument("--show-width", type=int, default=960)
    a = p.parse_args(argv)
    return run(a.video, a.out, a.config, a.device, a.show, a.show_width)


if __name__ == "__main__":
    raise SystemExit(main())
