"""Debug viewer: step through a clip and see what the detector and flash logic see.

    uv run python -m src.runners.debug_ui clips/short.mp4 [--ignore-region 0.86,0,1,0.11]

Plain OpenCV window (no browser). Click a vehicle to inspect it.

Keys:
  space  play / pause          .  step one frame (when paused)
  d      all YOLO detections   b  roof bands
  m      blue light mask       w  bright (any colour) mask
  l      lightbar boxes
  n      select next track     r  reload config.yaml (and restart from here)
  f      fast (no frame pacing) s  save screenshot to out/
  q/esc  quit
"""

from __future__ import annotations

import argparse
import time
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np

from src.config import Config, load_config
from src.detect.yolo import Detection, YoloDetector
from src.flash import FlashState, FrameResult, VehicleResult, analyze_frame, prune
from src.flash.color import (blank_ignored, blank_other_vehicles, bright_mask, emergency_color_mask, roof_band,
                             scene_brightness)
from src.fps import FpsMeter
from src.scenecut import SceneCut
from src.tracking import IouTracker

WIN = "akcja-spucha debug"
PANEL_W = 440
COCO = {2: "car", 3: "moto", 5: "bus", 7: "truck"}

GREEN, RED, ORANGE = (80, 220, 80), (60, 60, 255), (0, 165, 255)
GREY, WHITE, CYAN, MAGENTA = (150, 150, 150), (255, 255, 255), (255, 255, 0), (255, 0, 255)
BLUE, YELLOW, DARK = (255, 140, 0), (0, 230, 255), (32, 32, 32)


class Viewer:
    def __init__(self, video: Path, config_path: Path, ignore: tuple) -> None:
        self.video, self.config_path, self.ignore = video, config_path, ignore
        self.cap = cv2.VideoCapture(str(video))
        if not self.cap.isOpened():
            raise SystemExit(f"Cannot open {video}")
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 30.0
        self.n_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        w, h = int(self.cap.get(3)), int(self.cap.get(4))
        self.frame_wh = (w, h)
        self.scale = min(1280 / w, 720 / h)
        self.show = {"d": True, "b": True, "m": True, "w": False, "l": True}
        self.playing, self.fast = True, False
        self.selected: int | None = None
        self.click: tuple[int, int] | None = None
        self.seek_to: int | None = None
        self.load_config()

    # --- state -----------------------------------------------------------------------
    def load_config(self) -> None:
        cfg = load_config(self.config_path)
        if self.ignore:
            cfg = replace(cfg, flash=replace(cfg.flash, ignore_regions=cfg.flash.ignore_regions + self.ignore))
        self.cfg: Config = cfg
        self.detector = YoloDetector(cfg.detector)
        self.reset()

    def reset(self) -> None:
        self.tracker = IouTracker(self.cfg.tracker, frame_size=self.frame_wh)
        self.cuts, self.cut_pending = SceneCut(self.cfg.tracker), False
        self.state, self.meter = FlashState(), FpsMeter()
        self.dets: list[Detection] = []
        self.idx = int(self.cap.get(cv2.CAP_PROP_POS_FRAMES))
        self.warm_from = self.idx  # temporal stats need ~window_s after a seek/reset

    def step(self) -> bool:
        ok, frame = self.cap.read()
        if not ok:
            return False
        self.frame = frame
        self.cut_pending |= self.cuts.step(frame)
        if (self.idx - self.warm_from) % self.cfg.detector.inference_interval == 0:
            self.dets = self.detector(frame)
            boxes, ids = self.tracker.update([d.box for d in self.dets], cut=self.cut_pending)
            self.cut_pending = False
        else:
            boxes, ids = self.tracker.predict()
        self.result: FrameResult = analyze_frame(frame, boxes, ids, self.state, self.fps, self.cfg.flash)
        prune(self.state, self.cfg.tracker.max_missed_frames)
        self.pipeline_fps = self.meter.tick()
        self.idx += 1
        live = {v.track_id for v in self.result.all_tracks}
        if self.selected not in live:  # follow something interesting by default
            pick = self.result.vehicles or self.result.all_tracks
            self.selected = max(pick, key=lambda v: v.confidence).track_id if pick else None
        return True

    # --- drawing ---------------------------------------------------------------------
    def s(self, *xy: float) -> tuple[int, ...]:
        return tuple(int(round(v * self.scale)) for v in xy)

    def draw_frame(self) -> np.ndarray:
        f, cfg = self.frame, self.cfg.flash
        view = cv2.resize(f, None, fx=self.scale, fy=self.scale, interpolation=cv2.INTER_NEAREST)
        h, w = f.shape[:2]
        for fx0, fy0, fx1, fy1 in cfg.ignore_regions:
            cv2.rectangle(view, self.s(fx0 * w, fy0 * h), self.s(fx1 * w, fy1 * h), GREY, 1)
            cv2.putText(view, "ignored", self.s(fx0 * w + 2, fy1 * h - 3), 0, 0.4, GREY, 1)
        if self.show["d"]:
            for d in self.dets:
                cv2.rectangle(view, self.s(*d.box[:2]), self.s(*d.box[2:]), GREY, 1)
                cv2.putText(view, f"{COCO.get(d.class_id, d.class_id)} {d.score:.2f}",
                            self.s(d.box[0], d.box[3]), 0, 0.4, GREY, 1)
        for v in self.result.all_tracks:
            band = roof_band(v.box, f.shape, cfg)
            if self.show["w"]:  # bright (any colour) pixels over the whole box, as the analyzer sees them
                bx0, by0 = max(0, v.box[0]), max(0, v.box[1])
                bx1, by1 = min(f.shape[1], v.box[2]), min(f.shape[0], v.box[3])
                if bx1 - bx0 > 1 and by1 - by0 > 1:
                    region = (bx0, by0, bx1, by1)
                    m = bright_mask(f[by0:by1, bx0:bx1], cfg)
                    blank_ignored(m, region, f.shape, cfg.ignore_regions)
                    if cfg.exclusive_ownership:
                        blank_other_vehicles(m, region, v.box, [t.box for t in self.result.all_tracks
                                                                 if t.track_id != v.track_id])
                    (sx0, sy0), (sx1, sy1) = self.s(bx0, by0), self.s(bx1, by1)
                    big = cv2.resize(m, (sx1 - sx0, sy1 - sy0), interpolation=cv2.INTER_NEAREST)
                    sub = view[sy0:sy1, sx0:sx1]
                    sub[big[: sub.shape[0], : sub.shape[1]] > 0] = MAGENTA
            if band and self.show["m"]:
                (sx0, sy0), (sx1, sy1) = self.s(*band[:2]), self.s(*band[2:])
                if sx1 > sx0 and sy1 > sy0:
                    big = cv2.resize(self.band_mask(band, v), (sx1 - sx0, sy1 - sy0), interpolation=cv2.INTER_NEAREST)
                    sub = view[sy0:sy1, sx0:sx1]
                    sub[big[: sub.shape[0], : sub.shape[1]] > 0] = CYAN
            if band and self.show["b"]:
                cv2.rectangle(view, self.s(*band[:2]), self.s(*band[2:]), YELLOW, 1)
            col = RED if v.active else ORANGE if self.lit_now(v) > 0 else WHITE
            thick = 3 if v.track_id == self.selected else 1
            cv2.rectangle(view, self.s(*v.box[:2]), self.s(*v.box[2:]), col, thick)
            label = f"#{v.track_id}" + (f" EMERGENCY {v.confidence:.2f}" if v.active else "")
            cv2.putText(view, label, self.s(v.box[0], v.box[1] - 4), 0, 0.5, col, 1 + (thick > 1))
            if v.lightbar_box and self.show["l"]:
                cv2.rectangle(view, self.s(*v.lightbar_box[:2]), self.s(*v.lightbar_box[2:]), BLUE, 2)
        self.draw_status(view)
        return view

    def draw_status(self, view: np.ndarray) -> None:
        active = self.result.emergency_active
        bar = f"frame {self.idx - 1}/{self.n_frames}  t={(self.idx - 1) / self.fps:6.2f}s  " \
              f"FPS {self.pipeline_fps or 0:5.1f}  tracks {len(self.result.all_tracks)}  " \
              f"{'PLAY' if self.playing else 'PAUSE'}{' FAST' if self.fast else ''}"
        cv2.rectangle(view, (0, 0), (view.shape[1], 46), DARK, -1)
        cv2.putText(view, "EMERGENCY ACTIVE" if active else "clear", (8, 20), 0, 0.6, RED if active else GREEN, 2)
        cv2.putText(view, bar, (200, 20), 0, 0.5, WHITE, 1)
        toggles = "  ".join(f"[{k}] {n}:{'on' if self.show[k] else 'off'}"
                            for k, n in (("d", "dets"), ("b", "bands"), ("m", "blue"), ("w", "bright"), ("l", "lightbar")))
        warm = self.idx - self.warm_from < self.cfg.flash.window_s * self.fps
        cv2.putText(view, toggles + ("   warming up (flash stats need about 1 s)..." if warm else ""), (8, 40), 0, 0.42, GREY, 1)

    def band_mask(self, band: tuple[int, int, int, int], v: VehicleResult) -> np.ndarray:
        """The same lit-colour mask the analyzer uses: ignored regions and ownership applied."""
        x0, y0, x1, y1 = band
        mask = emergency_color_mask(self.frame[y0:y1, x0:x1], self.cfg.flash)
        blank_ignored(mask, band, self.frame.shape, self.cfg.flash.ignore_regions)
        if self.cfg.flash.exclusive_ownership:
            others = [t.box for t in self.result.all_tracks if t.track_id != v.track_id]
            blank_other_vehicles(mask, band, v.box, others)
        return mask

    def scene_brightness(self) -> float:
        """Same measure the analyzer uses to skip the bright check in daylight."""
        return scene_brightness(self.frame)

    def lit_now(self, v: VehicleResult) -> float:
        hist = self.state.tracks.get(v.track_id)
        return hist.scores[-1] if hist and hist.scores else 0.0

    def draw_panel(self, height: int) -> np.ndarray:
        p = np.full((height, PANEL_W, 3), 24, np.uint8)
        v = next((t for t in self.result.all_tracks if t.track_id == self.selected), None)
        y = 22
        if v is None:
            cv2.putText(p, "no track selected (click a vehicle)", (10, y), 0, 0.5, GREY, 1)
            return p
        cfg, hist, vd = self.cfg.flash, self.state.tracks.get(v.track_id), v.verdict
        cv2.putText(p, f"Track #{v.track_id}  box {v.box[2]-v.box[0]}x{v.box[3]-v.box[1]}px", (10, y), 0, 0.55, WHITE, 1)

        band = roof_band(v.box, self.frame.shape, cfg)
        if band:
            x0, y0, x1, y1 = band
            crop = self.frame[y0:y1, x0:x1]
            mask = self.band_mask(band, v)
            ch = 90
            cw = PANEL_W - 20
            y += 10
            p[y : y + ch, 10 : 10 + cw] = cv2.resize(crop, (cw, ch), interpolation=cv2.INTER_NEAREST)
            cv2.putText(p, "roof band", (14, y + 14), 0, 0.4, YELLOW, 1)
            y += ch + 4
            m = cv2.resize(mask, (cw, ch), interpolation=cv2.INTER_NEAREST)
            p[y : y + ch, 10 : 10 + cw][m > 0] = CYAN
            cv2.rectangle(p, (10, y), (10 + cw, y + ch), GREY, 1)
            cv2.putText(p, "lit-colour mask", (14, y + 14), 0, 0.4, CYAN, 1)
            y += ch + 8

        if hist and len(hist.scores) > 1:
            y = self.draw_graph(p, y, hist)

        n = len(hist.scores) if hist else 0
        hold_left = 0
        if hist and hist.flash_frame is not None:
            hold_left = int(cfg.alert_hold_s * self.fps) - (self.state.frame_idx - 1 - hist.flash_frame)
        bv = v.bright_verdict
        rows = [
            ("BLUE check (roof band)", None),
            (f"samples   {n} / need {cfg.min_samples}", n >= cfg.min_samples),
            (f"swing     {vd.swing:.3f}  need >= {cfg.min_swing}", vd.swing >= cfg.min_swing),
            (f"cycles    {vd.cycles:.1f}    need >= {cfg.min_cycles}", vd.cycles >= cfg.min_cycles),
            (f"rate      {vd.hz:.1f} Hz  need {cfg.min_hz}-{cfg.max_hz}", cfg.min_hz <= vd.hz <= cfg.max_hz),
            (f"L/R corr  {vd.lr_corr:+.2f}  " + ("alternating (+)" if vd.lr_corr <= cfg.antiphase_corr
                                                  else "in sync, hazard? (-)" if vd.lr_corr >= cfg.hazard_sync_corr else ""), None),
            (f"sharpness {vd.sharpness:.2f}  need >= {cfg.min_step_sharpness:g}" if cfg.min_step_sharpness > 0
             else f"sharpness {vd.sharpness:.2f}  (check off)",
             vd.sharpness >= cfg.min_step_sharpness if cfg.min_step_sharpness > 0 else None),
            (f"off ratio {vd.off_ratio:.2f}  need <= {cfg.max_off_ratio:g}" if cfg.max_off_ratio > 0
             else f"off ratio {vd.off_ratio:.2f}  (check off)",
             vd.off_ratio <= cfg.max_off_ratio if cfg.max_off_ratio > 0 else None),
            (f"conf      {vd.confidence:.2f}  -> {'FLASHING' if vd.flashing else 'no'}", vd.flashing),
            ((f"BRIGHT check ({'roof band' if cfg.bright_region == 'roof' else 'whole box'}, near-white spots)" if bv is not None else
              f"BRIGHT check skipped: scene {self.scene_brightness():.0f} > {cfg.bright_max_scene_brightness:g}")
             if cfg.bright_check else "BRIGHT check: off", None),
        ]
        if bv is not None:
            rows += [
                (f"swing {bv.swing:.3f}/{cfg.bright_min_swing}  cyc {bv.cycles:.1f}  {bv.hz:.1f} Hz",
                 bv.swing >= cfg.bright_min_swing and bv.cycles >= cfg.min_cycles),
                (f"blue seen in box: {'yes' if v.blue_seen else 'no'}  conf {bv.confidence:.2f}"
                 f"  -> {'FLASHING' if bv.flashing and v.blue_seen else 'no'}", bv.flashing and v.blue_seen),
            ]
        if v.note:
            rows.append((f"dropped: {v.note}", False))
        rows.append((f"ACTIVE via {v.source}" if v.source else
                     f"ACTIVE (hold {max(0, hold_left)} more frames)" if v.active else "not reported", v.active))
        for text, ok in rows:
            col = WHITE if ok is None else GREEN if ok else RED
            cv2.putText(p, ("OK  " if ok else "--  " if ok is False else "    ") + text, (10, y), 0, 0.48, col, 1)
            y += 20
        y += 6
        for line in ("space play/pause  . step  click: select", "d b m w l: layers  n: next track",
                     "r: reload config.yaml  f: fast  s: screenshot", "q: quit"):
            cv2.putText(p, line, (10, y), 0, 0.42, GREY, 1)
            y += 17
        return p

    def draw_graph(self, p: np.ndarray, y: int, hist) -> int:
        gw, gh, x0 = PANEL_W - 20, 90, 10
        cv2.rectangle(p, (x0, y), (x0 + gw, y + gh), (60, 60, 60), 1)
        series = [(hist.scores, WHITE), (hist.left, CYAN), (hist.right, MAGENTA)]
        top = max(max(s) for s, _ in series) or 1e-6
        top = max(top, self.cfg.flash.min_swing * 2)
        maxlen = hist.scores.maxlen
        for s, col in series:
            pts = [(x0 + int(i * gw / max(1, maxlen - 1)), y + gh - int(val / top * (gh - 4)) - 2) for i, val in enumerate(s)]
            if len(pts) > 1:
                cv2.polylines(p, [np.array(pts, np.int32)], False, col, 1)
        cv2.putText(p, f"lit share, last {self.cfg.flash.window_s:g}s  (white all, cyan L, magenta R)  max {top:.3f}",
                    (x0 + 4, y + 12), 0, 0.35, GREY, 1)
        return y + gh + 18

    # --- input -----------------------------------------------------------------------
    def on_mouse(self, event: int, x: int, y: int, *_: object) -> None:
        if event == cv2.EVENT_LBUTTONDOWN:
            self.click = (x, y)

    def on_seek(self, pos: int) -> None:
        if abs(pos - (self.idx - 1)) > 1:
            self.seek_to = pos

    def handle_click(self) -> None:
        if not self.click:
            return
        fx, fy = self.click[0] / self.scale, self.click[1] / self.scale
        hits = [v for v in self.result.all_tracks if v.box[0] <= fx <= v.box[2] and v.box[1] <= fy <= v.box[3]]
        if hits:
            self.selected = min(hits, key=lambda v: (v.box[2] - v.box[0]) * (v.box[3] - v.box[1])).track_id
        self.click = None

    def run(self) -> None:
        cv2.namedWindow(WIN, cv2.WINDOW_AUTOSIZE)
        cv2.setMouseCallback(WIN, self.on_mouse)
        cv2.createTrackbar("frame", WIN, 0, max(1, self.n_frames - 1), self.on_seek)
        if not self.step():
            return
        while True:
            t0 = time.perf_counter()
            if self.seek_to is not None:
                self.cap.set(cv2.CAP_PROP_POS_FRAMES, self.seek_to)
                self.seek_to = None
                self.reset()
                if not self.step():
                    break
            self.handle_click()
            view = self.draw_frame()
            canvas = np.hstack([view, self.draw_panel(view.shape[0])])
            cv2.imshow(WIN, canvas)
            cv2.setTrackbarPos("frame", WIN, self.idx - 1)

            wait = 1 if self.fast or not self.playing else max(1, int(1000 / self.fps - (time.perf_counter() - t0) * 1000))
            key = cv2.waitKey(wait if self.playing else 30) & 0xFF
            if key in (ord("q"), 27):
                break
            if chr(key) in self.show:
                self.show[chr(key)] = not self.show[chr(key)]
            elif key == ord(" "):
                self.playing = not self.playing
            elif key == ord("f"):
                self.fast = not self.fast
            elif key == ord("n") and self.result.all_tracks:
                ids = [v.track_id for v in self.result.all_tracks]
                self.selected = ids[(ids.index(self.selected) + 1) % len(ids)] if self.selected in ids else ids[0]
            elif key == ord("r"):
                self.cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, self.idx - 1))
                self.load_config()
                self.step()
            elif key == ord("s"):
                Path("out").mkdir(exist_ok=True)
                path = f"out/debug_{self.video.stem}_f{self.idx - 1}.png"
                cv2.imwrite(path, canvas)
                print("saved", path)
            if (self.playing or key == ord(".")) and not self.step():
                self.playing = False  # end of clip: stay on the last frame
        cv2.destroyAllWindows()


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Debug viewer for the emergency light detector")
    p.add_argument("video", type=Path)
    p.add_argument("--config", type=Path, default=Path("config.yaml"))
    p.add_argument("--start", type=float, default=0.0, help="start time in seconds")
    p.add_argument("--ignore-region", action="append", default=[], metavar="X0,Y0,X1,Y1",
                   help="screen area to ignore, as fractions of the frame (repeatable)")
    a = p.parse_args(argv)
    ignore = tuple(tuple(float(x) for x in r.split(",")) for r in a.ignore_region)
    v = Viewer(a.video, a.config, ignore)
    if a.start:
        v.cap.set(cv2.CAP_PROP_POS_MSEC, a.start * 1000)
        v.reset()
    v.run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
