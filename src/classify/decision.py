"""Final alert decision: flashing lights (src/flash) x "is it an emergency vehicle?" (CLIP).

The flash logic runs twice per frame on the same tracks:
  - blue only   (cfg.flash with use_red=False): the original behaviour
  - blue + red  (use_red=True), only if classifier.red_for_emergency
CLIP classifies a track once its lights start to swing (a "suspect"), then every
classifier.interval_frames frames; p_emergency is smoothed per track. Per vehicle:

  p >= high          -> alert on the blue+red verdict (or blue, whichever is active)
  low <= p < high    -> alert on blue only, with flash confidence >= mid_min_flash_conf
  p < low            -> no alert
  p unknown (None)   -> blue only, as without the classifier (box too small / not suspect yet)

confidence = flash confidence x p (flash confidence alone when p is unknown).

Lightbar model (optional, assist only): when CLIP cannot judge a flashing vehicle (p unknown,
e.g. a small or dark box at night, or 'mid'), a lightbar the model has seen on it repeatedly
vouches for it (lightbar.vouch_unknown / vouch_mid). It never removes an alert.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import numpy as np

from src.config import ClassifierConfig, Config, LightbarConfig
from src.flash import FlashState, FrameResult, VehicleResult, analyze_frame, prune
from src.flash.color import Box, emergency_color_mask, roof_band, scene_brightness
from src.flash.lightbar import LightbarHint, fresh, vouches

Classifier = Callable[[np.ndarray, list[Box]], list[float | None]]


def _area(b: Box) -> int:
    return max(0, b[2] - b[0]) * max(0, b[3] - b[1])


def _inside(inner: Box, outer: Box) -> float:
    """Share of `inner`'s area that lies inside `outer`."""
    w = min(inner[2], outer[2]) - max(inner[0], outer[0])
    h = min(inner[3], outer[3]) - max(inner[1], outer[1])
    a = _area(inner)
    return (w * h) / a if w > 0 and h > 0 and a > 0 else 0.0


def tier(p: float | None, cc: ClassifierConfig) -> str | None:
    if p is None:
        return None
    return "high" if p >= cc.high else ("low" if p < cc.low else "mid")


def decide_vehicle(
    p: float | None, blue: VehicleResult, red: VehicleResult | None, cc: ClassifierConfig,
    hint: LightbarHint | None = None, lb: LightbarConfig | None = None,
) -> VehicleResult | None:
    """Reported vehicle (with combined confidence), or None if it must not raise an alert.
    `hint`/`lb`: the lightbar model may vouch for a blue-flashing vehicle CLIP can't judge."""
    t = tier(p, cc)
    vouched = lb is not None and vouches(hint, lb) and blue.active
    if t is None:  # not classified (too small / not suspect yet)
        if blue.active and (cc.unknown_alerts or (vouched and lb.vouch_unknown)):
            return blue
        return None
    assert p is not None
    if t == "mid" and not cc.mid_alerts and vouched and lb.vouch_mid:
        return replace(blue, confidence=float(np.clip(blue.confidence * max(p, hint.score), 0.0, 1.0)))
    if t == "low" or (t == "mid" and not cc.mid_alerts):
        return None
    if t == "high":
        src = red if (red is not None and red.active) else blue
        if not src.active:
            return None
        return replace(src, confidence=float(np.clip(src.confidence * p, 0.0, 1.0)))
    if blue.active and blue.confidence >= cc.mid_min_flash_conf:
        return replace(blue, confidence=float(np.clip(blue.confidence * p, 0.0, 1.0)))
    return None


class _Done:
    """Stand-in for a Future when the red pass runs inline."""

    def __init__(self, value: FrameResult) -> None:
        self.value = value

    def result(self) -> FrameResult:
        return self.value


class EmergencyDecider:
    """Drop-in replacement for analyze_frame + prune when classifier.enabled is true."""

    def __init__(self, cfg: Config, fps: float, classifier: Classifier | None = None) -> None:
        if classifier is None:
            from src.classify.clip import EmergencyClassifier

            classifier = EmergencyClassifier(cfg.classifier)
        self.cfg, self.cc, self.fps, self.clf = cfg, cfg.classifier, fps, classifier
        # Blue pass stays blue-only even with a siren: red counts only through the CLIP gate.
        self.blue_cfg = replace(cfg.flash, use_red=False, siren_enables_red=False)
        self.red_cfg = replace(cfg.flash, use_red=True)
        self.blue_state = FlashState()
        self.red_state = FlashState() if self.cc.red_for_emergency else None
        self.p: dict[int, float] = {}
        self.reads: dict[int, int] = {}  # CLIP reads per track
        self.p_probe: dict[int, float] = {}  # trained-probe p per track (classifier.neighbour_probe)
        self.last_cls: dict[int, int] = {}
        self.frame_idx = 0
        # Blue and red passes are independent (own FlashState each): run them side by side.
        self._pool = ThreadPoolExecutor(max_workers=1) if cfg.classifier.parallel_passes else None
        self._job: tuple[list[int], list] | None = None  # CLIP run in flight (classifier.async_clip)
        self.spill_frame: dict[int, int] = {}  # track -> last frame its light looked like spill
        self._last_tracks: list[VehicleResult] = []
        self.last_red: dict[int, VehicleResult] = {}  # red + blue pass of the last frame (UI explanation)

    def step(self, frame: np.ndarray, boxes: Sequence[Box], track_ids: Sequence[int],
             siren: bool = False, hints: Mapping[int, LightbarHint] | None = None,
             siren_heard: bool = False) -> FrameResult:
        """`siren`: lowers the bar for flashing vehicles (only with siren.affects_decision).
        `siren_heard`: a siren is heard at all; with siren.clip_high_alert a CLIP-'high' vehicle alerts.
        `hints`: lightbar-model answers per track (src/detect/lightbar.py), assist only."""
        max_missed = self.cfg.tracker.max_missed_frames
        lb = self.cfg.lightbar if hints is not None else None
        scene = scene_brightness(frame)  # once per frame, shared by both passes
        shared: dict = {}  # roof crops and bright masks, identical for both passes
        red_future = None
        red_by_id: dict[int, VehicleResult] = {}
        if self.red_state is not None:
            # Red only matters for vehicles CLIP may rate 'high': skip the ones already rated low
            skip = {t for t in track_ids if tier(self.p.get(t), self.cc) == "low"} if self.cc.red_skip_low else set()
            red_args = (frame, boxes, track_ids, self.red_state, self.fps, self.red_cfg)
            red_kw = dict(siren=siren, skip_ids=skip, scene_bright=scene, shared=shared, hints=hints, lb_cfg=lb)
            if self._pool is not None:  # red pass on a second thread: own state, OpenCV releases the GIL
                red_future = self._pool.submit(analyze_frame, *red_args, **red_kw)
            else:
                red_future = _Done(analyze_frame(*red_args, **red_kw))
        blue = analyze_frame(frame, boxes, track_ids, self.blue_state, self.fps, self.blue_cfg, siren=siren,
                             scene_bright=scene, shared=shared, hints=hints, lb_cfg=lb)
        prune(self.blue_state, max_missed)
        if red_future is not None:
            red = red_future.result()
            prune(self.red_state, max_missed)
            red_by_id = {v.track_id: v for v in red.all_tracks}

        self._classify_suspects(frame, blue.all_tracks, red_by_id)

        reported = []
        idx = self.blue_state.frame_idx - 1  # analyze_frame already advanced it
        vouched: set[int] = set()  # alerts that exist only because the lightbar model vouched
        for v in blue.all_tracks:
            hint = fresh(hints.get(v.track_id), idx, self.fps, lb) if (hints and lb) else None
            p = self.p_emergency(v.track_id)
            red_v = red_by_id.get(v.track_id)
            d = decide_vehicle(p, v, red_v, self.cc, hint, lb)
            if d is None and siren_heard and self.cfg.siren.clip_high_alert and tier(p, self.cc) == "high":
                # A siren is heard and CLIP is sure this vehicle is an emergency vehicle (p >= high
                # after min_reads_high reads; CLIP only ever runs on vehicles whose lights moved):
                # alert even if its flashing is not confirmed yet (daylight lamps, odd rhythm).
                d = replace(v, confidence=float(p), active=True, source="siren+CLIP")
            if d is None:
                continue
            reported.append(d)
            if hint is not None and decide_vehicle(p, v, red_v, self.cc) is None:
                vouched.add(v.track_id)
        own = self._filter(frame, [v for v in reported if v.track_id not in vouched], blue.all_tracks, boxes)
        if vouched:
            # Assist only: a vouched vehicle may add itself but never change the other alerts,
            # now or later. It goes through the same filters, is dropped next to a regular alert
            # (spill), and the filters' memory (spill marks, held for spill_hold_s) is restored
            # afterwards, so judging it early can't block the vehicle once CLIP is sure of it.
            memory = dict(self.spill_frame)
            extra = [v for v in self._filter(frame, own + [v for v in reported if v.track_id in vouched],
                                             blue.all_tracks, boxes)
                     if v.track_id in vouched and not any(self._touching(v.box, o.box) for o in own)]
            self.spill_frame = memory
            own = own + extra
        reported = own

        live = set(self.blue_state.tracks)
        for cache in (self.p, self.p_probe, self.reads, self.spill_frame, self.last_cls):
            for tid in [t for t in cache if t not in live]:
                del cache[tid]
        self.frame_idx += 1
        self._last_tracks = blue.all_tracks
        self.last_red = red_by_id
        return FrameResult(bool(reported), reported, blue.all_tracks, siren)

    def _filter(self, frame: np.ndarray, reported: list[VehicleResult], tracks: list[VehicleResult],
                boxes: Sequence[Box]) -> list[VehicleResult]:
        """The false-alarm filters, in order, over the alerts of this frame."""
        if self.cc.hold_needs_light:
            # alert_hold_s bridges short gaps between flashes, but only while a light is still
            # seen on the vehicle: a reflection that faded must not stay flagged for a second.
            reported = [v for v in reported if v.source or v.lightbar_box is not None]
        reported = self._drop_lit_neighbours(reported)
        reported = self._resolve_nested(reported, tracks)
        reported = self._drop_borrowed_lightbars(reported)
        reported = self._drop_reflections(reported, tracks)
        reported = self._suppress_next_to_dominant(reported)
        reported = self._drop_spill_from_unseen_source(frame, reported, boxes)
        reported = self._probe_neighbours(reported)
        if self.cc.probe_veto > 0:  # trained probe vetoes vehicles it is sure are not emergency
            reported = [v for v in reported
                        if self.p_probe.get(v.track_id) is None or self.p_probe[v.track_id] >= self.cc.probe_veto]
        return reported

    def _probe_neighbours(self, reported: list[VehicleResult]) -> list[VehicleResult]:
        """Second opinion for alerts that sit side by side (classifier.neighbour_probe): the
        trained probe tells the emergency vehicle from the car next to it better than the
        prompts. An alert touching another one loses its box when the probe rates it below
        neighbour_probe_max and below that neighbour. The frame keeps its alert (the neighbour
        stays), so time-to-alert and frames without any alert don't change."""
        if not self.cc.neighbour_probe or len(reported) < 2:
            return reported
        pp = {v.track_id: self.p_probe.get(v.track_id) for v in reported}
        drop = set()
        for a in reported:
            pa = pp[a.track_id]
            if pa is None or pa >= self.cc.neighbour_probe_max:
                continue
            if any(b is not a and pp[b.track_id] is not None and pp[b.track_id] > pa
                   and (self.cc.neighbour_probe_any or self._touching(a.box, b.box)) for b in reported):
                drop.add(a.track_id)
        return [v for v in reported if v.track_id not in drop]

    def _touching(self, a: Box, b: Box) -> bool:
        """Boxes overlap or lie within dominant_gap x the wider box's width."""
        m = self.cc.dominant_gap * max(b[2] - b[0], a[2] - a[0])
        return a[0] < b[2] + m and a[2] > b[0] - m and a[1] < b[3] + m and a[3] > b[1] - m

    def _drop_lit_neighbours(self, reported: list[VehicleResult]) -> list[VehicleResult]:
        """An emergency vehicle's lights spill onto the cars around it. When a vehicle rated
        'high' is reported, drop reported non-high vehicles within neighbour_gap x its width."""
        gap = self.cc.neighbour_gap
        highs = [v for v in reported if tier(self.p_emergency(v.track_id), self.cc) == "high"]
        if gap <= 0 or not highs:
            return reported

        def near(a: Box, b: Box) -> bool:
            m = gap * (b[2] - b[0])
            return a[0] < b[2] + m and a[2] > b[0] - m and a[1] < b[3] + m and a[3] > b[1] - m

        return [v for v in reported if v in highs or not any(near(v.box, h.box) for h in highs)]

    def _p(self, v: VehicleResult) -> float:
        p = self.p_emergency(v.track_id)
        return -1.0 if p is None else p

    def _resolve_nested(self, reported: list[VehicleResult],
                        tracks: list[VehicleResult]) -> list[VehicleResult]:
        """Boxes nested in another box: a partial duplicate of the same vehicle (a wheel, the
        roof) or a vehicle seen behind the outer one. Report one box per vehicle:
        - the outer box instead, when it is not reported but CLIP is clearly surer of it
          (the light bar went to the smaller roof box);
        - of two reported nested boxes, the one with the higher p, the inner one on a tie
          (a car in front whose box holds the emergency vehicle behind it)."""
        frac = self.cc.nest_contain
        if frac <= 0 or not reported:
            return reported
        rep_ids = {v.track_id for v in reported}
        out: list[VehicleResult] = []
        for v in reported:
            outer = [u for u in tracks if u.track_id not in rep_ids and _area(u.box) > _area(v.box)
                     and _inside(v.box, u.box) >= frac and tier(self.p_emergency(u.track_id), self.cc) == "high"
                     and self._p(u) >= self._p(v) + self.cc.nest_swap_margin]
            if outer:
                u = max(outer, key=self._p)
                rep_ids.add(u.track_id)
                v = replace(v, track_id=u.track_id, box=u.box)
            out.append(v)
        out = list({v.track_id: v for v in out}.values())
        drop: set[int] = set()
        for a in out:
            for b in out:
                if a is b or _area(a.box) > _area(b.box) or _inside(a.box, b.box) < frac or (
                        _area(a.box) == _area(b.box) and a.track_id > b.track_id):
                    continue
                # a (smaller) nested in b
                pa, pb = self._p(a), self._p(b)
                drop.add(b.track_id if pa >= pb - self.cc.nest_tie else a.track_id)
        return [v for v in out if v.track_id not in drop]

    def _drop_borrowed_lightbars(self, reported: list[VehicleResult]) -> list[VehicleResult]:
        """A light bar lying mostly inside another alerted vehicle's box is that vehicle's.
        If two alerts each hold the other's light bar, keep the higher p."""
        frac = self.cc.lightbar_owner_frac
        if frac <= 0 or len(reported) < 2:
            return reported

        def borrows(a: VehicleResult, b: VehicleResult) -> bool:
            return a.lightbar_box is not None and _inside(a.lightbar_box, b.box) >= frac

        drop = set()
        for a in reported:
            for b in reported:
                if a is b or not borrows(a, b):
                    continue
                if borrows(b, a) and self._p(a) >= self._p(b):
                    continue
                drop.add(a.track_id)
        return [v for v in reported if v.track_id not in drop]

    def _drop_spill_from_unseen_source(self, frame: np.ndarray, reported: list[VehicleResult],
                                       boxes: Sequence[Box]) -> list[VehicleResult]:
        """The emergency vehicle may have no box at all (hidden behind a car, only its lights
        show). Its light then flashes on the cars next to it, and nothing else can tell. Check
        the strip around each alert's roof band: if, outside every vehicle box, it holds more
        than spill_ratio x the blue lit on the vehicle itself, the vehicle only catches light
        from a source the detector can't see. Remembered for spill_hold_s (the source blinks)."""
        k = self.cc.spill_ratio
        if k <= 0 or not reported:
            return reported
        h_img, w_img = frame.shape[:2]
        hold = int(round(self.cc.spill_hold_s * self.fps))
        keep = []
        for v in reported:
            band = roof_band(v.box, frame.shape, self.cfg.flash)
            # CLIP sure it is one: its own lights may stick out of a partial box (fire trucks)
            if band is None or self._p(v) >= self.cc.spill_exempt_p:
                keep.append(v)
                continue
            bw = v.box[2] - v.box[0]
            m = int(round(self.cc.spill_gap * bw))
            x0, y0 = max(0, band[0] - m), band[1]
            x1 = min(w_img, band[2] + m)
            y1 = min(h_img, v.box[1] + int(round(0.5 * (v.box[3] - v.box[1]))))
            if x1 - x0 < 2 or y1 - y0 < 2:
                keep.append(v)
                continue
            lit = emergency_color_mask(frame[y0:y1, x0:x1], self.blue_cfg) > 0
            own = np.zeros_like(lit)
            bx0, by0, bx1, by1 = (max(x0, v.box[0]) - x0, 0, min(x1, v.box[2]) - x0, y1 - y0)
            own[by0:by1, bx0:bx1] = True
            outside = lit & ~own
            for b in boxes:  # light inside another vehicle's box has an owner
                ox0, oy0 = max(0, b[0] - x0), max(0, b[1] - y0)
                ox1, oy1 = min(x1 - x0, b[2] - x0), min(y1 - y0, b[3] - y0)
                if ox0 < ox1 and oy0 < oy1:
                    outside[oy0:oy1, ox0:ox1] = False
            if outside.sum() > k * max(1, int((lit & own).sum())):
                self.spill_frame[v.track_id] = self.frame_idx
            last = self.spill_frame.get(v.track_id)
            if last is not None and self.frame_idx - last <= hold:
                continue
            keep.append(v)
        return keep

    def _suppress_next_to_dominant(self, reported: list[VehicleResult]) -> list[VehicleResult]:
        """A vehicle right next to an emergency vehicle catches its lights on its paint, and
        those reflections look like lamps (clipped white, flashing). Soft rule: an alert
        touching (within dominant_gap x width) one with a higher p loses dominant_penalty
        of its p and must still be 'high' to stay. A second real emergency vehicle, which
        CLIP rates high too, keeps its alert; a van or car next to the police car doesn't."""
        gap, pen = self.cc.dominant_gap, self.cc.dominant_penalty
        if pen <= 0 or len(reported) < 2:
            return reported

        def touching(a: Box, b: Box) -> bool:
            m = gap * max(b[2] - b[0], a[2] - a[0])
            return a[0] < b[2] + m and a[2] > b[0] - m and a[1] < b[3] + m and a[3] > b[1] - m

        keep = []
        for a in reported:
            pa = self._p(a)
            dominated = any(b is not a and self._p(b) > pa and touching(a.box, b.box) for b in reported)
            if dominated and pa - pen < self.cc.high:
                continue
            keep.append(a)
        return keep

    def _series(self, v: VehicleResult) -> np.ndarray | None:
        """The light series behind v's flashing verdict (roof-band colour or whole-box bright)."""
        h = self.blue_state.tracks.get(v.track_id)
        if h is None:
            return None
        s = h.scores if ("blue" in v.source or not v.source) else h.bright
        return np.asarray(s, np.float32) if len(s) else None

    def _drop_reflections(self, reported: list[VehicleResult],
                          tracks: list[VehicleResult]) -> list[VehicleResult]:
        """An emergency vehicle's lights reflect off the cars around it, so their 'lights'
        flash in step with it, only weaker. Drop an alert whose series correlates with a
        flashing neighbour's at >= reflection_sync_corr while swinging less than
        reflection_max_ratio x as much (unless CLIP is clearly surer of it)."""
        corr_min, ratio = self.cc.reflection_sync_corr, self.cc.reflection_max_ratio
        if corr_min <= 0 or not reported:
            return reported
        flashing = [u for u in tracks if u.active]
        drop: set[int] = set()
        for a in reported:
            sa = self._series(a)
            if sa is None or len(sa) < 3 or sa.std() < 1e-6:
                continue
            for b in flashing:
                if b.track_id == a.track_id:
                    continue
                sb = self._series(b)
                if sb is None:
                    continue
                n = min(len(sa), len(sb))
                if n < 3 or sb[-n:].std() < 1e-6:
                    continue
                xa, xb = sa[-n:], sb[-n:]
                swing_a, swing_b = float(np.ptp(xa)), float(np.ptp(xb))
                if (swing_a < ratio * swing_b and float(np.corrcoef(xa, xb)[0, 1]) >= corr_min
                        and self._p(a) < self._p(b) + self.cc.nest_swap_margin):
                    drop.add(a.track_id)
                    break
        return [v for v in reported if v.track_id not in drop]

    def _classify_suspects(
        self, frame: np.ndarray, tracks: list[VehicleResult], red_by_id: dict[int, VehicleResult]
    ) -> None:
        min_swing = self.cc.suspect_swing_frac * self.cfg.flash.min_swing
        todo: list[VehicleResult] = []
        for v in tracks:
            r = red_by_id.get(v.track_id)
            swing = max(v.verdict.swing, r.verdict.swing if r is not None else 0.0)
            if swing < min_swing and not v.active and not (r is not None and r.active):
                continue
            last = self.last_cls.get(v.track_id)
            if last is not None and self.frame_idx - last < self.cc.interval_frames:
                continue
            todo.append(v)
        use_async = self.cc.async_clip and hasattr(self.clf, "submit")
        if use_async and self._job is not None:
            # Results of the CLIP run started on an earlier frame (NPU/GPU worked meanwhile)
            tids, job = self._job
            if not self.clf.ready(job):
                return  # still running: don't queue more, look again next frame
            self._job = None
            self._store(tids, self.clf.collect(job), getattr(self.clf, "last_probe", None))
        if not todo:
            return
        for v in todo:
            self.last_cls[v.track_id] = self.frame_idx
        if use_async:
            self._job = ([v.track_id for v in todo], self.clf.submit(frame, [v.box for v in todo]))
        else:
            ps = self.clf(frame, [v.box for v in todo])
            self._store([v.track_id for v in todo], ps, getattr(self.clf, "last_probe", None))

    def _store(self, tids: list[int], ps: list[float | None],
               probe: list[float | None] | None = None) -> None:
        for tid, q in zip(tids, probe or []):  # probe p, smoothed like p (neighbour_probe)
            if q is not None:
                old = self.p_probe.get(tid)
                self.p_probe[tid] = q if old is None else self.cc.ema * q + (1 - self.cc.ema) * old
        for tid, p in zip(tids, ps):
            if p is None:
                continue
            old = self.p.get(tid)
            self.p[tid] = p if old is None else self.cc.ema * p + (1 - self.cc.ema) * old
            self.reads[tid] = self.reads.get(tid, 0) + 1

    def p_emergency(self, track_id: int) -> float | None:
        """Smoothed CLIP score of the track, or None if not classified yet."""
        p = self.p.get(track_id)
        q = self.p_probe.get(track_id)
        if p is not None and q is not None and self.cc.probe_blend > 0:
            # trained probe mixed into the zero-shot score (classifier.probe_blend = its weight)
            p = (1 - self.cc.probe_blend) * p + self.cc.probe_blend * q
        if p is not None and self.cc.min_reads_high > 1 and self.reads.get(track_id, 0) < self.cc.min_reads_high:
            p = min(p, self.cc.high - 1e-3)  # one read is not enough for 'high' (one-off spikes)
        return p
