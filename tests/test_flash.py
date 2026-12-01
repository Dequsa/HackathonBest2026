"""Synthetic-frame tests for the pure flash logic."""

from __future__ import annotations

import numpy as np
import pytest

from src.config import FlashConfig
from src.flash import FlashState, analyze_frame
from src.flash.temporal import count_transitions

FPS = 30.0
W, H = 640, 360
CAR = (200, 150, 440, 300)  # x0, y0, x1, y1
BLUE = (255, 60, 0)  # BGR, saturated bright blue
DIM = (90, 60, 50)


def shifted(box: tuple[int, int, int, int], dx: int) -> tuple[int, int, int, int]:
    return box[0] + dx, box[1], box[2] + dx, box[3]


def make_frame(lit: bool, side: str = "both", dx: int = 0) -> np.ndarray:
    frame = np.full((H, W, 3), 40, np.uint8)
    x0, y0, x1, _ = shifted(CAR, dx)
    frame[y0:, x0:x1] = (70, 70, 70)  # car body
    left, right = (x0 + 30, y0 + 5, x0 + 110, y0 + 20), (x1 - 110, y0 + 5, x1 - 30, y0 + 20)
    for name, (a, b, c, d) in (("left", left), ("right", right)):
        on = lit and side in ("both", name)
        frame[b:d, a:c] = BLUE if on else DIM
    return frame


def run(frames: list[np.ndarray], cfg: FlashConfig) -> list:
    state = FlashState()
    return [analyze_frame(f, [CAR], [1], state, FPS, cfg) for f in frames]


def blink(hz: float, seconds: float, alternate: bool = False) -> list[np.ndarray]:
    period = FPS / hz
    out = []
    for i in range(int(seconds * FPS)):
        phase_on = (i % period) < period / 2
        if alternate:
            out.append(make_frame(True, "left" if phase_on else "right"))
        else:
            out.append(make_frame(phase_on))
    return out


@pytest.fixture
def cfg() -> FlashConfig:
    return FlashConfig()


def test_blinking_blue_is_detected(cfg: FlashConfig) -> None:
    results = run(blink(hz=3, seconds=2), cfg)
    assert results[-1].emergency_active
    v = results[-1].vehicles[0]
    assert 0.0 <= v.confidence <= 1.0
    assert v.lightbar_box is not None
    lx0, ly0, lx1, ly1 = v.lightbar_box
    assert CAR[0] <= lx0 < lx1 <= CAR[2] and ly0 < ly1


def test_alert_within_one_second(cfg: FlashConfig) -> None:
    results = run(blink(hz=3, seconds=2), cfg)
    first = next(i for i, r in enumerate(results) if r.emergency_active)
    assert first <= FPS


def test_alternating_left_right_is_detected(cfg: FlashConfig) -> None:
    results = run(blink(hz=3, seconds=2, alternate=True), cfg)
    assert results[-1].emergency_active
    assert results[-1].vehicles[0].verdict.lr_corr < 0


def test_steady_blue_is_ignored(cfg: FlashConfig) -> None:
    results = run([make_frame(True)] * 60, cfg)
    assert not any(r.emergency_active for r in results)


def test_no_lights_is_ignored(cfg: FlashConfig) -> None:
    results = run([make_frame(False)] * 60, cfg)
    assert not any(r.emergency_active for r in results)
    assert all(r.vehicles == [] for r in results)


def test_too_fast_flicker_is_ignored(cfg: FlashConfig) -> None:
    results = run(blink(hz=15, seconds=2), cfg)
    assert not results[-1].emergency_active


def test_alert_holds_through_short_gap_then_clears(cfg: FlashConfig) -> None:
    gap_short = int(0.5 * cfg.alert_hold_s * FPS)
    gap_long = int(2 * cfg.alert_hold_s * FPS)
    results = run(blink(hz=3, seconds=2) + [make_frame(False)] * gap_long, cfg)
    flash_end = int(2 * FPS)
    assert results[flash_end - 1].emergency_active
    assert results[flash_end + gap_short].emergency_active  # held, no flicker
    assert not results[-1].emergency_active  # cleared after the hold
    assert results[-1].vehicles == []


def test_alert_never_flickers_during_steady_flashing(cfg: FlashConfig) -> None:
    results = run(blink(hz=3, seconds=4), cfg)
    first = next(i for i, r in enumerate(results) if r.emergency_active)
    assert all(r.emergency_active for r in results[first:])


def test_lightbar_follows_moving_vehicle(cfg: FlashConfig) -> None:
    state = FlashState()
    frames = blink(hz=3, seconds=2)
    for f in frames:
        analyze_frame(f, [CAR], [1], state, FPS, cfg)
    dx = 150  # vehicle box moves right; lights still on
    moved = shifted(CAR, dx)
    r = analyze_frame(make_frame(True, dx=dx), [moved], [1], state, FPS, cfg)
    lb = r.vehicles[0].lightbar_box
    assert lb is not None
    assert moved[0] <= lb[0] < lb[2] <= moved[2]


def test_lightbar_expires_while_alert_is_held(cfg: FlashConfig) -> None:
    gap = int((cfg.lightbar_hold_s + cfg.alert_hold_s) / 2 * FPS)  # between the two holds
    results = run(blink(hz=3, seconds=2) + [make_frame(False)] * gap, cfg)
    assert results[-1].emergency_active
    assert results[-1].vehicles[0].lightbar_box is None


PALE_BLUE = (245, 205, 180)  # BGR: daylight LED washed out to bluish white (saturation ~68 < sat_min)


def thin_bar_frame(lit: bool) -> np.ndarray:
    """A 3-px-tall light bar along the roof, like a distant car in 360p video."""
    frame = np.full((H, W, 3), 40, np.uint8)
    x0, y0, x1, _ = CAR
    frame[y0:, x0:x1] = (70, 70, 70)
    frame[y0 + 2 : y0 + 5, x0 + 60 : x1 - 60] = PALE_BLUE if lit else (150, 150, 150)
    return frame


def test_washed_out_thin_lightbar_is_detected(cfg: FlashConfig) -> None:
    period = FPS / 4  # 4 Hz
    frames = [thin_bar_frame((i % period) < period / 2) for i in range(int(2 * FPS))]
    assert run(frames, cfg)[-1].emergency_active


def test_static_pale_blue_is_ignored(cfg: FlashConfig) -> None:
    frames = [thin_bar_frame(True)] * int(2 * FPS)  # e.g. sky or a light-blue car roof
    assert not any(r.emergency_active for r in run(frames, cfg))


def test_ignore_region_suppresses_lights_inside_it(cfg: FlashConfig) -> None:
    from dataclasses import replace

    x0, y0, x1, y1 = CAR
    roof = (x0 / W, (y0 - 30) / H, x1 / W, (y0 + 30) / H)  # covers both light bars
    results = run(blink(hz=3, seconds=2), replace(cfg, ignore_regions=(roof,)))
    assert not any(r.emergency_active for r in results)


NEAR = (250, 130, 470, 330)  # nearer vehicle: box reaches lower in the frame
FAR = (300, 103, 420, 200)   # vehicle behind it, roof just above NEAR's roof line


def two_vehicle_frames(light_rows: tuple[int, int]) -> list[np.ndarray]:
    """Blinking blue lights across x 310-410 at the given rows, both vehicles drawn."""
    frames, period = [], FPS / 3
    for i in range(int(2 * FPS)):
        f = np.full((H, W, 3), 40, np.uint8)
        f[FAR[1] : FAR[3], FAR[0] : FAR[2]] = (60, 60, 60)
        f[NEAR[1] : NEAR[3], NEAR[0] : NEAR[2]] = (80, 80, 80)
        f[light_rows[0] : light_rows[1], 310:410] = BLUE if (i % period) < period / 2 else DIM
        frames.append(f)
    return frames


def flagged(frames: list[np.ndarray], cfg: FlashConfig) -> set[int]:
    state = FlashState()
    for f in frames:
        r = analyze_frame(f, [NEAR, FAR], [1, 2], state, FPS, cfg)
    return {v.track_id for v in r.vehicles}


def test_lights_behind_a_nearer_vehicle_go_to_the_vehicle_behind(cfg: FlashConfig) -> None:
    from dataclasses import replace

    frames = two_vehicle_frames((106, 114))  # on FAR's roof, above NEAR's roof line
    assert flagged(frames, cfg) == {2}
    assert 1 in flagged(frames, replace(cfg, exclusive_ownership=False))  # the bug this fixes


def test_lights_on_the_nearer_vehicle_stay_with_it(cfg: FlashConfig) -> None:
    from dataclasses import replace

    frames = two_vehicle_frames((134, 142))  # on NEAR's roof, also inside FAR's box
    cfg = replace(cfg, roof_band_frac=0.35)  # a band deep enough for FAR's to reach these rows
    assert flagged(frames, cfg) == {1}
    assert 2 in flagged(frames, replace(cfg, exclusive_ownership=False))


WHITE = (255, 255, 255)
AMBER = (0, 170, 255)  # BGR: indicator/hazard orange (hue ~20)


def grille_frames(core: tuple[int, int, int], halo: bool, static_blue: bool = False) -> list[np.ndarray]:
    """Two lights low on the vehicle (grille, outside the roof band) blinking at 4 Hz."""
    frames, period = [], FPS / 4
    x0, y0, x1, _ = CAR
    for i in range(int(2 * FPS)):
        f = np.full((H, W, 3), 40, np.uint8)
        f[y0:, x0:x1] = (70, 70, 70)
        if static_blue:
            f[y0 + 60 : y0 + 70, x0 + 100 : x0 + 140] = BLUE  # e.g. a blue livery patch, never changes
        on = (i % period) < period / 2
        for lx in (x0 + 40, x1 - 60):
            ly = y0 + 100
            if on and halo:
                f[ly - 4 : ly + 14, lx - 4 : lx + 24] = BLUE
            f[ly : ly + 10, lx : lx + 20] = core if on else (60, 60, 60)
        frames.append(f)
    return frames


def test_blown_out_grille_lights_with_blue_halo_are_detected(cfg: FlashConfig) -> None:
    from dataclasses import replace

    last = run(grille_frames(WHITE, halo=True), replace(cfg, bright_region="box"))[-1]
    assert last.emergency_active
    assert "bright" in last.vehicles[0].source


def test_white_flashing_without_any_blue_is_ignored(cfg: FlashConfig) -> None:
    results = run(grille_frames(WHITE, halo=False), cfg)
    assert not any(r.emergency_active for r in results)  # e.g. a headlight flash


def test_amber_flashing_is_ignored_even_with_blue_on_the_car(cfg: FlashConfig) -> None:
    results = run(grille_frames(AMBER, halo=False, static_blue=True), cfg)
    assert not any(r.emergency_active for r in results)  # hazards / indicators


def test_whole_body_brightness_changes_are_ignored(cfg: FlashConfig) -> None:
    """Auto-exposure or sunlight on white/yellow paint changes a large area, not a small light."""
    frames, period = [], FPS / 4
    x0, y0, x1, y1 = CAR
    for i in range(int(2 * FPS)):
        f = np.full((H, W, 3), 40, np.uint8)
        f[y0:y1, x0:x1] = (255, 255, 255) if (i % period) < period / 2 else (200, 200, 200)
        f[y0 + 60 : y0 + 70, x0 + 100 : x0 + 140] = BLUE  # static blue livery
        frames.append(f)
    assert not any(r.emergency_active for r in run(frames, cfg))


def test_bright_check_is_skipped_in_daylight(cfg: FlashConfig) -> None:
    """In bright scenes the bright check caught reflections, so only the colour checks run."""
    frames = grille_frames(WHITE, halo=True)
    for f in frames:
        f[f == 40] = 160  # daylight background (scene brightness well above the gate)
    results = run(frames, cfg)
    assert all(v.bright_verdict is None for r in results for v in r.all_tracks)
    assert not results[-1].emergency_active  # grille lights: outside the roof band, no bright check


def test_default_bright_region_ignores_lights_low_on_the_vehicle(cfg: FlashConfig) -> None:
    results = run(grille_frames(WHITE, halo=True), cfg)  # headlight height: below the roof band
    assert not any(r.emergency_active for r in results)


def test_bright_check_can_be_switched_off(cfg: FlashConfig) -> None:
    from dataclasses import replace

    results = run(grille_frames(WHITE, halo=True), replace(cfg, bright_check=False, bright_region="box"))
    assert not results[-1].emergency_active  # grille lights are outside the roof band


def test_scene_brightness_ignores_letterbox_bars() -> None:
    from src.flash.color import scene_brightness

    day = np.full((360, 640, 3), 170, np.uint8)
    boxed = np.zeros((1280, 720, 3), np.uint8)  # portrait video, landscape picture in the middle
    boxed[440:840] = 170
    assert abs(scene_brightness(boxed) - scene_brightness(day)) < 5  # still daylight, not "dark"
    assert scene_brightness(np.zeros((360, 640, 3), np.uint8)) == 0.0


def test_pale_blue_reflection_is_not_a_light(cfg: FlashConfig) -> None:
    from src.flash.color import emergency_color_mask

    roi = np.full((40, 120, 3), (150, 150, 150), np.uint8)  # silver roof in daylight
    roi[5:30, 10:110] = (185, 150, 140)  # large pale-blue sky reflection in the rear window
    assert emergency_color_mask(roi, cfg).sum() == 0
    roi[14:17, 40:80] = (250, 210, 190)  # a thin pale-blue LED that stands out
    assert emergency_color_mask(roi, cfg)[14:17, 40:80].all()


def test_step_sharpness_square_vs_triangle() -> None:
    from src.flash.temporal import step_sharpness

    square = np.array([0, 0, 0, 1, 1, 1] * 5, np.float32)
    triangle = np.array([0, .2, .4, .6, .8, 1, .8, .6, .4, .2] * 3, np.float32)
    assert step_sharpness(square, 9) >= 0.9
    assert step_sharpness(triangle, 6) <= 0.4


def drifting_frames(hz: float = 2.0, seconds: float = 2.0, max_w: int = 200) -> list[np.ndarray]:
    """A blue patch on the roof whose width ramps up and down smoothly (triangle wave)."""
    x0, y0, _, _ = CAR
    period = FPS / hz
    frames = []
    for i in range(int(seconds * FPS)):
        t = (i % period) / period
        w = int(max_w * (1 - abs(2 * t - 1)))
        f = make_frame(False)
        f[y0 + 5 : y0 + 20, x0 + 20 : x0 + 20 + w] = BLUE
        frames.append(f)
    return frames


def test_sharpness_check_rejects_drifting_but_keeps_real_flashes(cfg: FlashConfig) -> None:
    from dataclasses import replace

    sharp_cfg = replace(cfg, min_step_sharpness=0.4)
    assert run(blink(hz=3, seconds=2), sharp_cfg)[-1].emergency_active
    frames = drifting_frames()
    assert any(r.emergency_active for r in run(frames, cfg))  # alerts with the check off
    assert not any(r.emergency_active for r in run(frames, sharp_cfg))


B_BOX = (445, 150, 635, 300)  # beside CAR, not overlapping


def pair_frames(b_in_phase: bool = True) -> list[np.ndarray]:
    """CAR with a large blue patch and B with a small one (about a quarter of the area)."""
    frames, period = [], FPS / 3
    for i in range(int(2 * FPS)):
        on = (i % period) < period / 2
        f = np.full((H, W, 3), 40, np.uint8)
        for (x0, y0, x1, y1), (px, pw, ph), lit in (
            (CAR, (CAR[0] + 40, 160, 16), on),
            (B_BOX, (B_BOX[0] + 55, 80, 8), on if b_in_phase else not on),
        ):
            f[y0:y1, x0:x1] = (70, 70, 70)
            f[y0 + 5 : y0 + 5 + ph, px : px + pw] = BLUE if lit else DIM
        frames.append(f)
    return frames


def run_pair(frames: list[np.ndarray], cfg: FlashConfig):
    state = FlashState()
    for f in frames:
        r = analyze_frame(f, [CAR, B_BOX], [1, 2], state, FPS, cfg)
    return r


def test_reflection_check_drops_weaker_synced_vehicle(cfg: FlashConfig) -> None:
    from dataclasses import replace

    frames = pair_frames()
    off = run_pair(frames, cfg)
    assert {v.track_id for v in off.vehicles} == {1, 2}
    on = run_pair(frames, replace(cfg, reflection_sync_corr=0.8))
    assert {v.track_id for v in on.vehicles} == {1}
    b = next(v for v in on.all_tracks if v.track_id == 2)
    assert b.note == "reflection of #1"


def test_reflection_check_keeps_antiphase_vehicle(cfg: FlashConfig) -> None:
    from dataclasses import replace

    r = run_pair(pair_frames(b_in_phase=False), replace(cfg, reflection_sync_corr=0.8))
    assert {v.track_id for v in r.vehicles} == {1, 2}
    assert all(v.note == "" for v in r.all_tracks)


def test_count_transitions() -> None:
    assert count_transitions([0, 1, 0, 1, 0], 0.6, 0.4) == 4
    assert count_transitions([0.5] * 10, 0.6, 0.4) == 0


JITTER = (4, 4, 4, 0, 0, -4, -4, -4, 0, 0)  # camera shake, 10-frame cycle = 3 Hz at 30 fps


def blue_paint_frame(dy: int) -> np.ndarray:
    """A car with a solid blue upper body, shifted vertically by dy (camera shake)."""
    frame = np.full((H, W, 3), 40, np.uint8)
    x0, y0, x1, y1 = CAR
    frame[y0 + dy : y1 + dy, x0:x1] = (70, 70, 70)  # car body
    frame[y0 + dy : y0 + 31 + dy, x0 + 10 : x1 - 10] = BLUE  # blue paint, never blinking
    return frame


def jittered_blue_car_frames() -> list[np.ndarray]:
    """A blue car that never blinks, while the image shakes by a few px at 3 Hz."""
    return [blue_paint_frame(JITTER[i % len(JITTER)]) for i in range(int(2 * FPS))]


def run_shaken(frames: list[np.ndarray], cfg: FlashConfig) -> list:
    """`run`, but the detector box lags the shake by one frame, so the band slides over the paint."""
    state = FlashState()
    out = []
    for i, f in enumerate(frames):
        dy = JITTER[(i - 1) % len(JITTER)]
        box = (CAR[0], CAR[1] + dy, CAR[2], CAR[3] + dy)
        out.append(analyze_frame(f, [box], [1], state, FPS, cfg))
    return out


def test_shaken_blue_car_is_falsely_flagged_by_default(cfg: FlashConfig) -> None:
    assert any(r.emergency_active for r in run_shaken(jittered_blue_car_frames(), cfg))


def test_jitter_pad_ignores_shaken_blue_car(cfg: FlashConfig) -> None:
    from dataclasses import replace

    results = run_shaken(jittered_blue_car_frames(), replace(cfg, jitter_pad_frac=0.1))
    assert not any(r.emergency_active for r in results)


def test_off_ratio_ignores_shaken_blue_car(cfg: FlashConfig) -> None:
    from dataclasses import replace

    results = run_shaken(jittered_blue_car_frames(), replace(cfg, max_off_ratio=0.5))
    assert not any(r.emergency_active for r in results)


@pytest.mark.parametrize("overrides", [
    {"jitter_pad_frac": 0.1},
    {"max_off_ratio": 0.5},
    {"jitter_pad_frac": 0.1, "max_off_ratio": 0.5},
])
def test_real_blink_survives_the_shake_checks(cfg: FlashConfig, overrides: dict) -> None:
    from dataclasses import replace

    assert run(blink(hz=3, seconds=2), replace(cfg, **overrides))[-1].emergency_active


def test_off_ratio_separates_strobe_from_steady_paint(cfg: FlashConfig) -> None:
    from dataclasses import replace

    from src.flash.temporal import decide, off_ratio

    strobe = np.array([0, 0, 1, 1] * 8, np.float32)  # goes fully dark between flashes
    paint = np.array([0.8, 0.8, 1, 1] * 8, np.float32)  # stays lit, only wobbles
    assert off_ratio(strobe) == pytest.approx(0.0)
    assert off_ratio(paint) == pytest.approx(0.8)

    gated = replace(cfg, max_off_ratio=0.5)
    assert decide(strobe, strobe, strobe, 5.0, gated).flashing
    vd = decide(paint, paint, paint, 5.0, gated)
    assert not vd.flashing and vd.confidence == 0.0
    assert vd.swing > 0 and vd.cycles > 0 and vd.off_ratio == pytest.approx(0.8)


# --- jitter_pad (shift-tolerant measurement) --------------------------------------


def frame_history(frame: np.ndarray, cfg: FlashConfig, boxes: tuple = (CAR,),
                  ids: tuple = (1,), tid: int = 1):
    """History of one track after a single analyze_frame call."""
    state = FlashState()
    analyze_frame(frame, list(boxes), list(ids), state, FPS, cfg)
    return state.tracks[tid]


def test_jitter_pad_score_is_flat_when_blue_paint_shifts(cfg: FlashConfig) -> None:
    from dataclasses import replace

    padded = replace(cfg, jitter_pad_frac=0.1)
    histories = [frame_history(blue_paint_frame(dy), padded) for dy in (0, 3, -3, 4, -4)]
    for name in ("scores", "left", "right"):
        values = [getattr(h, name)[-1] for h in histories]
        assert max(values) - min(values) == pytest.approx(0.0, abs=1e-9)


def test_unpadded_score_moves_with_the_same_shift(cfg: FlashConfig) -> None:
    values = [frame_history(blue_paint_frame(dy), cfg).scores[-1] for dy in (0, 3, -3, 4, -4)]
    assert max(values) - min(values) > cfg.min_swing  # the wobble the pad removes


def test_jitter_pad_score_is_lit_area_over_unpadded_band(cfg: FlashConfig) -> None:
    from dataclasses import replace

    from src.flash.color import roof_band

    history = frame_history(blue_paint_frame(0), replace(cfg, jitter_pad_frac=0.1))
    band = roof_band(CAR, (H, W, 3), cfg)
    assert band is not None
    band_area = (band[2] - band[0]) * (band[3] - band[1])
    # 220x31 px of blue paint, dilated by dilate_px on every side
    lit = (220 + 2 * cfg.dilate_px) * (31 + 2 * cfg.dilate_px)
    assert history.scores[-1] == pytest.approx(lit / band_area)


def test_jitter_pad_keeps_the_real_on_off_swing(cfg: FlashConfig) -> None:
    from dataclasses import replace

    padded = replace(cfg, jitter_pad_frac=0.1)
    on = frame_history(make_frame(True), padded).scores[-1]
    off = frame_history(make_frame(False), padded).scores[-1]
    assert off == pytest.approx(0.0)
    assert on - off > cfg.min_swing


def test_jitter_pad_measures_above_the_unpadded_band(cfg: FlashConfig) -> None:
    from dataclasses import replace

    frame = np.full((H, W, 3), 40, np.uint8)
    x0, y0, x1, y1 = CAR
    frame[y0:y1, x0:x1] = (70, 70, 70)
    frame[y0 - 34 : y0 - 24, x0 + 70 : x1 - 70] = BLUE  # only in the grown band
    assert frame_history(frame, cfg).scores[-1] == 0.0
    assert frame_history(frame, replace(cfg, jitter_pad_frac=0.1)).scores[-1] > 0.0


def test_jitter_pad_splits_left_right_at_the_band_centre(cfg: FlashConfig) -> None:
    from dataclasses import replace

    history = frame_history(make_frame(True, side="left"), replace(cfg, jitter_pad_frac=0.1))
    assert history.left[-1] > 0.0
    assert history.right[-1] == 0.0
    assert history.scores[-1] == pytest.approx(history.left[-1] / 2)  # equal-width halves


def test_jitter_pad_applies_ignore_regions(cfg: FlashConfig) -> None:
    from dataclasses import replace

    x0, y0, x1, y1 = CAR
    region = (x0 / W, (y0 - 40) / H, x1 / W, (y0 + 40) / H)  # band plus its padding
    padded = replace(cfg, jitter_pad_frac=0.1, ignore_regions=(region,))
    assert frame_history(blue_paint_frame(0), padded).scores[-1] == 0.0


def test_jitter_pad_applies_exclusive_ownership(cfg: FlashConfig) -> None:
    from dataclasses import replace

    own, other = (300, 103, 420, 200), (280, 40, 440, 120)  # other box is above own roof
    frame = np.full((H, W, 3), 40, np.uint8)
    frame[own[1] : own[3], own[0] : own[2]] = (70, 70, 70)
    frame[other[1] : other[3], other[0] : other[2]] = (70, 70, 70)
    frame[80:100, 300:420] = BLUE  # above own roof, inside the other vehicle's box
    padded = replace(cfg, jitter_pad_frac=0.1)
    loose = frame_history(frame, replace(padded, exclusive_ownership=False), (own, other), (1, 2))
    owned = frame_history(frame, padded, (own, other), (1, 2))
    assert loose.scores[-1] > 0.0  # the grown band sees it...
    assert owned.scores[-1] == 0.0  # ...but it belongs to the other vehicle


def test_jitter_pad_clips_to_the_frame(cfg: FlashConfig) -> None:
    from dataclasses import replace

    box = (0, 0, 80, 60)
    frame = np.full((H, W, 3), 40, np.uint8)
    frame[0:30, 0:80] = BLUE
    history = frame_history(frame, replace(cfg, jitter_pad_frac=0.1), boxes=(box,))
    assert history.scores[-1] > 0.0
    assert history.left[-1] > 0.0 and history.right[-1] > 0.0


def test_ownership_by_depth_gives_lights_of_car_behind_to_it() -> None:
    from src.flash.color import blank_other_vehicles

    front = (0, 100, 600, 500)      # big box of the car in front
    behind = (200, 110, 400, 200)   # car behind, seen in the upper part of the front box
    band = (0, 40, 600, 160)
    mask = np.full((band[3] - band[1], band[2] - band[0]), 255, np.uint8)
    blank_other_vehicles(mask, band, front, [behind], roof_frac=0.15)
    y = 112 - band[1]  # light bar row at the top of the car behind
    assert mask[y, 250] == 0 and mask[y, 100] == 255
    mask2 = np.full_like(mask, 255)
    blank_other_vehicles(mask2, band, front, [behind], roof_frac=0.0)  # old rule keeps it
    assert mask2[y, 250] == 255
