import cv2
import numpy as np

from src.config import TrackerConfig
from src.scenecut import SceneCut

H, W = 360, 640


def texture(seed: int) -> np.ndarray:
    """Wide canvas of blurred noise, so shifted crops are the same picture moved sideways."""
    rng = np.random.default_rng(seed)
    noise = rng.integers(0, 256, (H, W + 100, 3), dtype=np.uint8)
    return cv2.GaussianBlur(noise, (0, 0), 3)


def crop(tex: np.ndarray, dx: int = 0) -> np.ndarray:
    return np.ascontiguousarray(tex[:, dx:dx + W])


def enabled() -> SceneCut:
    return SceneCut(TrackerConfig(cut_max_response=0.1))


def test_off_by_default() -> None:
    sc = SceneCut(TrackerConfig())
    assert not sc.enabled
    a, b = texture(1), texture(2)
    assert not any(sc.step(crop(t)) for t in [a, a, b, b])


def test_small_shifts_are_not_cuts() -> None:
    sc = enabled()
    tex = texture(1)
    dx = 0
    for i in range(20):
        dx += 1 + i % 3  # 1-3 px per frame
        assert not sc.step(crop(tex, dx % 100))


def test_strobe_brightness_is_not_a_cut() -> None:
    sc = enabled()
    tex = crop(texture(1))
    for i in range(20):
        frame = (tex * (0.4 if i % 2 else 1.0)).astype(np.uint8)
        assert not sc.step(frame)


def test_cut_reported_exactly_on_first_new_frame() -> None:
    sc = enabled()
    a, b = texture(1), texture(2)
    flags = [sc.step(crop(a, i)) for i in range(10)]
    flags += [sc.step(crop(b, i)) for i in range(6)]
    assert flags[10] is True
    assert [i for i, f in enumerate(flags) if f] == [10]
