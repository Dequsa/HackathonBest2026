from __future__ import annotations

import numpy as np

from src.classify.clip import emergency_probability, preprocess, square_crop
from src.config import load_config


def test_square_crop_is_square_and_centred() -> None:
    frame = np.zeros((100, 200, 3), np.uint8)
    frame[40:60, 90:110] = 255  # white square in the middle
    crop = square_crop(frame, (90, 40, 110, 60), pad=0.0)
    assert crop.shape == (20, 20, 3)
    assert (crop == 255).all()


def test_square_crop_pads_outside_frame_with_black() -> None:
    frame = np.full((50, 50, 3), 200, np.uint8)
    crop = square_crop(frame, (0, 0, 40, 20), pad=0.25)  # side 60, centred at (20, 10)
    assert crop.shape == (60, 60, 3)
    assert (crop[0, 0] == 0).all()  # top-left lies outside the frame
    assert (crop[30, 30] == 200).all()  # centre is inside


def test_preprocess_shape_and_normalisation() -> None:
    mean = np.array([0.5, 0.5, 0.5], np.float32)
    std = np.array([0.5, 0.5, 0.5], np.float32)
    x = preprocess(np.full((37, 37, 3), 255, np.uint8), 224, mean, std)
    assert x.shape == (1, 3, 224, 224)
    assert np.allclose(x, 1.0)


def test_emergency_probability_sums_emergency_prompts() -> None:
    text = np.eye(4, dtype=np.float32)  # prompts 0, 1 emergency; 2, 3 other
    is_em = np.array([True, True, False, False])
    img = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [1, 1, 1, 1]], np.float32)
    p = emergency_probability(img, text, is_em, logit_scale=100.0)
    assert p[0] > 0.99
    assert p[1] < 0.01
    assert abs(p[2] - 0.5) < 1e-6
    assert ((p >= 0) & (p <= 1)).all()


def test_config_has_classifier_prompts() -> None:
    cfg = load_config().classifier
    assert cfg.emergency_prompts and cfg.other_prompts
    assert not set(cfg.emergency_prompts) & set(cfg.other_prompts)
