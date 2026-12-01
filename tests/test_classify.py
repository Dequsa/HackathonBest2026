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


def test_square_crop_keeps_neighbours_out() -> None:
    frame = np.full((100, 300, 3), 200, np.uint8)
    frame[:, 200:] = 0  # a neighbouring vehicle to the right of a wide, low car
    crop = square_crop(frame, (100, 40, 190, 70), pad=0.0)  # 90 x 30 box
    assert crop.shape == (90, 90, 3)
    assert (crop[30:60] == 200).all()  # the car itself, centred
    assert (crop[:30] == 114).all() and (crop[60:] == 114).all()  # grey letterbox, not image
    assert not (crop == 0).any()  # nothing of the neighbour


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
