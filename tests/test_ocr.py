from __future__ import annotations

import cv2
import numpy as np
import pytest

from src.classify.ocr import match_keyword, normalize
from src.config import OcrConfig, load_config

KW = load_config().ocr.keywords


def test_normalize_strips_accents_and_fixes_digits() -> None:
    assert normalize("Straż Pożarna") == "STRAZPOZARNA"
    assert normalize("P0LICE 5") == "POLICES"
    assert normalize("Łódź") == "LODZ"


@pytest.mark.parametrize(
    ("lines", "expected"),
    [
        (["POLICJA"], "POLICJA"),
        (["P0LICE"], "POLICE"),            # OCR digit slip
        (["P0L1CE"], "POLICE"),
        (["POLIGE"], "POLICE"),            # one wrong letter
        (["AMBULANGE"], "AMBULANCE"),
        (["Państwowa Straż Pożarna"], "POZARNA"),  # both STRAZ and POZARNA match; longest wins
        (["STRAŻ"], "STRAZ"),
        (["NYPD", "POLICE DEPT"], "POLICE"),
        (["FIRE DEPT 12"], "FIRE DEPT"),
        (["cero", "emisiones", "MADRID", "EMT"], None),
        (["DHL EXPRESS"], None),
        ([], None),
    ],
)
def test_match_keyword(lines: list[str], expected: str | None) -> None:
    assert match_keyword(lines, KW) == expected


def test_reader_reads_rendered_word_and_mirrored_word() -> None:
    pytest.importorskip("rapidocr")
    from src.classify.ocr import TextReader, model_paths

    cfg = OcrConfig(enabled=True, keywords=KW)
    if not all(p.is_file() for p in model_paths(cfg.model_dir).values()):
        pytest.skip("OCR models not fetched: uv run python scripts/fetch_ocr_models.py")
    reader = TextReader(cfg)
    frame = np.full((400, 800, 3), 220, np.uint8)
    cv2.putText(frame, "POLICJA", (120, 230), cv2.FONT_HERSHEY_DUPLEX, 3, (180, 60, 0), 6)
    assert reader(frame, (50, 100, 750, 330)) == "POLICJA"

    bonnet = np.full((400, 800, 3), 220, np.uint8)
    cv2.putText(bonnet, "AMBULANCE", (60, 230), cv2.FONT_HERSHEY_DUPLEX, 2.6, (0, 0, 200), 5)
    assert reader(np.ascontiguousarray(bonnet[:, ::-1]), (20, 100, 780, 330)) == "AMBULANCE"

    assert reader(frame, (50, 100, 100, 150)) is None  # box under min_box_px: skipped
