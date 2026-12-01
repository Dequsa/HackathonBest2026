"""Optional lettering check: read text on a vehicle crop and look for emergency-service words.

Engine: RapidOCR (PaddleOCR PP-OCR det + rec, ONNX) on OpenVINO. A match is extra positive
evidence for "emergency vehicle"; no match says nothing (text is often too small or blurred).
Matching is fuzzy and accent-free so OCR slips like "P0LICE" or "STRAŻ" -> "STRAZ" still count.

Models are local files in ocr.model_dir (scripts/fetch_ocr_models.py, pinned + SHA-256 checked);
nothing is downloaded at run time. The rec model carries its character list inside the ONNX file.
"""

from __future__ import annotations

import unicodedata
from collections.abc import Iterable, Sequence
from pathlib import Path

import cv2
import numpy as np

from src.config import OcrConfig
from src.flash.color import Box

_CONFUSIONS = str.maketrans({"0": "O", "1": "I", "5": "S"})

# RapidOCR v3.10.0 model files (Apache-2.0 PaddleOCR models converted to ONNX by RapidAI).
_BASE = "https://www.modelscope.cn/models/RapidAI/RapidOCR/resolve/v3.10.0/onnx"
MODEL_FILES: dict[str, tuple[str, str]] = {  # stage -> (url, sha256)
    "det": (f"{_BASE}/PP-OCRv6/det/PP-OCRv6_det_small.onnx",
            "090f04abcd9d9a7498bc4ebf677e4cb9bdce1fe4197ddb7e529f1ef44e1ff94f"),
    "rec": (f"{_BASE}/PP-OCRv6/rec/PP-OCRv6_rec_small.onnx",
            "6f327246b50388f3c176ae304bd95767ea6dc0c9ae92153ef8cbe210b3c14884"),
    # Unused (use_cls is off) but RapidOCR loads it at start, so it must be local too.
    "cls": (f"{_BASE}/PP-OCRv4/cls/ch_ppocr_mobile_v2.0_cls_mobile.onnx",
            "e47acedf663230f8863ff1ab0e64dd2d82b838fceb5957146dab185a89d6215c"),
}


def model_paths(model_dir: str | Path) -> dict[str, Path]:
    return {stage: Path(model_dir) / Path(url).name for stage, (url, _) in MODEL_FILES.items()}


def normalize(text: str) -> str:
    """Upper-case A-Z only: accents stripped (Ż -> Z), digit look-alikes fixed, rest dropped."""
    t = unicodedata.normalize("NFKD", text.upper().translate(_CONFUSIONS))
    t = t.replace("Ł", "L")  # NFKD does not decompose the Polish L-stroke
    return "".join(c for c in t if "A" <= c <= "Z")


def edit_distance(a: str, b: str) -> int:
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def allowed_errors(word_len: int) -> int:
    return 0 if word_len <= 4 else (1 if word_len <= 7 else 2)


def _best_distance(t: str, k: str, tol: int) -> int | None:
    """Smallest edit distance of k to any window of t (sizes len(k) +- tol), if <= tol."""
    best: int | None = None
    for size in range(max(1, len(k) - tol), len(k) + tol + 1):
        for i in range(0, len(t) - size + 1):
            d = edit_distance(t[i : i + size], k)
            if d <= tol and (best is None or d < best):
                best = d
    return best


def match_keyword(texts: Iterable[str], keywords: Sequence[str]) -> str | None:
    """Keyword found in any OCR line: exact matches first, then the closest fuzzy one, or None."""
    lines = [normalize(t) for t in texts]
    norm_kw = [(kw, normalize(kw)) for kw in keywords if normalize(kw)]
    exact = [kw for kw, k in norm_kw if any(k in t for t in lines)]
    if exact:
        return max(exact, key=lambda kw: len(normalize(kw)))
    best: tuple[int, int, str] | None = None  # (distance, -length, keyword)
    for kw, k in norm_kw:
        tol = allowed_errors(len(k))
        if tol == 0:
            continue
        for t in lines:
            d = _best_distance(t, k, tol)
            if d is not None and (best is None or (d, -len(k)) < best[:2]):
                best = (d, -len(k), kw)
    return best[2] if best else None


def vehicle_crop(frame: np.ndarray, box: Box, pad: float = 0.05) -> np.ndarray:
    x0, y0, x1, y1 = box
    px, py = int((x1 - x0) * pad), int((y1 - y0) * pad)
    h, w = frame.shape[:2]
    return frame[max(0, y0 - py) : min(h, y1 + py), max(0, x0 - px) : min(w, x1 + px)]


class TextReader:
    """Callable (frame, box) -> matched keyword or None."""

    def __init__(self, cfg: OcrConfig) -> None:
        try:
            from rapidocr import EngineType, RapidOCR
        except ImportError as e:  # pragma: no cover - depends on the optional extra
            raise RuntimeError("ocr.enabled needs the OCR extra: uv sync --extra ocr") from e
        self.cfg = cfg
        paths = model_paths(cfg.model_dir)
        missing = [str(p) for p in paths.values() if not p.is_file()]
        if missing:  # never fall back to RapidOCR's own download at run time
            raise RuntimeError(f"OCR models missing ({', '.join(missing)}): uv run python scripts/fetch_ocr_models.py")
        ov = EngineType.OPENVINO
        self.engine = RapidOCR(params={
            "Det.engine_type": ov, "Cls.engine_type": ov, "Rec.engine_type": ov,
            "Det.model_path": str(paths["det"]), "Rec.model_path": str(paths["rec"]),
            "Cls.model_path": str(paths["cls"]),
            "Global.use_cls": False, "Global.log_level": "error",
            "Det.limit_type": "max", "Det.limit_side_len": cfg.det_side_len,
        })
        # First call compiles the models (~0.5 s); do it now, not in the middle of an alert.
        warm = np.full((96, 320, 3), 255, np.uint8)
        cv2.putText(warm, "POLICE", (10, 70), cv2.FONT_HERSHEY_DUPLEX, 2, (0, 0, 0), 4)
        self.read(warm)

    def read(self, crop: np.ndarray) -> list[str]:
        r = self.engine(crop)
        return [t for t, s in zip(r.txts or (), r.scores or ()) if s >= self.cfg.min_text_score]

    def __call__(self, frame: np.ndarray, box: Box) -> str | None:
        if min(box[2] - box[0], box[3] - box[1]) < self.cfg.min_box_px:
            return None
        crop = np.ascontiguousarray(vehicle_crop(frame, box))
        hit = match_keyword(self.read(crop), self.cfg.keywords)
        if hit is None and self.cfg.try_mirrored:
            hit = match_keyword(self.read(np.ascontiguousarray(crop[:, ::-1])), self.cfg.keywords)
        return hit
