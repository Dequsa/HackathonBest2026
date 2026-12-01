"""Put the OCR models (RapidOCR v3.10.0 PP-OCR ONNX, run by OpenVINO) into ocr.model_dir.

    uv run python scripts/fetch_ocr_models.py [--config config.yaml]

Run once with internet (e.g. before going offline on the presentation laptop). Each file is
checked against its pinned SHA-256. If the rapidocr package already has a matching copy (it
downloaded one earlier), that copy is used instead of the network. At run time the pipeline
only reads these local files.
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.classify.ocr import MODEL_FILES, model_paths  # noqa: E402
from src.config import load_config  # noqa: E402


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def package_copy(name: str) -> Path | None:
    try:
        import rapidocr
    except ImportError:
        return None
    p = Path(rapidocr.__file__).parent / "models" / name
    return p if p.is_file() else None


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", type=Path, default=Path("config.yaml"))
    a = p.parse_args()
    paths = model_paths(load_config(a.config).ocr.model_dir)
    for stage, (url, digest) in MODEL_FILES.items():
        dest = paths[stage]
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.is_file() and sha256(dest) == digest:
            print(f"ok      {dest}")
            continue
        src = package_copy(dest.name)
        if src is not None and sha256(src) == digest:
            shutil.copyfile(src, dest)
            print(f"copied  {dest}  (from the rapidocr package cache)")
            continue
        tmp = dest.with_suffix(".download")
        print(f"fetch   {url}")
        req = urllib.request.Request(url, headers={"User-Agent": "fetch-ocr-models/0.1"})
        with urllib.request.urlopen(req, timeout=120) as r, tmp.open("wb") as f:
            shutil.copyfileobj(r, f)
        if sha256(tmp) != digest:
            tmp.unlink()
            print(f"SHA-256 mismatch for {url}", file=sys.stderr)
            return 1
        tmp.replace(dest)
        print(f"saved   {dest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
