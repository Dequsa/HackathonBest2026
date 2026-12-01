#!/usr/bin/env bash
# Porównanie dwóch wersji projektu (macOS / Linux). Z folderu repo:
#   ./tools/porownaj/porownaj.sh origin/main origin/fix/no-floating-boxes
#   ./tools/porownaj/porownaj.sh --help
set -euo pipefail
cd "$(dirname "$0")/../.."   # repo root: uv finds pyproject.toml, clips/ and models/ here
export PYTHONIOENCODING=utf-8
exec uv run --with imageio-ffmpeg python -X utf8 tools/porownaj/porownaj.py "$@"
