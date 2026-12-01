"""Convenience entry point: `python main.py clips/input.mp4` runs the dev runner."""

from src.runners.dev import main

if __name__ == "__main__":
    raise SystemExit(main())
