"""CLI entry point for SUN evaluation (CHGNet + EHullCalculator)."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from sun_eval.sun import main, parse_args  # noqa: E402

if __name__ == "__main__":
    main(parse_args())
