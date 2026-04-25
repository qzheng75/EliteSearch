"""CLI entry point for the memory-ICL SUN agent (CHGNet + EHullCalculator)."""
from __future__ import annotations

import logging
import sys
from pathlib import Path

from dotenv import load_dotenv

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from sun_eval.llm_gen_memory import main, parse_args  # noqa: E402

if __name__ == "__main__":
    load_dotenv()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    main(parse_args())
