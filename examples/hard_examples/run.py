"""Ablation: hard-negative role in trajectory memory (1-shot CSP).

Three conditions with everything else fixed (top_k, structure_stage,
include_pre_relax_memory, batch_size, model, temperature, MLIP):

* ``no_negative``     — positives only (anchors), no negatives shown.
* ``paired_family``   — same-family hard negative ≥ ``min_gap`` above
                        the anchor (current production default).
* ``random_global``   — random higher-energy structure from anywhere in
                        the trajectory; family is ignored. Tests whether
                        the gain is from *structurally related* contrast
                        or merely from "see one bad example".

Prerequisite: an EliteSearch trajectory under ``--suite_dir``. Each
composition needs ``results_all_generated.csv`` and ``results_archive.csv``
(produced by ``scripts/run_eval_suite_elite.py``).

Example:
    uv run python examples/hard_examples/run.py \\
        --suite_dir results/elite-search-suite \\
        --output_dir results/ablation/hard_examples \\
        --mlip mattersim --device cuda --batch_size 10 --n_repeats 3
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from dotenv import load_dotenv

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

from sun_eval.ablation import (  # noqa: E402
    AblationCondition,
    MATLLMSEARCH_CSP_COMPOSITIONS,
    run_ablation_grid,
)

log = logging.getLogger("ablation.hard_examples")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Hard-negative ablation for memory-augmented 1-shot CSP.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--suite_dir", default="results/elite-search-suite")
    p.add_argument("--output_dir", default="results/ablation/hard_examples")
    p.add_argument("--ppd", default="data/2023-02-07-ppd-mp.pkl.gz")
    p.add_argument("--mlip", choices=["chgnet", "mattersim"], default="mattersim")
    p.add_argument("--mattersim_ckpt", default=None)
    p.add_argument("--device", default="cuda")
    p.add_argument("--model", default="gpt-5.4-nano-2026-03-17")
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--batch_size", type=int, default=10)
    p.add_argument(
        "--n_prompts", type=int, default=1,
        help="Number of prompt rounds per condition/repeat.",
    )
    p.add_argument(
        "--max_attempts_per_prompt", type=int, default=1,
        help="Retry attempts per prompt round.",
    )
    p.add_argument(
        "--max_llm_calls", type=int, default=None,
        help="LLM-call budget per condition/repeat. Defaults to "
             "n_prompts * max_attempts_per_prompt.",
    )
    p.add_argument(
        "--target_valid_structures", type=int, default=None,
        help="Stop early after this many valid evaluated structures.",
    )
    p.add_argument("--n_repeats", type=int, default=3)
    p.add_argument("--top_k", type=int, default=3)
    p.add_argument("--worst_k", type=int, default=3)
    p.add_argument("--hard_negative_min_gap", type=float, default=0.03)
    p.add_argument(
        "--structure_stage",
        choices=["post_relax", "pre_relax", "best_available"],
        default="post_relax",
        help="Fixed across conditions so this axis isolates the negative.",
    )
    p.add_argument(
        "--include_pre_relax_memory", action="store_true",
        help="Forwarded to memory rendering (off by default; see relax_stage ablation).",
    )
    p.add_argument(
        "--compositions", nargs="*", default=None,
        help=f"Default: {MATLLMSEARCH_CSP_COMPOSITIONS}",
    )
    p.add_argument(
        "--max_completion_tokens", type=int, default=None,
        help="Explicit OpenAI completion-token budget; omit to auto-scale with "
             "--batch_size inside the memory agent.",
    )
    p.add_argument("--skip_existing", action="store_true")
    return p.parse_args()


def main() -> None:
    load_dotenv()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    args = parse_args()

    common = dict(
        top_k=args.top_k,
        worst_k=args.worst_k,
        structure_stage=args.structure_stage,
        hard_negative_min_gap=args.hard_negative_min_gap,
        cluster_positives=True,
        include_pre_relax_memory=args.include_pre_relax_memory,
    )

    conditions = [
        AblationCondition(
            name="no_negative",
            hard_negative_mode="none",
            **{**common, "worst_k": 0},
        ),
        AblationCondition(
            name="paired_family",
            hard_negative_mode="paired_family",
            **common,
        ),
        AblationCondition(
            name="random_global",
            hard_negative_mode="random_global",
            **common,
        ),
    ]

    run_ablation_grid(
        ablation_name="hard_examples",
        suite_dir=args.suite_dir,
        output_dir=args.output_dir,
        conditions=conditions,
        compositions=args.compositions,
        ppd_path=args.ppd,
        mlip=args.mlip,
        device=args.device,
        mattersim_ckpt=args.mattersim_ckpt,
        model=args.model,
        temperature=args.temperature,
        batch_size=args.batch_size,
        n_prompts=args.n_prompts,
        max_attempts_per_prompt=args.max_attempts_per_prompt,
        max_llm_calls=args.max_llm_calls,
        target_valid_structures=args.target_valid_structures,
        n_repeats=args.n_repeats,
        skip_existing=args.skip_existing,
        max_completion_tokens=args.max_completion_tokens,
    )


if __name__ == "__main__":
    main()
