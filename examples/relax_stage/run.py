"""Ablation: relaxed vs. unrelaxed examples in trajectory memory (1-shot CSP).

Three conditions vary which geometry the LLM sees in memory entries:

* ``post_only`` — family clustering uses post-relax structures and
                  memory entries display the post-relax POSCAR only.
                  (matches MLIP evaluation; loses "what the LLM proposed"
                  signal.)
* ``pre_only``  — clustering and display both use pre-relax LLM
                  proposals. Tests whether the model can learn from raw
                  proposals without seeing the relaxed answer.
* ``pre_post``  — clustering uses post-relax (so families are MLIP-grounded);
                  display includes BOTH the pre-relax proposal and the
                  post-relax outcome, matching the "trajectory lesson"
                  intent in the paper.

Hard-negative selection (`paired_family`, default), `top_k`, `worst_k`,
`min_gap`, `batch_size`, model and MLIP are held fixed.

Prerequisite: ``results/elite-search-suite/<comp>/`` must contain
``results_all_generated.csv`` and ``results_archive.csv``.

Example:
    uv run python examples/relax_stage/run.py \\
        --suite_dir results/elite-search-suite \\
        --output_dir results/ablation/relax_stage \\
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

log = logging.getLogger("ablation.relax_stage")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Pre/post-relax ablation for memory-augmented 1-shot CSP.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--suite_dir", default="results/elite-search-suite")
    p.add_argument("--output_dir", default="results/ablation/relax_stage")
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
    p.add_argument("--compositions", nargs="*", default=None)
    p.add_argument(
        "--max_completion_tokens", type=int, default=None,
        help="OpenAI completion budget; omit to auto-scale from --batch_size.",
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
        hard_negative_min_gap=args.hard_negative_min_gap,
        hard_negative_mode="paired_family",
        cluster_positives=True,
    )

    conditions = [
        AblationCondition(
            name="post_only",
            structure_stage="post_relax",
            include_pre_relax_memory=False,
            **common,
        ),
        AblationCondition(
            name="pre_only",
            structure_stage="pre_relax",
            include_pre_relax_memory=False,
            **common,
        ),
        AblationCondition(
            name="pre_post",
            structure_stage="post_relax",
            include_pre_relax_memory=True,
            **common,
        ),
    ]

    run_ablation_grid(
        ablation_name="relax_stage",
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
