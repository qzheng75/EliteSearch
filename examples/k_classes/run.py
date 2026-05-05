"""Ablation: how many memory classes (k) and whether to cluster them.

Two flavours of conditions:

1. ``k=N``           — sweep the number of family anchors
                        (``cluster_positives=True``, default selection).
                        Reveals where the marginal benefit of more
                        diverse families saturates.
2. ``k=N_no_cluster`` — same N but **no clustering**: the top-N lowest
                        E_above_hull candidates are used directly, near-duplicates
                        included. Tests whether DPP/family selection is
                        actually doing anything beyond "show the most
                        stable structures we found".

Hard-negative mode is fixed to ``paired_family`` for the clustered
conditions and ``random_global`` for the un-clustered ones (paired-family
requires families). Worst_k is set to ``min(k, default_worst_k)`` so each
positive can be paired.

Prerequisite: ``results/elite-search-suite/<comp>/`` must contain
``results_all_generated.csv`` and ``results_archive.csv``.

Example:
    uv run python examples/k_classes/run.py \\
        --suite_dir results/elite-search-suite \\
        --output_dir results/ablation/k_classes \\
        --mlip mattersim --device cuda --batch_size 10 --n_repeats 3 \\
        --k_values 1 2 3 5 8 --include_no_cluster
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

log = logging.getLogger("ablation.k_classes")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="k-classes ablation for memory-augmented 1-shot CSP.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--suite_dir", default="results/elite-search-suite")
    p.add_argument("--output_dir", default="results/ablation/k_classes")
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
    p.add_argument(
        "--k_values", type=int, nargs="+", default=[1, 2, 3, 5, 8],
        help="Number of family anchors / top-k positives.",
    )
    p.add_argument(
        "--include_no_cluster", action="store_true",
        help="Also run a no-clustering control at each k (top-k by energy).",
    )
    p.add_argument("--worst_k_cap", type=int, default=3)
    p.add_argument("--hard_negative_min_gap", type=float, default=0.03)
    p.add_argument(
        "--structure_stage",
        choices=["post_relax", "pre_relax", "best_available"],
        default="post_relax",
    )
    p.add_argument("--include_pre_relax_memory", action="store_true")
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

    conditions = []
    for k in args.k_values:
        worst_k = min(k, args.worst_k_cap)
        conditions.append(AblationCondition(
            name=f"k={k}",
            top_k=k,
            worst_k=worst_k,
            structure_stage=args.structure_stage,
            hard_negative_min_gap=args.hard_negative_min_gap,
            hard_negative_mode="paired_family",
            cluster_positives=True,
            include_pre_relax_memory=args.include_pre_relax_memory,
            extra={"k": k, "control": "clustered"},
        ))
        if args.include_no_cluster:
            conditions.append(AblationCondition(
                name=f"k={k}_no_cluster",
                top_k=k,
                worst_k=worst_k,
                structure_stage=args.structure_stage,
                hard_negative_min_gap=args.hard_negative_min_gap,
                hard_negative_mode="random_global",
                cluster_positives=False,
                include_pre_relax_memory=args.include_pre_relax_memory,
                extra={"k": k, "control": "no_cluster"},
            ))

    run_ablation_grid(
        ablation_name="k_classes",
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
