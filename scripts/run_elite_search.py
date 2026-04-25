"""CLI entry point for a single-composition EliteSearch run."""
from __future__ import annotations

import argparse
import logging
import sys
import warnings
from pathlib import Path

from dotenv import load_dotenv

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from elitesearch import (  # noqa: E402
    ConstraintSet,
    LatticeTypeConstraint,
    SpaceGroupConstraint,
    make_chgnet_batch_energy_fn,
    make_mattersim_batch_energy_fn,
    run_evolutionary_loop,
)

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO, format="%(message)s")
log = logging.getLogger("elite_search")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evolutionary ICL crystal structure search with diversity-controlled memory.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--composition", required=True)
    parser.add_argument("--ppd", default="data/2023-02-07-ppd-mp.pkl.gz")
    parser.add_argument("--iters", type=int, default=20)
    parser.add_argument("--batch_size", type=int, default=5)
    parser.add_argument("--archive_k", type=int, default=10)
    parser.add_argument("--n_demos", type=int, default=5)
    parser.add_argument("--model", default="gpt-5.4-nano-2026-03-17")
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--max_retries", type=int, default=3)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output", default="results.csv")
    parser.add_argument("--mp_api_key", default=None)
    parser.add_argument(
        "--mlip", choices=["chgnet", "mattersim"], default="chgnet",
        help="MLIP used for relaxation and energy prediction. "
             "'mattersim' enables the MP2020 correction on the E_hull path.",
    )
    parser.add_argument(
        "--mattersim_ckpt", default=None,
        help="Optional MatterSim checkpoint path (ignored for --mlip chgnet).",
    )
    # --- Constraint flags ---
    parser.add_argument(
        "--spacegroup", nargs="+", default=None,
        help="Allowed space group(s), by symbol (e.g. Fm-3m) or number (e.g. 225).",
    )
    parser.add_argument(
        "--lattice_type", nargs="+", default=None,
        help="Allowed lattice system(s): cubic, hexagonal, tetragonal, etc.",
    )
    parser.add_argument(
        "--template",
        choices=["none", "cell", "cell+sg"],
        default="none",
        help=(
            "CrystaLLM-style POSCAR templating. 'none' = LLM emits full "
            "structure. 'cell' = harness pre-fills the lattice (from best "
            "demo, rescaled), LLM fills atom sites only. 'cell+sg' = same "
            "but also pre-fills the space group; requires --spacegroup."
        ),
    )
    return parser.parse_args()


def _build_constraints(args: argparse.Namespace) -> ConstraintSet:
    """Build a ConstraintSet from CLI flags."""
    cs = ConstraintSet()
    if args.spacegroup:
        symbols, numbers = [], []
        for tok in args.spacegroup:
            try:
                numbers.append(int(tok))
            except ValueError:
                symbols.append(tok)
        cs.categorical.append(SpaceGroupConstraint(
            symbols=symbols or None,
            numbers=numbers or None,
        ))
    if args.lattice_type:
        cs.categorical.append(LatticeTypeConstraint(args.lattice_type))
    return cs


def main() -> None:
    load_dotenv()
    args = parse_args()

    log.info("[main] Initialising %s batch energy function ...", args.mlip)
    if args.mlip == "chgnet":
        batch_energy_fn = make_chgnet_batch_energy_fn(device=args.device)
        apply_mp2020 = False
    else:
        batch_energy_fn = make_mattersim_batch_energy_fn(
            device=args.device, load_path=args.mattersim_ckpt,
        )
        apply_mp2020 = True

    constraints = _build_constraints(args)

    if args.template == "cell+sg" and not args.spacegroup:
        raise SystemExit(
            "--template cell+sg requires --spacegroup to be set."
        )

    run_evolutionary_loop(
        composition=args.composition,
        ppd_path=args.ppd,
        n_iters=args.iters,
        batch_size=args.batch_size,
        archive_k=args.archive_k,
        n_demos=args.n_demos,
        model=args.model,
        temperature=args.temperature,
        max_retries=args.max_retries,
        batch_energy_fn=batch_energy_fn,
        output_csv=args.output,
        mp_api_key=args.mp_api_key,
        constraints=constraints,
        apply_mp2020_correction=apply_mp2020,
        template_mode=args.template,
    )


if __name__ == "__main__":
    main()
