"""Sweep EliteSearch across the MatLLMSearch CSP composition set.

Initialises the (expensive) MLIP energy function once and reuses it for
every composition.
"""
from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

import pandas as pd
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

log = logging.getLogger("eval_suite")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
)

MATLLMSEARCH_CSP_COMPOSITIONS = [
    "Ag6O2",
    "Bi2F8",
    "Co2Sb2",
    "Co4B2",
    "Cr4Si4",
    "KZnF3",
    "Sr2O4",
    "YMg3",
    "Na3AlCl6",
]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Sweep EliteSearch across the MatLLMSearch CSP composition set.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--ppd", default="data/2023-02-07-ppd-mp.pkl.gz")
    p.add_argument("--iters", type=int, default=25)
    p.add_argument("--batch_size", type=int, default=5)
    p.add_argument("--archive_k", type=int, default=20)
    p.add_argument("--n_demos", type=int, default=5)
    p.add_argument("--model", default="gpt-5.4-nano-2026-03-17")
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--max_retries", type=int, default=3)
    p.add_argument("--device", default="cuda")
    p.add_argument("--output_dir", default="results/elite-search-suite")
    p.add_argument("--compositions", nargs="*", default=None)
    p.add_argument("--skip_existing", action="store_true")
    p.add_argument("--mp_api_key", default=None)
    p.add_argument(
        "--mlip", choices=["chgnet", "mattersim"], default="mattersim",
        help="MLIP used for relaxation and energy prediction. "
             "'mattersim' enables the MP2020 correction on the E_hull path.",
    )
    p.add_argument(
        "--mattersim_ckpt", default=None,
        help="Optional MatterSim checkpoint path (ignored for --mlip chgnet).",
    )
    # --- Constraint flags ---
    p.add_argument(
        "--spacegroup", nargs="+", default=None,
        help="Allowed space group(s), by symbol (e.g. Fm-3m) or number (e.g. 225).",
    )
    p.add_argument(
        "--lattice_type", nargs="+", default=None,
        help="Allowed lattice system(s): cubic, hexagonal, tetragonal, etc.",
    )
    p.add_argument(
        "--template",
        choices=["none", "cell", "cell+sg"],
        default="none",
        help=(
            "CrystaLLM-style POSCAR templating. 'none' = full generation. "
            "'cell' = harness pre-fills lattice, LLM fills sites. "
            "'cell+sg' = pre-fill lattice + space group (requires --spacegroup)."
        ),
    )
    return p.parse_args()


def main() -> None:
    load_dotenv()
    args = parse_args()

    if args.template == "cell+sg" and not args.spacegroup:
        raise SystemExit(
            "--template cell+sg requires --spacegroup to be set."
        )

    compositions = args.compositions or MATLLMSEARCH_CSP_COMPOSITIONS
    out_root = Path(args.output_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    log.info("[suite] Compositions (%d): %s", len(compositions), ", ".join(compositions))
    log.info("[suite] Output dir: %s", out_root)
    log.info("[suite] iters=%d batch_size=%d  -> ~%d samples per composition",
             args.iters, args.batch_size, args.iters * args.batch_size)

    log.info("[suite] Initialising %s batch energy function (one-time) ...", args.mlip)
    t0 = time.time()
    if args.mlip == "chgnet":
        batch_energy_fn = make_chgnet_batch_energy_fn(device=args.device)
        apply_mp2020 = False
    else:
        batch_energy_fn = make_mattersim_batch_energy_fn(
            device=args.device, load_path=args.mattersim_ckpt,
        )
        apply_mp2020 = True
    log.info("[suite] %s ready in %.1fs", args.mlip, time.time() - t0)

    constraints = ConstraintSet()
    if args.spacegroup:
        symbols, numbers = [], []
        for tok in args.spacegroup:
            try:
                numbers.append(int(tok))
            except ValueError:
                symbols.append(tok)
        constraints.categorical.append(SpaceGroupConstraint(
            symbols=symbols or None,
            numbers=numbers or None,
        ))
    if args.lattice_type:
        constraints.categorical.append(LatticeTypeConstraint(args.lattice_type))

    suffix_parts: list[str] = []
    if args.spacegroup:
        suffix_parts.append("spg")
    if args.lattice_type:
        suffix_parts.append("lattice")
    if args.template != "none":
        suffix_parts.append("tmpl-" + args.template.replace("+", ""))
    dir_suffix = "_" + "_".join(suffix_parts) if suffix_parts else ""

    combined_rows: list[pd.DataFrame] = []
    suite_t0 = time.time()

    for i, comp in enumerate(compositions, 1):
        comp_dir = out_root / f"{comp}{dir_suffix}"
        comp_dir.mkdir(parents=True, exist_ok=True)
        out_csv = comp_dir / "results.csv"

        if args.skip_existing and out_csv.exists():
            log.info("[suite] (%d/%d) %s — exists, skipping.", i, len(compositions), comp)
            try:
                combined_rows.append(pd.read_csv(out_csv).assign(composition=comp))
            except Exception as e:
                log.warning("  could not re-load %s: %s", out_csv, e)
            continue

        log.info("\n%s\n[suite] (%d/%d) Running %s\n%s",
                 "=" * 70, i, len(compositions), comp, "=" * 70)
        comp_t0 = time.time()
        try:
            df = run_evolutionary_loop(
                composition=comp,
                ppd_path=args.ppd,
                n_iters=args.iters,
                batch_size=args.batch_size,
                archive_k=args.archive_k,
                n_demos=args.n_demos,
                model=args.model,
                temperature=args.temperature,
                max_retries=args.max_retries,
                batch_energy_fn=batch_energy_fn,
                output_csv=str(out_csv),
                mp_api_key=args.mp_api_key,
                constraints=constraints,
                apply_mp2020_correction=apply_mp2020,
                template_mode=args.template,
            )
        except Exception as e:
            log.exception("[suite] %s FAILED: %s", comp, e)
            continue

        elapsed = time.time() - comp_t0
        log.info("[suite] %s finished in %.1fs", comp, elapsed)

        if isinstance(df, pd.DataFrame) and len(df):
            combined_rows.append(df.assign(composition=comp))
        elif out_csv.exists():
            try:
                combined_rows.append(pd.read_csv(out_csv).assign(composition=comp))
            except Exception as e:
                log.warning("  could not load %s: %s", out_csv, e)

    suite_elapsed = time.time() - suite_t0
    log.info("\n[suite] All done in %.1fs (%.1f min)", suite_elapsed, suite_elapsed / 60)

    if combined_rows:
        combined = pd.concat(combined_rows, ignore_index=True)
        combined_csv = out_root / "all_runs.csv"
        combined.to_csv(combined_csv, index=False)
        log.info("[suite] Combined CSV: %s  (%d rows)", combined_csv, len(combined))
    else:
        log.warning("[suite] No results collected.")


if __name__ == "__main__":
    main()
