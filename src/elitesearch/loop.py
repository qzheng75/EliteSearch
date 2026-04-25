"""Main evolutionary ICL search loop (Algorithm 1)."""
from __future__ import annotations

import json
import logging
from time import time
from pathlib import Path

import numpy as np
import pandas as pd
from monty.json import MontyEncoder
from openai import OpenAI
from pymatgen.analysis.structure_matcher import StructureMatcher
from pymatgen.core import Structure
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

from .archive import (
    ArchiveEntry,
    archive_update,
    fetch_mp_warm_start,
    warm_start_archive,
)
from pymatgen.core.composition import Composition

from .poscar import (
    assemble_poscar,
    assemble_poscar_from_sites,
    parse_poscar_string,
    validate_structure_base,
)
from .constraints import ConstraintSet
from .dpp import dpp_select
from .ehull_calculator import EHullCalculator
from .fingerprint import set_fingerprint_species, structure_fingerprint
from .llm import generate_structures
from .prompt import TemplateMode, seed_cell_from_demo
from .stability import (
    evaluate_stability,
    evaluate_stability_batch,
    load_ppd,
)

log = logging.getLogger(__name__)


def _choose_seed_cell(
    demos: list[ArchiveEntry],
    archive: list[ArchiveEntry],
    composition: str,
    constraints: ConstraintSet,
    template_mode: TemplateMode,
):
    """Pick the archive entry whose lattice we pre-fill into the prompt.

    Preference order:
      1. Best-energy demo that satisfies active constraints (SG-matched for cell+sg).
      2. Best-energy archive entry that satisfies them.
      3. Best-energy demo regardless of constraints.
      4. ``None`` if even that is empty.
    """
    include_sg = template_mode == "cell+sg"

    def _ok(entry: ArchiveEntry) -> bool:
        if constraints.empty:
            return True
        ok, _ = constraints.validate(entry.struct)
        return ok

    pools: list[list[ArchiveEntry]] = [
        [e for e in demos if _ok(e)],
        [e for e in archive if _ok(e)],
        list(demos),
    ]
    for pool in pools:
        if not pool:
            continue
        best = min(pool, key=lambda e: e.e_above_hull)
        return seed_cell_from_demo(
            best, composition, include_spacegroup=include_sg,
        )
    return None


def _refine_symmetry(
    relaxed_struct: Structure,
    symprec: float = 0.1,
) -> Structure:
    """Snap a relaxed structure back to its detected symmetry."""
    try:
        sga = SpacegroupAnalyzer(relaxed_struct, symprec=symprec)
        refined = sga.get_refined_structure()
        return refined
    except Exception as exc:
        log.debug(f"  [sym-refine] Refinement failed ({exc}), keeping original.")
        return relaxed_struct


def run_evolutionary_loop(
    composition: str,
    ppd_path: str,
    n_iters: int,
    batch_size: int,
    archive_k: int,
    n_demos: int,
    model: str,
    temperature: float,
    max_retries: int,
    energy_fn=None,
    batch_energy_fn=None,
    output_csv: str = "results.csv",
    mp_api_key: str | None = None,
    constraints: ConstraintSet | None = None,
    apply_mp2020_correction: bool = False,
    template_mode: TemplateMode = "none",
) -> pd.DataFrame:
    """Evolutionary ICL loop.

    For each iteration: DPP-select demos, LLM-generate POSCARs, validate,
    relax+evaluate E_hull, update the archive (novelty-biased elite).

    ``apply_mp2020_correction`` controls the E_hull path: leave False for
    CHGNet (uncorrected GGA-PBE scale), set True for MatterSim so the
    relaxed entries get MP2020 corrections before the hull lookup.

    Supply either ``batch_energy_fn`` (preferred — relaxes the whole retry's
    survivors in a single call) or the legacy single-structure ``energy_fn``.
    If both are passed, the batch function is used for the main relax step
    and the single-structure one is only used for post-relax symmetry
    re-evaluation.
    """
    if constraints is None:
        constraints = ConstraintSet()

    if energy_fn is None and batch_energy_fn is None:
        raise ValueError(
            "run_evolutionary_loop requires either energy_fn or batch_energy_fn."
        )

    def _single_energy_fn(struct):
        """Adapter so symmetry-refinement can reuse whichever fn we have."""
        if energy_fn is not None:
            return energy_fn(struct)
        out = batch_energy_fn([struct])
        return out[0] if out else (np.inf, None)

    if template_mode == "cell+sg" and not constraints.has_spacegroup_constraint:
        raise ValueError(
            "template_mode='cell+sg' requires an active SpaceGroupConstraint; "
            "pass --spacegroup on the CLI or add one to the ConstraintSet."
        )

    client = OpenAI()

    # Fix SOAP species for the whole run so fingerprints are comparable.
    target_species = [str(e) for e in Composition(composition).elements]
    set_fingerprint_species(target_species)

    constraint_instructions = constraints.prompt_instructions()

    ppd = load_ppd(ppd_path)
    ehull_calc = EHullCalculator(
        ppd_path, apply_mp2020_correction=apply_mp2020_correction,
    )

    matcher = StructureMatcher(
        ltol=0.2, stol=0.3, angle_tol=5.0,
        primitive_cell=True, scale=True, attempt_supercell=False,
    )

    archive: list[ArchiveEntry] = warm_start_archive(
        ppd, composition, k_seeds=min(5, archive_k),
        constraints=constraints,
    )
    mp_seeds = fetch_mp_warm_start(
        composition, k_seeds=min(10, archive_k), api_key=mp_api_key,
        constraints=constraints,
    )
    archive.extend(mp_seeds)
    seen_structs: list[Structure] = [e.struct for e in archive]

    relaxed_pool: list[Structure] = []
    repetitive_structs: list[str] = []

    all_results: list[dict] = []
    all_generated: list[dict] = []
    failure_counts = 0

    log.info(f"\n{'='*60}")
    log.info(f"  Evolutionary ICL Search: {composition}")
    log.info(f"  Iterations: {n_iters}, Batch: {batch_size}, Archive K: {archive_k}")
    log.info(f"  Model: {model}, Temperature: {temperature}")
    log.info(f"  Representation: Cartesian (all atoms, POSCAR)")
    log.info(f"  Template mode: {template_mode}")
    log.info(f"  Constraints: {constraints.summary()}")
    log.info(f"{'='*60}\n")

    has_constraints = not constraints.empty
    has_sg_constraint = constraints.has_spacegroup_constraint

    for t in range(1, n_iters + 1):
        # Count how many non-seed, constraint-compliant entries we have.
        n_compliant = sum(
            1 for e in archive
            if not e.is_seed
            and (constraints.empty or constraints.validate(e.struct)[0])
        )
        archive_is_thin = n_compliant < n_demos

        log.info(f"\n[iter {t}/{n_iters}] Archive size: {len(archive)}, "
                 f"seen: {len(seen_structs)}"
                 + (f", compliant: {n_compliant}" if has_constraints else ""))

        demos = dpp_select(archive, n_demos=n_demos, current_iter=t,
                           constraints=constraints)
        log.info(f"[iter {t}] Selected {len(demos)} demos via DPP.")

        seed_cell = None
        if template_mode != "none":
            seed_cell = _choose_seed_cell(
                demos, archive, composition, constraints, template_mode,
            )
            if seed_cell is None:
                log.warning(
                    f"[iter {t}] No usable seed cell for template_mode="
                    f"{template_mode}; falling back to full-structure generation "
                    f"this iter."
                )
            else:
                sg_label = ""
                if seed_cell.space_group_symbol is not None:
                    sg_label = f" sg={seed_cell.space_group_symbol}"
                log.info(
                    f"[iter {t}] Seed cell: source={seed_cell.source_formula}"
                    f"{sg_label}"
                )

        active_template_mode: TemplateMode = (
            template_mode if seed_cell is not None else "none"
        )

        valid_candidates: list[ArchiveEntry] = []
        tau = temperature

        for retry in range(max_retries):
            raw_outputs = generate_structures(
                client, composition, demos, batch_size,
                model=model, temperature=tau,
                repetitive_structs=repetitive_structs if repetitive_structs else None,
                constraint_instructions=constraint_instructions,
                constraints=constraints,
                template_mode=active_template_mode,
                seed_cell=seed_cell,
            )
            log.info(f"[iter {t}] retry={retry}: LLM returned {len(raw_outputs)} raw outputs.")

            # --- Pre-pass: assemble, parse, and validate every raw output.
            #     Survivors of this pass are relaxed together in one call.
            pending: list[dict] = []
            for raw in raw_outputs:
                try:
                    if active_template_mode == "none":
                        struct_str = assemble_poscar(composition, raw)
                    else:
                        struct_str = assemble_poscar_from_sites(
                            composition, seed_cell, raw,
                        )
                except Exception as exc:
                    struct_str = ""
                    log.debug(f"  [poscar] assembly failed: {exc}")
                struct = parse_poscar_string(struct_str) if struct_str else None

                gen_record = {
                    "iteration": t,
                    "retry": retry,
                    "raw_output": raw.model_dump_json(),
                    "struct_str": struct_str,
                    "parsed": struct is not None,
                    "valid": False,
                    "reason": "",
                    "e_above_hull": np.inf,
                    "structure_json": None,
                    "relaxed_structure_json": None,
                }

                if struct is None:
                    gen_record["reason"] = "POSCAR parse failure"
                    all_generated.append(gen_record)
                    continue

                gen_record["structure_json"] = json.dumps(struct.as_dict(), cls=MontyEncoder)

                # --- Base validation (composition + distances) — always hard ---
                base_ok, base_reason = validate_structure_base(struct, composition)
                if not base_ok:
                    gen_record["reason"] = base_reason
                    all_generated.append(gen_record)
                    continue

                # --- Constraint validation — soft when archive is thin ---
                meets_constraints = True
                constraint_reason = ""
                if has_constraints:
                    c_ok, c_reason = constraints.validate(struct)
                    if not c_ok:
                        meets_constraints = False
                        constraint_reason = c_reason
                        if not archive_is_thin:
                            # Archive has enough compliant entries — reject.
                            gen_record["reason"] = c_reason
                            all_generated.append(gen_record)
                            continue
                        # Archive is thin — tolerate and admit as negative demo.
                        log.info(
                            f"  [tolerated] Constraint violation ({c_reason}) — "
                            f"admitting to archive as non-compliant example "
                            f"(archive thin: {n_compliant} compliant entries)."
                        )

                pending.append({
                    "struct": struct,
                    "struct_str": struct_str,
                    "gen_record": gen_record,
                    "meets_constraints": meets_constraints,
                    "constraint_reason": constraint_reason,
                })

            # --- Batched relax + E_hull for all survivors of this retry.
            if pending:
                structs_to_relax = [p["struct"] for p in pending]
                if batch_energy_fn is not None:
                    relax_results = evaluate_stability_batch(
                        structs_to_relax, ehull_calc, batch_energy_fn,
                    )
                else:
                    relax_results = [
                        evaluate_stability(s, ehull_calc, energy_fn)
                        for s in structs_to_relax
                    ]
            else:
                relax_results = []

            # --- Post-pass: symmetry refinement, dedup, archive bookkeeping.
            for p, (e_hull, relaxed_struct) in zip(pending, relax_results):
                struct = p["struct"]
                struct_str = p["struct_str"]
                gen_record = p["gen_record"]
                meets_constraints = p["meets_constraints"]
                constraint_reason = p["constraint_reason"]

                # --- Post-relaxation symmetry refinement ---
                if has_sg_constraint and relaxed_struct is not None:
                    refined_struct = _refine_symmetry(relaxed_struct)
                    if refined_struct is not relaxed_struct:
                        try:
                            e_hull_ref, _ = evaluate_stability(
                                refined_struct, ehull_calc, _single_energy_fn,
                            )
                            if e_hull_ref <= e_hull + 0.1:
                                relaxed_struct = refined_struct
                                e_hull = e_hull_ref
                                log.info(
                                    f"  [sym-refine] Accepted refined structure "
                                    f"(E_hull {e_hull:.4f} eV/atom)."
                                )
                            else:
                                log.info(
                                    f"  [sym-refine] Rejected: refined E_hull "
                                    f"{e_hull_ref:.4f} > original {e_hull:.4f} + 0.1."
                                )
                        except Exception as exc:
                            log.debug(
                                f"  [sym-refine] Re-evaluation failed ({exc}), "
                                f"keeping original relaxed structure."
                            )

                gen_record["valid"] = True
                gen_record["reason"] = constraint_reason if not meets_constraints else "ok"
                gen_record["e_above_hull"] = e_hull
                if relaxed_struct is not None:
                    gen_record["relaxed_structure_json"] = json.dumps(relaxed_struct.as_dict(), cls=MontyEncoder)
                all_generated.append(gen_record)

                is_relaxed_dup = False
                if relaxed_struct is not None:
                    for seen_relaxed in relaxed_pool:
                        try:
                            if matcher.fit(relaxed_struct, seen_relaxed):
                                is_relaxed_dup = True
                                break
                        except Exception:
                            pass
                    if is_relaxed_dup:
                        repetitive_structs.append(struct_str)
                        log.info(
                            f"  [dup] Relaxed structure matches a previously seen "
                            f"basin — added to repetitive list "
                            f"({len(repetitive_structs)} total)."
                        )
                    else:
                        relaxed_pool.append(relaxed_struct)

                fp = structure_fingerprint(struct)
                entry = ArchiveEntry(
                    struct, struct_str, e_hull, fp, iteration=t,
                    relaxed_struct=relaxed_struct,
                )
                if not is_relaxed_dup:
                    valid_candidates.append(entry)

            if valid_candidates:
                break

            tau = min(tau + 0.1, 1.5)
            log.warning(f"[iter {t}] retry {retry+1}: no valid structures, raising τ → {tau:.1f}")

        if not valid_candidates:
            log.warning(f"[iter {t}] Persistent failure — skipping iteration.")
            failure_counts += 1
            all_results.append({
                "iteration": t, "n_valid": 0,
                "best_e_hull": np.inf, "n_archive": len(archive),
            })
            continue

        failure_counts = 0

        archive = archive_update(archive, valid_candidates, archive_k, matcher)
        seen_structs.extend(e.struct for e in valid_candidates)

        best_this_iter = min(e.e_above_hull for e in valid_candidates)
        non_seed_archive = [e for e in archive if not e.is_seed]
        best_in_archive = (
            min(e.e_above_hull for e in non_seed_archive)
            if non_seed_archive else float("inf")
        )

        log.info(
            f"[iter {t}] Valid: {len(valid_candidates)}, "
            f"Best this iter: {best_this_iter:.4f} eV/atom, "
            f"Best in archive (non-seed): {best_in_archive:.4f} eV/atom"
        )

        for e in valid_candidates:
            all_results.append({
                "iteration": t,
                "formula": e.struct.composition.reduced_formula,
                "spacegroup": e.struct.get_space_group_info()[0],
                "spacegroup_no": e.struct.get_space_group_info()[1],
                "e_above_hull": e.e_above_hull,
                "a": e.struct.lattice.a,
                "b": e.struct.lattice.b,
                "c": e.struct.lattice.c,
                "n_atoms": e.struct.num_sites,
                "is_stable_01": e.e_above_hull <= 0.1,
                "is_stable_05": e.e_above_hull <= 0.5,
                "structure_json": json.dumps(e.struct.as_dict(), cls=MontyEncoder),
                "relaxed_structure_json": (
                    json.dumps(e.relaxed_struct.as_dict(), cls=MontyEncoder)
                    if e.relaxed_struct is not None else None
                ),
            })

    log.info(f"\n{'='*60}")
    log.info("  Final archive (top structures by E above hull):")
    for i, e in enumerate(sorted(archive, key=lambda x: x.e_above_hull)):
        if e.is_seed:
            continue
        formula = e.struct.composition.reduced_formula
        sg = e.struct.get_space_group_info()
        log.info(
            f"  [{i+1}] {formula}  sg={sg[0]} #{sg[1]}  "
            f"E_hull={e.e_above_hull:.4f} eV/atom  iter={e.iteration}"
        )
    log.info(f"{'='*60}\n")

    df_results = pd.DataFrame([r for r in all_results if "formula" in r])
    if not df_results.empty:
        df_results.to_csv(output_csv, index=False)
        log.info(f"[output] Results saved to {output_csv}")

        n_stable = (df_results["e_above_hull"] <= 0.1).sum()
        log.info(
            f"[summary] Total generated: {len(df_results)}, "
            f"Stable (≤0.1 eV/atom): {n_stable} "
            f"({100*n_stable/len(df_results):.1f}%)"
        )
    else:
        log.warning("[output] No valid structures generated across all iterations.")

    output_path = Path(output_csv)
    all_gen_csv = output_path.with_name(output_path.stem + "_all_generated.csv")
    df_all_gen = pd.DataFrame(all_generated)
    if not df_all_gen.empty:
        df_all_gen.to_csv(all_gen_csv, index=False)
        log.info(f"[output] All generated structures ({len(df_all_gen)}) saved to {all_gen_csv}")

    archive_csv = output_path.with_name(output_path.stem + "_archive.csv")
    archive_rows = []
    for e in sorted(archive, key=lambda x: x.e_above_hull):
        archive_rows.append({
            "iteration": e.iteration,
            "is_seed": e.is_seed,
            "formula": e.struct.composition.reduced_formula,
            "spacegroup": e.struct.get_space_group_info()[0],
            "spacegroup_no": e.struct.get_space_group_info()[1],
            "e_above_hull": e.e_above_hull,
            "a": e.struct.lattice.a,
            "b": e.struct.lattice.b,
            "c": e.struct.lattice.c,
            "n_atoms": e.struct.num_sites,
            "struct_str": e.struct_str,
            "structure_json": json.dumps(e.struct.as_dict(), cls=MontyEncoder),
            "relaxed_structure_json": (
                json.dumps(e.relaxed_struct.as_dict(), cls=MontyEncoder)
                if e.relaxed_struct is not None else None
            ),
        })
    df_archive = pd.DataFrame(archive_rows)
    if not df_archive.empty:
        df_archive.to_csv(archive_csv, index=False)
        log.info(f"[output] Archive ({len(df_archive)} entries) saved to {archive_csv}")

    return df_results
