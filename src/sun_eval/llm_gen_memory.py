"""Memory-ICL SUN agent (CHGNet + EHullCalculator).

Imitates the memory-augmented CSP pipeline from
``MatLLMEvo-ICL/examples/memory-icl`` and adapts it to the EliteSearch
S.U.N. evaluation harness.

Memory selection is delegated to :mod:`sun_eval.trajectory_memory`, a
port of ``MatLLMEvo-ICL/src/utils/trajectory_memory.py`` that reads
EliteSearch CSVs instead of a ``trajectory.jsonl``. Selection groups
EliteSearch rows into "families" via ``StructureMatcher``, picks top-k
*diverse* low-energy anchors (one per basin), pairs each with a
same-family hard negative at least ``hard_negative_min_gap`` eV/atom
above the anchor, and renders a prompt block that includes per-family
"trajectory lessons" contrasting pre- and post-relax geometry.

Differences vs :mod:`sun_eval.sun_agent_chgnet`:

* No SOAP / k-means. Memory is trajectory-style family anchors + hard
  negatives drawn directly from EliteSearch CSVs.
* Memory surfaces BOTH the pre-relax LLM proposal and the CHGNet
  post-relax result per row; anchors and negatives display both the
  chosen (post-relax) geometry and the pre-relax proposal (with
  ``--include-pre-relax-memory``). Dedup and uniqueness compare against
  the relaxed geometry.
* Prompts are issued in small seeds followed by a
  ``StructureMatcher``-based duplicate rejection loop. Failed attempts
  are retried with a dynamically appended "diversify-away-from" block.

Energy/stability path matches :mod:`sun_eval.sun_agent_chgnet`:
CHGNet relaxation + :class:`EHullCalculator`.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from openai import OpenAI
from pymatgen.analysis.structure_matcher import StructureMatcher
from pymatgen.core import Structure
from pymatgen.core.composition import Composition
from pymatgen.io.ase import AseAtomsAdaptor

from elitesearch import (
    BatchStructureOutput,
    ConstraintSet,
    EHullCalculator,
    LatticeTypeConstraint,
    SpaceGroupConstraint,
    assemble_poscar,
    evaluate_stability,
    make_chgnet_energy_fn,
    parse_poscar_string,
    validate_structure_base,
)
from elitesearch.energy import make_mattersim_energy_fn

from sun_eval.trajectory_memory import (
    build_memory_bundle,
    render_memory_block,
    write_memory_bundle,
)

log = logging.getLogger(__name__)

# Columns written by `run()` to results.csv (keep in sync with ``_evaluate``).
_RECORD_CSV_COLUMNS = (
    "index",
    "space_group_symbol",
    "space_group_number",
    "cif_str",
    "valid",
    "reason",
    "e_above_hull",
    "is_unique",
    "is_sun",
    "structure_json",
)


# ── Prompt building ──────────────────────────────────────────────────────────

def build_prompt(
    composition: str,
    memory_block: str,
    batch_size: int,
    diversity_block: str | None,
    constraints: ConstraintSet | None,
) -> tuple[str, str]:
    comp = Composition(composition)
    constraint_instructions = ""
    if constraints is not None and not constraints.empty:
        constraint_instructions = constraints.prompt_instructions()

    system_prompt = (
        "You are an expert computational materials scientist specialising in "
        "crystal structure prediction. Your goal: propose structures that are "
        "Stable, Unique, and Novel (S.U.N.) — energy above hull ≤ 0.1 eV/atom.\n\n"
        "You are given a MEMORY from past evolutionary trajectories, organised "
        "into structural FAMILIES. Each family contains a low-energy anchor "
        "(the basin worth exploring) and, when available, a higher-energy "
        "HARD NEGATIVE from the same family (a related motif that failed). "
        "Trajectory lessons contrast the pre-relax proposal and post-relax "
        "geometry so you can see which distortions survive CHGNet relaxation. "
        "Favour motifs from the positive anchors, avoid the hard-negative "
        "distortions, and target the geometry that relaxation actually "
        "converged to.\n\n"
        "Rules:\n"
        "1. Composition is FIXED — do not change stoichiometry.\n"
        "2. Fractional coordinates in [0, 1). MINIMUM interatomic distance is "
        "1.0 Å — VERIFY this BEFORE emitting each structure by computing "
        "pairwise distances under PBC. Structures with any pair closer than "
        "1.0 Å are auto-rejected, so be conservative: aim for ≥1.5 Å.\n"
        "3. STRATEGY: The positive family anchors are your strongest leads. "
        "At least HALF of your structures should be small perturbations of "
        "the post-relax geometry of an anchor — keep its space group, lattice "
        "(±5%), and atom-site topology, varying only fractional coordinates "
        "by ≤0.05 or swapping Wyckoff positions. The remaining structures "
        "may explore new space groups informed by the family summaries.\n"
        "4. Match the volume/atom range of the positive anchors.\n"
        "5. Avoid the structural motifs of the hard-negative memories.\n"
        "6. cif_atom_sites: ONLY the loop_ block with the five standard columns."
        + constraint_instructions
    )

    user_parts = [
        f"Generate {batch_size} distinct crystal structures for composition: "
        f"{composition}",
        f"  Formula sum: {comp.formula}",
        f"  Molecular weight: {comp.weight:.3f} g/mol",
        f"  Atoms per formula unit: {int(sum(comp.values()))}",
        "",
        memory_block,
        "",
        f"Target: E_above_hull < 0.1 eV/atom. Return exactly {batch_size} "
        f"structures in the JSON schema provided.",
    ]
    if diversity_block:
        user_parts.append("")
        user_parts.append(diversity_block)

    return system_prompt, "\n".join(user_parts)


def _build_diversity_block(
    composition: str,
    accepted: list[dict],
    prompt_index: int,
    attempt_index: int,
) -> str | None:
    if attempt_index == 1 and not accepted:
        return None
    lines = [
        "Dynamic diversity constraints for this attempt:",
        "- Do NOT emit a structure symmetry-equivalent or near-duplicate to "
        "any memory example or previously accepted candidate.",
        "- Deliberately explore a different low-energy basin than the "
        "structures already seen — change at least two of: lattice aspect "
        "ratios or angles, volume per atom, cation ordering, anion framework "
        "distortion, local coordination, symmetry-breaking pattern.",
    ]
    if accepted:
        lines.append("Already accepted candidates to diversify away from:")
        for child in accepted[-5:]:
            lines.append(
                f"- Accepted #{child['index']}: "
                f"sg {child['space_group_symbol']} "
                f"(#{child['space_group_number']}), "
                f"reduced formula {child['reduced_formula']}."
            )
    lines.append(
        f"For prompt {prompt_index} attempt {attempt_index}, produce a "
        f"genuinely different low-energy candidate while remaining chemically "
        f"plausible for {composition}."
    )
    return "\n".join(lines)


# ── LLM call ─────────────────────────────────────────────────────────────────

def _generate(
    client: OpenAI,
    system_prompt: str,
    user_prompt: str,
    model: str,
    temperature: float,
    max_completion_tokens: int,
):
    """Structured batch generation with an explicit completion budget.

    Without ``max_completion_tokens``, long batches of lattice+site JSON hit
    the API default ceiling and truncate to fewer structures (~10–14)
    silently — which deflates ``n_generated`` downstream.
    """
    msg_payload = (
        lambda user_text: (
            [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_text},
            ]
        )
    )

    def _completion_kwargs(include_tokens: bool) -> dict[str, Any]:
        d: dict[str, Any] = {
            "model": model,
            "temperature": temperature,
        }
        if include_tokens:
            d["max_completion_tokens"] = max_completion_tokens
        else:
            d["max_tokens"] = min(max_completion_tokens, 128000)
        return d

    def _run_parse(include_tokens_kw: bool) -> list[Any]:
        resp = client.beta.chat.completions.parse(
            messages=msg_payload(user_prompt),
            response_format=BatchStructureOutput,
            **_completion_kwargs(include_tokens_kw),
        )
        parsed = resp.choices[0].message.parsed
        return parsed.structures if parsed else []

    try:
        return _run_parse(True)
    except TypeError as exc:
        if "max_completion_tokens" in str(exc) or "unexpected keyword" in str(
            exc,
        ).lower():
            log.warning(
                "[llm] SDK rejected max_completion_tokens; retrying with max_tokens="
                "%s.",
                max_completion_tokens,
            )
            try:
                return _run_parse(False)
            except Exception as exc2:
                log.warning(
                    "Structured output failed (%s); falling back to JSON mode.",
                    exc2,
                )
        else:
            log.warning(
                "Structured output failed (%s); falling back to JSON mode.",
                exc,
            )
    except Exception as exc:
        log.warning(f"Structured output failed ({exc}); falling back to JSON mode.")

    schema_str = json.dumps(BatchStructureOutput.model_json_schema())
    user_ext = (
        user_prompt + f"\n\nRespond with valid JSON matching this schema:\n{schema_str}"
    )

    try:
        resp = client.chat.completions.create(
            messages=msg_payload(user_ext),
            response_format={"type": "json_object"},
            **_completion_kwargs(True),
        )
    except TypeError:
        resp = client.chat.completions.create(
            messages=msg_payload(user_ext),
            response_format={"type": "json_object"},
            **_completion_kwargs(False),
        )
    raw = resp.choices[0].message.content
    if not raw:
        return []
    data = json.loads(raw)
    return BatchStructureOutput.model_validate(data).structures


# ── Main pipeline ────────────────────────────────────────────────────────────

def _load_archive_reference_structures(archive_csv: str) -> list[Structure]:
    """Relaxed archive structures for uniqueness checking (pre-relax fallback)."""
    refs: list[Structure] = []
    df = pd.read_csv(archive_csv)
    for _, row in df.iterrows():
        for col in ("relaxed_structure_json", "structure_json"):
            cell = row.get(col)
            if cell is None or (isinstance(cell, float) and pd.isna(cell)):
                continue
            if not isinstance(cell, str) or not cell.strip():
                continue
            try:
                refs.append(Structure.from_dict(json.loads(cell)))
                break
            except Exception:
                continue
    return refs


def run(
    composition: str,
    generated_csv: str,
    archive_csv: str,
    ppd_path: str,
    top_k: int,
    worst_k: int,
    hard_negative_min_gap: float,
    structure_stage: str,
    include_pre_relax_memory: bool,
    n_prompts: int,
    batch_size: int,
    max_attempts_per_prompt: int,
    model: str,
    temperature: float,
    device: str,
    output_csv: str,
    constraints: ConstraintSet | None = None,
    max_structures: int | None = None,
    max_llm_calls: int | None = None,
    mlip: str = "chgnet",
    mattersim_ckpt: str | None = None,
    max_completion_tokens: int | None = None,
    *,
    prebuilt_bundle: dict | None = None,
    ehull_calc: "EHullCalculator | None" = None,
    energy_fn=None,
) -> pd.DataFrame:
    """Memory-ICL SUN agent.

    ``prebuilt_bundle``/``ehull_calc``/``energy_fn`` are escape hatches for
    ablation drivers that want to (a) inject a custom memory bundle (e.g.
    no hard negatives, random hard negatives, no family clustering) and
    (b) share an already-loaded PPD / MLIP across many calls instead of
    paying the load cost per (composition, condition) combination.
    """
    log.info(f"=== SUN Memory Agent ({mlip}): {composition} ===")
    if constraints and not constraints.empty:
        log.info(f"  Constraints: {constraints.summary()}")
    if max_structures is not None:
        log.info(f"  Budget: stop after {max_structures} valid structures.")
    if max_llm_calls is not None:
        log.info(f"  Budget: stop after {max_llm_calls} LLM calls.")

    _max_ct = (
        max_completion_tokens
        if max_completion_tokens is not None
        else min(128000, max(16384, batch_size * 3500))
    )
    if not os.getenv("ELITESEARCH_NO_COMPLETION_CAP"):
        _cap = int(os.getenv("OPENAI_CHAT_OUT_CAP", "16384"))
        if _max_ct > _cap:
            log.warning(
                "  Capping max_completion_tokens %s → %s "
                "(gpt-4o-mini and many chat models reject larger values; "
                "raise OPENAI_CHAT_OUT_CAP or set ELITESEARCH_NO_COMPLETION_CAP=1).",
                _max_ct,
                _cap,
            )
            _max_ct = _cap
    log.info("  LLM max_completion_tokens=%s (None → auto from batch_size)", _max_ct)

    if prebuilt_bundle is None:
        bundle = build_memory_bundle(
            generated_csv=generated_csv,
            archive_csv=archive_csv,
            compound=composition,
            top_k=top_k,
            worst_k=worst_k,
            structure_stage=structure_stage,
            hard_negative_min_gap=hard_negative_min_gap,
        )
    else:
        bundle = prebuilt_bundle
    log.info(
        f"  Memory: {bundle['selected_top_k']} anchors + "
        f"{bundle['selected_worst_k']} hard negatives, "
        f"{bundle['selected_lesson_k']} lessons, "
        f"{bundle['selection_summary']['num_families']} families found."
    )

    memory_block = render_memory_block(
        bundle, fmt="poscar", include_pre_relax=include_pre_relax_memory,
    )
    archive_ref_structures = _load_archive_reference_structures(archive_csv)

    output_path = Path(output_csv)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    stem = output_path.with_suffix("")
    run_dir = stem.with_name(stem.name + "_memory")
    run_dir.mkdir(parents=True, exist_ok=True)
    write_memory_bundle(bundle, str(run_dir))
    (run_dir / "memory_block.txt").write_text(memory_block, encoding="utf-8")

    client = OpenAI()
    matcher = StructureMatcher(
        ltol=0.2, stol=0.3, angle_tol=5.0,
        primitive_cell=True, scale=True, attempt_supercell=False,
    )

    apply_mp2020 = mlip == "mattersim"
    if ehull_calc is None:
        ehull_calc = EHullCalculator(ppd_path, apply_mp2020_correction=apply_mp2020)
    if energy_fn is None:
        if mlip == "chgnet":
            energy_fn = make_chgnet_energy_fn(device=device)
        else:
            energy_fn = make_mattersim_energy_fn(device=device, load_path=mattersim_ckpt)

    unrelaxed_xyz_path = stem.with_name(stem.name + "_unrelaxed.xyz")
    relaxed_xyz_path = stem.with_name(stem.name + "_relaxed.xyz")
    for p in (unrelaxed_xyz_path, relaxed_xyz_path):
        if p.exists():
            p.unlink()
    xyz_adaptor = AseAtomsAdaptor()

    def _append_xyz(structure, path: Path, **info) -> None:
        try:
            atoms = xyz_adaptor.get_atoms(structure)
            atoms.info.update(info)
            atoms.write(str(path), format="extxyz", append=True)
        except Exception as exc:
            log.warning(f"Failed to write xyz ({info}): {exc}")

    def _evaluate(raw, index: int) -> tuple[dict, bool]:
        """Parse, validate, score, check uniqueness. Returns (record, is_valid)."""
        try:
            poscar_str = assemble_poscar(composition, raw)
        except Exception as exc:
            return {
                "index": index,
                "space_group_symbol": getattr(raw, "space_group_symbol", ""),
                "space_group_number": getattr(raw, "space_group_number", 0),
                "cif_str": "",
                "valid": False,
                "reason": f"POSCAR assembly failure: {exc}",
                "e_above_hull": np.inf,
                "is_unique": False,
                "is_sun": False,
                "structure_json": None,
            }, False
        struct = parse_poscar_string(poscar_str)
        rec = {
            "index": index,
            "space_group_symbol": raw.space_group_symbol,
            "space_group_number": raw.space_group_number,
            "cif_str": poscar_str,
            "valid": False,
            "reason": "",
            "e_above_hull": np.inf,
            "is_unique": False,
            "is_sun": False,
            "structure_json": None,
        }
        if struct is None:
            rec["reason"] = "POSCAR parse failure"
            return rec, False
        rec["structure_json"] = json.dumps(struct.as_dict())
        _append_xyz(struct, unrelaxed_xyz_path, index=index, stage="unrelaxed")

        ok, reason = validate_structure_base(struct, composition)
        if not ok:
            rec["reason"] = reason
            return rec, False
        if constraints is not None and not constraints.empty:
            c_ok, c_reason = constraints.validate(struct)
            if not c_ok:
                rec["reason"] = c_reason
                return rec, False

        rec["valid"] = True
        rec["reason"] = "ok"
        e_hull, relaxed = evaluate_stability(struct, ehull_calc, energy_fn)
        rec["e_above_hull"] = e_hull
        cmp_struct = relaxed if relaxed is not None else struct
        if relaxed is not None:
            _append_xyz(
                relaxed, relaxed_xyz_path,
                index=index, stage="relaxed", e_above_hull=float(e_hull),
            )
        is_unique = True
        for ref in archive_ref_structures:
            try:
                if matcher.fit(cmp_struct, ref):
                    is_unique = False
                    break
            except Exception:
                pass
        rec["is_unique"] = is_unique
        rec["is_sun"] = (e_hull <= 0.1) and is_unique
        return rec, True

    accepted: list[dict] = []
    accepted_structs: list[Structure] = []
    prompt_manifest: list[dict] = []
    records: list[dict] = []
    next_index = 0
    llm_calls = 0
    n_valid = 0
    budget_hit: str | None = None

    def _budget_exhausted(*, structures_only: bool = False) -> str | None:
        """Structures-only skips the LLM-call cap so one API response can emit
        up to ``batch_size`` candidates before we consider the LLM budget
        exhausted."""
        if max_structures is not None and n_valid >= max_structures:
            return f"reached {n_valid} valid structures (≥ {max_structures})"
        if not structures_only:
            if max_llm_calls is not None and llm_calls >= max_llm_calls:
                return (
                    f"reached {llm_calls} LLM calls "
                    f"(≥ {max_llm_calls})"
                )
        return None

    for prompt_index in range(1, n_prompts + 1):
        budget_hit = _budget_exhausted()
        if budget_hit:
            break
        accepted_this_prompt = False
        for attempt_index in range(1, max_attempts_per_prompt + 1):
            budget_hit = _budget_exhausted()
            if budget_hit:
                break
            diversity_block = _build_diversity_block(
                composition=composition,
                accepted=accepted,
                prompt_index=prompt_index,
                attempt_index=attempt_index,
            )
            system_prompt, user_prompt = build_prompt(
                composition=composition,
                memory_block=memory_block,
                batch_size=batch_size,
                diversity_block=diversity_block,
                constraints=constraints,
            )
            log.info(
                f"Prompt {prompt_index}/{n_prompts} "
                f"attempt {attempt_index}/{max_attempts_per_prompt} "
                f"(valid={n_valid}, llm_calls={llm_calls})"
            )
            try:
                raw_batch = _generate(
                    client, system_prompt, user_prompt, model, temperature,
                    max_completion_tokens=_max_ct,
                )
            except Exception as exc:
                log.warning(f"Generation failed: {exc}")
                raw_batch = []
            llm_calls += 1

            if len(raw_batch) < batch_size:
                log.warning(
                    "[llm] Model returned %d structures (requested %d). "
                    "If this persists, raise max_completion_tokens or shorten memory.",
                    len(raw_batch), batch_size,
                )

            (run_dir / f"prompt_{prompt_index:03d}_attempt_{attempt_index}.txt").write_text(
                system_prompt + "\n\n---\n\n" + user_prompt,
                encoding="utf-8",
            )

            kept_this_attempt = 0
            evaluated_this_attempt = 0
            skipped_batch_duplicate = 0
            for raw in raw_batch:
                try:
                    struct = parse_poscar_string(assemble_poscar(composition, raw))
                except Exception:
                    struct = None
                if struct is None:
                    rec, is_val = _evaluate(raw, next_index)
                    records.append(rec)
                    next_index += 1
                    evaluated_this_attempt += 1
                    continue

                is_dup = False
                for ref in accepted_structs:
                    try:
                        if matcher.fit(struct, ref):
                            is_dup = True
                            break
                    except Exception:
                        pass
                if is_dup:
                    skipped_batch_duplicate += 1
                    continue

                rec, is_val = _evaluate(raw, next_index)
                records.append(rec)
                evaluated_this_attempt += 1
                if is_val:
                    n_valid += 1
                    log.info(
                        f"  [{next_index+1}] {raw.space_group_symbol} "
                        f"#{raw.space_group_number} "
                        f"e_hull={rec['e_above_hull']:.4f} "
                        f"unique={rec['is_unique']} sun={rec['is_sun']} "
                        f"(valid {n_valid}"
                        + (f"/{max_structures}" if max_structures is not None else "")
                        + ")"
                    )
                accepted_structs.append(struct)
                accepted.append({
                    "index": next_index,
                    "space_group_symbol": raw.space_group_symbol,
                    "space_group_number": raw.space_group_number,
                    "reduced_formula": struct.composition.reduced_formula,
                })
                next_index += 1
                kept_this_attempt += 1

                budget_hit = _budget_exhausted(structures_only=True)
                if budget_hit:
                    break

            prompt_manifest.append({
                "prompt_index": prompt_index,
                "attempt_index": attempt_index,
                "batch_size_requested": batch_size,
                "max_completion_tokens": _max_ct,
                "parsed": len(raw_batch),
                "skipped_batch_duplicate": skipped_batch_duplicate,
                "accepted_new": kept_this_attempt,
                "evaluated": evaluated_this_attempt,
                "llm_calls_so_far": llm_calls,
                "n_valid_so_far": n_valid,
            })

            if kept_this_attempt > 0:
                accepted_this_prompt = True
                break
            if budget_hit:
                break

        if budget_hit:
            break
        if not accepted_this_prompt:
            log.info(
                f"Prompt {prompt_index}: no unique child after "
                f"{max_attempts_per_prompt} attempts."
            )

    (run_dir / "prompt_manifest.json").write_text(
        json.dumps(prompt_manifest, indent=2), encoding="utf-8"
    )

    if budget_hit:
        log.info(f"Stopping: {budget_hit}.")

    if not records:
        log.warning("No structures produced.")
        pd.DataFrame(columns=list(_RECORD_CSV_COLUMNS)).to_csv(
            output_csv, index=False
        )
        return pd.DataFrame()

    df = pd.DataFrame(records)
    df.to_csv(output_csv, index=False)

    n_valid_final = int(df["valid"].sum())
    n_stable = int((df["e_above_hull"] <= 0.1).sum())
    n_sun = int(df["is_sun"].sum())
    log.info(
        f"Summary — generated={len(df)} valid={n_valid_final} "
        f"stable={n_stable} sun={n_sun} llm_calls={llm_calls}"
    )
    return df


#: Standard filenames expected inside (and written to) the run directory.
GENERATED_CSV_NAME = "results_all_generated.csv"
ARCHIVE_CSV_NAME = "results_archive.csv"
OUTPUT_CSV_NAME = "sun_agent_memory_results.csv"  # default (chgnet); overridden per-mlip.


def _output_csv_name(mlip: str) -> str:
    return (
        "sun_agent_memory_results.csv"
        if mlip == "chgnet"
        else f"sun_agent_memory_{mlip}_results.csv"
    )


def _build_constraints(args: argparse.Namespace) -> ConstraintSet:
    cs = ConstraintSet()
    if getattr(args, "spacegroup", None):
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
    if getattr(args, "lattice_type", None):
        cs.categorical.append(LatticeTypeConstraint(args.lattice_type))
    return cs


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=(
            "Memory-ICL SUN agent (CHGNet + EHullCalculator). "
            "Family-based top-k anchors + same-family hard negatives "
            "via ported trajectory_memory; multi-prompt generation with "
            "StructureMatcher-based dedup + dynamic diversity re-prompting."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--composition", required=True)
    p.add_argument(
        "--dir",
        default=".",
        help=(
            f"Run directory containing {GENERATED_CSV_NAME} and "
            f"{ARCHIVE_CSV_NAME}; {OUTPUT_CSV_NAME} is written here."
        ),
    )
    p.add_argument("--ppd", default="data/2023-02-07-ppd-mp.pkl.gz")
    p.add_argument("--top_k", type=int, default=5)
    p.add_argument("--worst_k", type=int, default=3)
    p.add_argument("--hard_negative_min_gap", type=float, default=0.03)
    p.add_argument(
        "--structure_stage",
        choices=["post_relax", "pre_relax", "best_available"],
        default="best_available",
        help="Which structure to use when clustering/rendering memory.",
    )
    p.add_argument(
        "--include_pre_relax_memory", action="store_true",
        help="Also render the pre-relax proposal in each memory entry.",
    )
    p.add_argument("--n_prompts", type=int, default=20)
    p.add_argument("--batch_size", type=int, default=2)
    p.add_argument("--max_attempts_per_prompt", type=int, default=3)
    p.add_argument(
        "--max_structures", type=int, default=10,
        help="Stop after this many VALID structures have been produced.",
    )
    p.add_argument(
        "--max_llm_calls", type=int, default=None,
        help="Stop after this many LLM calls (across all prompts/attempts).",
    )
    p.add_argument("--model", default="gpt-5.4-nano-2026-03-17")
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--device", default="cuda")
    p.add_argument(
        "--mlip", choices=["chgnet", "mattersim"], default="mattersim",
        help="MLIP used for relaxation and energy prediction. "
             "'mattersim' enables the MP2020 correction on the E_hull path.",
    )
    p.add_argument(
        "--mattersim_ckpt", default=None,
        help="Optional MatterSim checkpoint path (ignored for --mlip chgnet).",
    )
    p.add_argument(
        "--max_completion_tokens", type=int, default=None,
        help="Hard cap on completion tokens; default auto from --batch_size.",
    )
    p.add_argument(
        "--spacegroup", nargs="+", default=None,
        help="Allowed space group(s), by symbol (e.g. Fm-3m) or number (e.g. 225).",
    )
    p.add_argument(
        "--lattice_type", nargs="+", default=None,
        help="Allowed lattice system(s): cubic, hexagonal, tetragonal, etc.",
    )
    return p.parse_args()


def main(args: argparse.Namespace) -> None:
    run_dir = Path(args.dir)
    generated_csv = run_dir / GENERATED_CSV_NAME
    archive_csv = run_dir / ARCHIVE_CSV_NAME
    output_csv = run_dir / _output_csv_name(args.mlip)

    for required in (generated_csv, archive_csv):
        if not required.exists():
            raise FileNotFoundError(
                f"Expected file not found in --dir {run_dir}: {required.name}"
            )

    constraints = _build_constraints(args)

    run(
        composition=args.composition,
        generated_csv=str(generated_csv),
        archive_csv=str(archive_csv),
        ppd_path=args.ppd,
        top_k=args.top_k,
        worst_k=args.worst_k,
        hard_negative_min_gap=args.hard_negative_min_gap,
        structure_stage=args.structure_stage,
        include_pre_relax_memory=args.include_pre_relax_memory,
        n_prompts=args.n_prompts,
        batch_size=args.batch_size,
        max_attempts_per_prompt=args.max_attempts_per_prompt,
        model=args.model,
        temperature=args.temperature,
        device=args.device,
        output_csv=str(output_csv),
        constraints=constraints,
        max_structures=args.max_structures,
        max_llm_calls=args.max_llm_calls,
        mlip=args.mlip,
        mattersim_ckpt=args.mattersim_ckpt,
        max_completion_tokens=args.max_completion_tokens,
    )


if __name__ == "__main__":
    from dotenv import load_dotenv

    load_dotenv()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    main(parse_args())
