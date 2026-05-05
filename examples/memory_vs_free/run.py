"""Memory-based vs memory-free 1-shot generation.

This experiment isolates whether trajectory memory helps targeted
composition-specific 1-shot generation. It compares:

* ``memory_based`` — trajectory memory with clustered positive anchors,
  paired hard negatives, post-relax anchors plus pre-relax proposals
  rendered in memory, and ``k=4``.
* ``memory_free`` — same LLM, batch size, prompt count, MLIP, e-hull path,
  and uniqueness reference, but no trajectory memory block.

Default compositions are ``Na3AlCl6 Ag6O2 Bi2F8``. Each composition must
have an EliteSearch trajectory under ``--suite_dir``:

    <suite_dir>/<composition>/results_all_generated.csv
    <suite_dir>/<composition>/results_archive.csv
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from dotenv import load_dotenv
from openai import OpenAI
from pymatgen.analysis.structure_matcher import StructureMatcher
from pymatgen.core import Composition, Structure
from pymatgen.io.ase import AseAtomsAdaptor

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

from elitesearch import (  # noqa: E402
    BatchStructureOutput,
    EHullCalculator,
    assemble_poscar,
    evaluate_stability,
    make_chgnet_energy_fn,
    parse_poscar_string,
    validate_structure_base,
)
from elitesearch.energy import make_mattersim_energy_fn  # noqa: E402
from sun_eval.llm_gen_memory import run as run_memory_agent  # noqa: E402
from sun_eval.memory_variants import build_memory_bundle_variant  # noqa: E402

log = logging.getLogger("memory_vs_free")


DEFAULT_COMPOSITIONS = ["Na3AlCl6", "Ag6O2", "Bi2F8"]
RECORD_CSV_COLUMNS = (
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


def _completion_budget(
    batch_size: int,
    max_completion_tokens: int | None,
) -> int:
    value = (
        max_completion_tokens
        if max_completion_tokens is not None
        else min(128000, max(16384, batch_size * 3500))
    )
    if not os.getenv("ELITESEARCH_NO_COMPLETION_CAP"):
        cap = int(os.getenv("OPENAI_CHAT_OUT_CAP", "16384"))
        if value > cap:
            log.warning("Capping max_completion_tokens %s -> %s.", value, cap)
            value = cap
    return int(value)


def _build_memory_free_prompt(
    composition: str,
    batch_size: int,
    diversity_block: str | None,
) -> tuple[str, str]:
    comp = Composition(composition)
    n_atoms = int(sum(comp.values()))
    per_element_counts = ", ".join(
        f"{int(amount)} {el}" for el, amount in comp.items()
    )

    system_prompt = (
        "You are an expert computational materials scientist specialising in "
        "crystal structure prediction. Your task is to propose plausible "
        "crystal structures for a fixed composition that are likely to have "
        "low energy above the convex hull.\n\n"
        "Rules:\n"
        "1. Composition is FIXED; do not change stoichiometry.\n"
        "2. Output full POSCAR-style structures: three lattice vectors in "
        "Angstroms and all atom sites in fractional coordinates.\n"
        "3. Fractional coordinates must be in [0, 1). Minimum interatomic "
        "distance is 1.0 Angstrom under PBC; aim for at least 1.5 Angstrom.\n"
        "4. List exactly one formula unit in atom_sites; do not generate a "
        "supercell or rely on implicit symmetry expansion.\n"
        "5. Generate structurally diverse candidates with plausible lattice "
        "volumes, coordination environments, and space groups for the chemistry."
    )

    parts = [
        f"Generate {batch_size} distinct crystal structures for composition: "
        f"{composition}",
        f"  Formula sum: {comp.formula}",
        f"  Molecular weight: {comp.weight:.3f} g/mol",
        f"  Atoms per formula unit: {n_atoms} ({per_element_counts})",
        "",
        "No trajectory memory examples are provided in this condition.",
        "",
        f"Target: E_above_hull < 0.1 eV/atom. Return exactly {batch_size} "
        "structures in the JSON schema provided.",
    ]
    if diversity_block:
        parts.extend(["", diversity_block])
    return system_prompt, "\n".join(parts)


def _build_diversity_block(
    composition: str,
    accepted: list[dict[str, Any]],
    prompt_index: int,
    attempt_index: int,
) -> str | None:
    if attempt_index == 1 and not accepted:
        return None
    lines = [
        "Dynamic diversity constraints for this attempt:",
        "- Do not emit a structure equivalent or near-duplicate to any "
        "previously accepted candidate.",
        "- Change at least two of: lattice aspect ratios or angles, volume "
        "per atom, cation ordering, anion framework distortion, local "
        "coordination, or symmetry-breaking pattern.",
    ]
    if accepted:
        lines.append("Previously accepted candidates to diversify away from:")
        for child in accepted[-5:]:
            lines.append(
                f"- Accepted #{child['index']}: "
                f"sg {child['space_group_symbol']} "
                f"(#{child['space_group_number']}), "
                f"reduced formula {child['reduced_formula']}."
            )
    lines.append(
        f"For prompt {prompt_index} attempt {attempt_index}, produce a "
        f"different plausible candidate for {composition}."
    )
    return "\n".join(lines)


def _generate(
    client: OpenAI,
    system_prompt: str,
    user_prompt: str,
    model: str,
    temperature: float,
    max_completion_tokens: int,
) -> list[Any]:
    def messages(user_text: str) -> list[dict[str, str]]:
        return [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_text},
        ]

    kwargs = {
        "model": model,
        "temperature": temperature,
        "max_completion_tokens": max_completion_tokens,
    }
    try:
        response = client.beta.chat.completions.parse(
            messages=messages(user_prompt),
            response_format=BatchStructureOutput,
            **kwargs,
        )
        parsed = response.choices[0].message.parsed
        return parsed.structures if parsed else []
    except TypeError as exc:
        if "max_completion_tokens" not in str(exc):
            log.warning("Structured output failed (%s); falling back.", exc)
        else:
            log.warning("SDK rejected max_completion_tokens; using max_tokens.")
        kwargs.pop("max_completion_tokens", None)
        kwargs["max_tokens"] = min(max_completion_tokens, 128000)
    except Exception as exc:
        log.warning("Structured output failed (%s); falling back.", exc)

    schema = json.dumps(BatchStructureOutput.model_json_schema())
    try:
        response = client.chat.completions.create(
            messages=messages(
                user_prompt
                + f"\n\nRespond with valid JSON matching this schema:\n{schema}"
            ),
            response_format={"type": "json_object"},
            **kwargs,
        )
        raw = response.choices[0].message.content
        if not raw:
            return []
        return BatchStructureOutput.model_validate(json.loads(raw)).structures
    except Exception as exc:
        log.warning("JSON fallback failed (%s).", exc)
        return []


def _load_archive_reference_structures(archive_csv: str) -> list[Structure]:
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


def _run_memory_free_agent(
    *,
    composition: str,
    archive_csv: str,
    ppd_path: str,
    mlip: str,
    mattersim_ckpt: str | None,
    model: str,
    temperature: float,
    device: str,
    output_csv: str,
    batch_size: int,
    n_prompts: int,
    max_attempts_per_prompt: int,
    max_llm_calls: int | None,
    target_valid_structures: int | None,
    max_completion_tokens: int | None,
    ehull_calc: EHullCalculator,
    energy_fn,
) -> pd.DataFrame:
    output_path = Path(output_csv)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    stem = output_path.with_suffix("")
    run_dir = stem.with_name(stem.name + "_memory_free")
    run_dir.mkdir(parents=True, exist_ok=True)

    max_ct = _completion_budget(batch_size, max_completion_tokens)
    archive_ref_structures = _load_archive_reference_structures(archive_csv)
    matcher = StructureMatcher(
        ltol=0.2, stol=0.3, angle_tol=5.0,
        primitive_cell=True, scale=True, attempt_supercell=False,
    )
    client = OpenAI()

    unrelaxed_xyz_path = stem.with_name(stem.name + "_unrelaxed.xyz")
    relaxed_xyz_path = stem.with_name(stem.name + "_relaxed.xyz")
    for path in (unrelaxed_xyz_path, relaxed_xyz_path):
        if path.exists():
            path.unlink()
    adaptor = AseAtomsAdaptor()

    def append_xyz(structure: Structure, path: Path, **info) -> None:
        try:
            atoms = adaptor.get_atoms(structure)
            atoms.info.update(info)
            atoms.write(str(path), format="extxyz", append=True)
        except Exception as exc:
            log.warning("Failed to write xyz (%s): %s", info, exc)

    def evaluate(raw: Any, index: int) -> tuple[dict[str, Any], bool]:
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
        append_xyz(struct, unrelaxed_xyz_path, index=index, stage="unrelaxed")

        ok, reason = validate_structure_base(struct, composition)
        if not ok:
            rec["reason"] = reason
            return rec, False

        rec["valid"] = True
        rec["reason"] = "ok"
        e_hull, relaxed = evaluate_stability(struct, ehull_calc, energy_fn)
        rec["e_above_hull"] = e_hull
        cmp_struct = relaxed if relaxed is not None else struct
        if relaxed is not None:
            append_xyz(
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

    records: list[dict[str, Any]] = []
    accepted: list[dict[str, Any]] = []
    accepted_structs: list[Structure] = []
    manifest: list[dict[str, Any]] = []
    next_index = 0
    llm_calls = 0
    n_valid = 0
    budget_hit: str | None = None

    def budget_exhausted(*, structures_only: bool = False) -> str | None:
        if target_valid_structures is not None and n_valid >= target_valid_structures:
            return f"reached {n_valid} valid structures"
        if not structures_only and max_llm_calls is not None and llm_calls >= max_llm_calls:
            return f"reached {llm_calls} LLM calls"
        return None

    for prompt_index in range(1, n_prompts + 1):
        budget_hit = budget_exhausted()
        if budget_hit:
            break
        for attempt_index in range(1, max_attempts_per_prompt + 1):
            budget_hit = budget_exhausted()
            if budget_hit:
                break
            diversity_block = _build_diversity_block(
                composition, accepted, prompt_index, attempt_index,
            )
            system_prompt, user_prompt = _build_memory_free_prompt(
                composition, batch_size, diversity_block,
            )
            raw_batch = _generate(
                client, system_prompt, user_prompt, model, temperature, max_ct,
            )
            llm_calls += 1
            (run_dir / f"prompt_{prompt_index:03d}_attempt_{attempt_index}.txt").write_text(
                system_prompt + "\n\n---\n\n" + user_prompt,
                encoding="utf-8",
            )

            kept = 0
            evaluated = 0
            skipped_batch_duplicate = 0
            for raw in raw_batch:
                try:
                    struct = parse_poscar_string(assemble_poscar(composition, raw))
                except Exception:
                    struct = None
                if struct is None:
                    rec, _ = evaluate(raw, next_index)
                    records.append(rec)
                    next_index += 1
                    evaluated += 1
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

                rec, is_valid = evaluate(raw, next_index)
                records.append(rec)
                evaluated += 1
                if is_valid:
                    n_valid += 1
                    log.info(
                        "[memory_free:%s] valid %d: e_hull=%.4f unique=%s sun=%s",
                        composition, n_valid, rec["e_above_hull"],
                        rec["is_unique"], rec["is_sun"],
                    )
                accepted_structs.append(struct)
                accepted.append({
                    "index": next_index,
                    "space_group_symbol": raw.space_group_symbol,
                    "space_group_number": raw.space_group_number,
                    "reduced_formula": struct.composition.reduced_formula,
                })
                next_index += 1
                kept += 1
                budget_hit = budget_exhausted(structures_only=True)
                if budget_hit:
                    break

            manifest.append({
                "prompt_index": prompt_index,
                "attempt_index": attempt_index,
                "batch_size_requested": batch_size,
                "max_completion_tokens": max_ct,
                "parsed": len(raw_batch),
                "skipped_batch_duplicate": skipped_batch_duplicate,
                "accepted_new": kept,
                "evaluated": evaluated,
                "llm_calls_so_far": llm_calls,
                "n_valid_so_far": n_valid,
            })
            if kept > 0 or budget_hit:
                break

    (run_dir / "prompt_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8",
    )
    if budget_hit:
        log.info("[memory_free:%s] stopping: %s", composition, budget_hit)

    if not records:
        pd.DataFrame(columns=list(RECORD_CSV_COLUMNS)).to_csv(output_csv, index=False)
        return pd.DataFrame()
    df = pd.DataFrame(records)
    df.to_csv(output_csv, index=False)
    return df


def _summarise_records(records: pd.DataFrame) -> dict[str, Any]:
    if records.empty:
        return {
            "n_generated": 0,
            "n_valid": 0,
            "n_stable_01": 0,
            "n_unique": 0,
            "n_pseudo_sun": 0,
            "best_e_hull": float("inf"),
            "mean_e_hull": float("inf"),
            "median_e_hull": float("inf"),
        }
    valid = records[records["valid"].astype(bool)]
    if valid.empty:
        return {
            "n_generated": len(records),
            "n_valid": 0,
            "n_stable_01": 0,
            "n_unique": 0,
            "n_pseudo_sun": 0,
            "best_e_hull": float("inf"),
            "mean_e_hull": float("inf"),
            "median_e_hull": float("inf"),
        }
    return {
        "n_generated": len(records),
        "n_valid": int(len(valid)),
        "n_stable_01": int((valid["e_above_hull"] <= 0.1).sum()),
        "n_unique": int(valid["is_unique"].astype(bool).sum()),
        "n_pseudo_sun": int(valid["is_sun"].astype(bool).sum()),
        "best_e_hull": float(valid["e_above_hull"].min()),
        "mean_e_hull": float(valid["e_above_hull"].mean()),
        "median_e_hull": float(valid["e_above_hull"].median()),
    }


def _summarise_manifest(results_csv: Path, suffix: str) -> dict[str, Any]:
    stem = results_csv.with_suffix("")
    manifest_path = stem.with_name(stem.name + suffix) / "prompt_manifest.json"
    defaults = {
        "n_llm_calls": 0,
        "n_parsed": 0,
        "n_evaluated": 0,
        "n_accepted_new": 0,
        "n_skipped_batch_duplicate": 0,
        "max_completion_tokens_used": None,
    }
    if not manifest_path.exists():
        return defaults
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception as exc:
        log.warning("Could not read manifest %s: %s", manifest_path, exc)
        return defaults
    entries = [entry for entry in manifest if isinstance(entry, dict)]
    tokens = [
        entry.get("max_completion_tokens")
        for entry in entries
        if entry.get("max_completion_tokens") is not None
    ]
    return {
        "n_llm_calls": len(entries),
        "n_parsed": int(sum(int(entry.get("parsed", 0)) for entry in entries)),
        "n_evaluated": int(sum(int(entry.get("evaluated", 0)) for entry in entries)),
        "n_accepted_new": int(sum(int(entry.get("accepted_new", 0)) for entry in entries)),
        "n_skipped_batch_duplicate": int(sum(
            int(entry.get("skipped_batch_duplicate", 0)) for entry in entries
        )),
        "max_completion_tokens_used": max(tokens) if tokens else None,
    }


def _summarise_memory_examples(results_csv: Path) -> dict[str, Any]:
    stem = results_csv.with_suffix("")
    path = stem.with_name(stem.name + "_memory") / "memory_examples.csv"
    if not path.exists():
        return {"memory_positive": 0, "memory_negative": 0}
    df = pd.read_csv(path)
    return {
        "memory_positive": int((df["memory_label"] == "positive").sum()),
        "memory_negative": int((df["memory_label"] == "negative").sum()),
    }


def _build_shared_resources(
    ppd_path: str,
    mlip: str,
    device: str,
    mattersim_ckpt: str | None,
):
    apply_mp2020 = mlip == "mattersim"
    log.info("Loading EHullCalculator (apply_mp2020=%s)", apply_mp2020)
    ehull_calc = EHullCalculator(ppd_path, apply_mp2020_correction=apply_mp2020)
    log.info("Loading %s energy function on %s", mlip, device)
    if mlip == "chgnet":
        energy_fn = make_chgnet_energy_fn(device=device)
    else:
        energy_fn = make_mattersim_energy_fn(device=device, load_path=mattersim_ckpt)
    return ehull_calc, energy_fn


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Compare trajectory-memory 1-shot generation against memory-free 1-shot generation.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--suite_dir", default="results/single")
    p.add_argument("--output_dir", default="results/memory_vs_free")
    p.add_argument("--ppd", default="data/2023-02-07-ppd-mp.pkl.gz")
    p.add_argument("--compositions", nargs="+", default=DEFAULT_COMPOSITIONS)
    p.add_argument("--mlip", choices=["chgnet", "mattersim"], default="mattersim")
    p.add_argument("--mattersim_ckpt", default=None)
    p.add_argument("--device", default="cuda")
    p.add_argument("--model", default="gpt-4o-mini")
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--batch_size", type=int, default=1)
    p.add_argument("--n_prompts", type=int, default=120)
    p.add_argument("--max_attempts_per_prompt", type=int, default=1)
    p.add_argument("--max_llm_calls", type=int, default=None)
    p.add_argument("--target_valid_structures", type=int, default=40)
    p.add_argument("--n_repeats", type=int, default=3)
    p.add_argument("--max_completion_tokens", type=int, default=6000)
    p.add_argument("--memory_top_k", type=int, default=4)
    p.add_argument("--memory_worst_k", type=int, default=4)
    p.add_argument("--hard_negative_min_gap", type=float, default=0.03)
    p.add_argument("--skip_existing", action="store_true")
    return p.parse_args()


def main() -> None:
    load_dotenv()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    args = parse_args()

    out_root = Path(args.output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    summary_csv = out_root / "summary.csv"
    max_llm_calls = args.max_llm_calls or (
        args.n_prompts * args.max_attempts_per_prompt
    )
    suite_root = Path(args.suite_dir)
    runnable: list[tuple[str, Path, Path]] = []
    missing: list[str] = []
    for comp in args.compositions:
        comp_dir = suite_root / comp
        generated_csv = comp_dir / "results_all_generated.csv"
        archive_csv = comp_dir / "results_archive.csv"
        if generated_csv.exists() and archive_csv.exists():
            runnable.append((comp, generated_csv, archive_csv))
        else:
            missing.append(
                f"{comp}: expected {generated_csv} and {archive_csv}"
            )

    if missing:
        for item in missing:
            log.warning("Skipping %s", item)
    if not runnable:
        found = sorted(
            str(path.parent)
            for path in Path(".").glob("results/**/results_all_generated.csv")
        )
        found_msg = "\n".join(f"  - {path}" for path in found) or "  (none)"
        raise FileNotFoundError(
            "No requested composition has the required trajectory CSVs under "
            f"--suite_dir={suite_root}. Available results_all_generated.csv "
            f"directories:\n{found_msg}"
        )

    ehull_calc, energy_fn = _build_shared_resources(
        ppd_path=args.ppd,
        mlip=args.mlip,
        device=args.device,
        mattersim_ckpt=args.mattersim_ckpt,
    )

    rows: list[dict[str, Any]] = []
    for comp, generated_csv, archive_csv in runnable:
        for repeat in range(args.n_repeats):
            for condition in ("memory_based", "memory_free"):
                run_dir = out_root / comp / condition / f"seed{repeat}"
                run_dir.mkdir(parents=True, exist_ok=True)
                results_csv = run_dir / "results.csv"

                if args.skip_existing and results_csv.exists():
                    log.info("[%s|%s|seed=%d] exists; summarising.", comp, condition, repeat)
                    df_records = pd.read_csv(results_csv)
                elif condition == "memory_based":
                    log.info("[%s|%s|seed=%d] running.", comp, condition, repeat)
                    bundle = build_memory_bundle_variant(
                        generated_csv=str(generated_csv),
                        archive_csv=str(archive_csv),
                        compound=comp,
                        top_k=args.memory_top_k,
                        worst_k=args.memory_worst_k,
                        structure_stage="post_relax",
                        hard_negative_min_gap=args.hard_negative_min_gap,
                        hard_negative_mode="paired_family",
                        cluster_positives=True,
                        seed=repeat,
                    )
                    df_records = run_memory_agent(
                        composition=comp,
                        generated_csv=str(generated_csv),
                        archive_csv=str(archive_csv),
                        ppd_path=args.ppd,
                        top_k=args.memory_top_k,
                        worst_k=args.memory_worst_k,
                        hard_negative_min_gap=args.hard_negative_min_gap,
                        structure_stage="post_relax",
                        include_pre_relax_memory=True,
                        n_prompts=args.n_prompts,
                        batch_size=args.batch_size,
                        max_attempts_per_prompt=args.max_attempts_per_prompt,
                        model=args.model,
                        temperature=args.temperature,
                        device=args.device,
                        output_csv=str(results_csv),
                        constraints=None,
                        max_structures=args.target_valid_structures,
                        max_llm_calls=max_llm_calls,
                        mlip=args.mlip,
                        mattersim_ckpt=args.mattersim_ckpt,
                        max_completion_tokens=args.max_completion_tokens,
                        prebuilt_bundle=bundle,
                        ehull_calc=ehull_calc,
                        energy_fn=energy_fn,
                    )
                else:
                    log.info("[%s|%s|seed=%d] running.", comp, condition, repeat)
                    df_records = _run_memory_free_agent(
                        composition=comp,
                        archive_csv=str(archive_csv),
                        ppd_path=args.ppd,
                        mlip=args.mlip,
                        mattersim_ckpt=args.mattersim_ckpt,
                        model=args.model,
                        temperature=args.temperature,
                        device=args.device,
                        output_csv=str(results_csv),
                        batch_size=args.batch_size,
                        n_prompts=args.n_prompts,
                        max_attempts_per_prompt=args.max_attempts_per_prompt,
                        max_llm_calls=max_llm_calls,
                        target_valid_structures=args.target_valid_structures,
                        max_completion_tokens=args.max_completion_tokens,
                        ehull_calc=ehull_calc,
                        energy_fn=energy_fn,
                    )

                metrics = _summarise_records(df_records)
                manifest_suffix = (
                    "_memory" if condition == "memory_based" else "_memory_free"
                )
                manifest_metrics = _summarise_manifest(results_csv, manifest_suffix)
                memory_metrics = (
                    _summarise_memory_examples(results_csv)
                    if condition == "memory_based"
                    else {"memory_positive": 0, "memory_negative": 0}
                )
                row = {
                    "composition": comp,
                    "condition": condition,
                    "repeat": repeat,
                    "n_prompts": args.n_prompts,
                    "batch_size": args.batch_size,
                    "max_attempts_per_prompt": args.max_attempts_per_prompt,
                    "max_llm_calls": max_llm_calls,
                    "target_valid_structures": args.target_valid_structures,
                    "memory_top_k": args.memory_top_k if condition == "memory_based" else 0,
                    "memory_worst_k": args.memory_worst_k if condition == "memory_based" else 0,
                    "memory_structure_stage": (
                        "post_relax+pre_relax_rendered"
                        if condition == "memory_based" else "none"
                    ),
                    "memory_hard_negative_mode": (
                        "paired_family" if condition == "memory_based" else "none"
                    ),
                    "memory_cluster_positives": condition == "memory_based",
                    "hard_negative_min_gap": (
                        args.hard_negative_min_gap if condition == "memory_based" else None
                    ),
                    **metrics,
                    **manifest_metrics,
                    **memory_metrics,
                }
                rows.append(row)
                pd.DataFrame(rows).to_csv(summary_csv, index=False)
                log.info(
                    "[%s|%s|seed=%d] valid=%d stable=%d unique=%d SUN=%d mean=%.4f",
                    comp, condition, repeat,
                    metrics["n_valid"], metrics["n_stable_01"],
                    metrics["n_unique"], metrics["n_pseudo_sun"],
                    metrics["mean_e_hull"],
                )

    log.info("Summary written to %s", summary_csv)


if __name__ == "__main__":
    main()
