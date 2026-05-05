"""Shared 1-shot ablation grid runner.

All three example ablations (hard_examples / relax_stage / k_classes)
follow the same skeleton:

    for composition in compositions:
        load EliteSearch trajectory CSVs from <suite_dir>/<composition>/
        for condition in conditions:
            build a variant memory bundle (per ablation switches)
            do one or more independent LLM calls with batch_size=K
            evaluate each candidate (parse, validate, MLIP relax, E_hull,
                                     uniqueness vs. archive ref pool)
            write per-condition outputs + a row in the global summary

This file factors that skeleton out so each ablation script in
``examples/`` only needs to declare its conditions list.
"""
from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import numpy as np
import pandas as pd

from elitesearch.ehull_calculator import EHullCalculator
from elitesearch.energy import make_chgnet_energy_fn, make_mattersim_energy_fn

from sun_eval.llm_gen_memory import run as run_memory_agent
from sun_eval.memory_variants import build_memory_bundle_variant

log = logging.getLogger(__name__)


MATLLMSEARCH_CSP_COMPOSITIONS: List[str] = [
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


@dataclass
class AblationCondition:
    """Single column of an ablation table.

    ``name`` shows up in CSV/log output and as a subdirectory name.
    Memory-bundle knobs follow :func:`build_memory_bundle_variant`.
    ``include_pre_relax_memory`` is forwarded to the renderer.
    Anything in ``extra`` is recorded verbatim in the summary CSV (handy
    for sweeps like the ``k`` axis).
    """

    name: str
    top_k: int = 3
    worst_k: int = 3
    structure_stage: str = "best_available"
    hard_negative_min_gap: float = 0.03
    hard_negative_mode: str = "paired_family"
    cluster_positives: bool = True
    include_pre_relax_memory: bool = False
    extra: Dict[str, Any] = field(default_factory=dict)


def _build_shared_resources(
    ppd_path: str,
    mlip: str,
    device: str,
    mattersim_ckpt: Optional[str],
):
    apply_mp2020 = mlip == "mattersim"
    log.info("[ablation] Loading PPD + EHullCalculator (apply_mp2020=%s) ...", apply_mp2020)
    ehull_calc = EHullCalculator(ppd_path, apply_mp2020_correction=apply_mp2020)
    log.info("[ablation] Loading %s energy function on device=%s ...", mlip, device)
    if mlip == "chgnet":
        energy_fn = make_chgnet_energy_fn(device=device)
    else:
        energy_fn = make_mattersim_energy_fn(device=device, load_path=mattersim_ckpt)
    return ehull_calc, energy_fn


def _summarise_records(records: pd.DataFrame) -> Dict[str, float]:
    if records.empty:
        return {
            "n_generated": 0,
            "n_valid": 0,
            "n_stable_01": 0,
            "n_unique": 0,
            "n_pseudo_sun": 0,
            "best_e_hull": float("inf"),
            "mean_e_hull": float("inf"),
        }
    valid = records[records["valid"].astype(bool)]
    return {
        "n_generated": len(records),
        "n_valid": int(len(valid)),
        "n_stable_01": int((valid["e_above_hull"] <= 0.1).sum()) if len(valid) else 0,
        "n_unique": int(valid["is_unique"].astype(bool).sum()) if len(valid) else 0,
        "n_pseudo_sun": int(valid["is_sun"].astype(bool).sum()) if len(valid) else 0,
        "best_e_hull": float(valid["e_above_hull"].min()) if len(valid) else float("inf"),
        "mean_e_hull": float(valid["e_above_hull"].mean()) if len(valid) else float("inf"),
    }


def _summarise_prompt_manifest(results_csv: Path) -> Dict[str, Any]:
    stem = results_csv.with_suffix("")
    manifest_path = stem.with_name(stem.name + "_memory") / "prompt_manifest.json"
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
        log.warning("Could not read prompt manifest %s: %s", manifest_path, exc)
        return defaults
    if not isinstance(manifest, list):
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


def run_ablation_grid(
    *,
    ablation_name: str,
    suite_dir: str,
    output_dir: str,
    conditions: List[AblationCondition],
    compositions: Optional[List[str]] = None,
    ppd_path: str = "data/2023-02-07-ppd-mp.pkl.gz",
    mlip: str = "mattersim",
    device: str = "cuda",
    mattersim_ckpt: Optional[str] = None,
    model: str = "gpt-5.4-nano-2026-03-17",
    temperature: float = 0.7,
    batch_size: int = 10,
    n_prompts: int = 1,
    max_attempts_per_prompt: int = 1,
    max_llm_calls: int | None = None,
    target_valid_structures: int | None = None,
    n_repeats: int = 1,
    skip_existing: bool = False,
    max_completion_tokens: int | None = None,
    on_condition_built: Optional[Callable[[Dict[str, Any], AblationCondition], None]] = None,
) -> pd.DataFrame:
    """Run one ablation table.

    Outputs:
      ``<output_dir>/<composition>/<condition>/seed{r}/results.csv`` —
        per-structure records (valid, e_above_hull, is_unique, is_sun, ...)
      ``<output_dir>/<composition>/<condition>/seed{r}/...`` — memory
        bundle artefacts and prompt logs (written by ``run_memory_agent``)
      ``<output_dir>/summary.csv`` — one row per
        (composition, condition, repeat) with aggregated SUN-ish metrics.

    ``n_repeats`` is for variance estimation across LLM stochasticity.
    By default each repeat is a true 1-shot run (``n_prompts=1``,
    ``max_attempts_per_prompt=1``, one LLM call). To scale the experiment
    without large completions, set ``batch_size=1`` and increase
    ``n_prompts``/``max_llm_calls``.
    """
    suite_root = Path(suite_dir)
    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    compositions = compositions or list(MATLLMSEARCH_CSP_COMPOSITIONS)
    if max_llm_calls is None:
        max_llm_calls = n_prompts * max_attempts_per_prompt

    log.info(
        "[ablation:%s] compositions=%d, conditions=%d, repeats=%d, "
        "n_prompts=%d, batch_size=%d, attempts=%d, max_llm_calls=%s, "
        "target_valid=%s",
        ablation_name, len(compositions), len(conditions), n_repeats,
        n_prompts, batch_size, max_attempts_per_prompt, max_llm_calls,
        target_valid_structures,
    )

    ehull_calc, energy_fn = _build_shared_resources(
        ppd_path=ppd_path, mlip=mlip, device=device,
        mattersim_ckpt=mattersim_ckpt,
    )

    summary_rows: List[Dict[str, Any]] = []
    summary_csv = out_root / "summary.csv"
    t_total = time.time()

    for ci, comp in enumerate(compositions, 1):
        comp_dir = suite_root / comp
        generated_csv = comp_dir / "results_all_generated.csv"
        archive_csv = comp_dir / "results_archive.csv"
        if not (generated_csv.exists() and archive_csv.exists()):
            log.warning(
                "[ablation:%s] %s missing trajectory CSVs in %s — skipping.",
                ablation_name, comp, comp_dir,
            )
            continue

        log.info(
            "\n%s\n[ablation:%s] (%d/%d) composition=%s\n%s",
            "=" * 70, ablation_name, ci, len(compositions), comp, "=" * 70,
        )

        for cond in conditions:
            for repeat in range(n_repeats):
                cond_dir = out_root / comp / cond.name / f"seed{repeat}"
                cond_dir.mkdir(parents=True, exist_ok=True)
                results_csv = cond_dir / "results.csv"

                if skip_existing and results_csv.exists():
                    log.info("  [%s|seed=%d] exists, skip.", cond.name, repeat)
                    df_existing = pd.read_csv(results_csv)
                    metrics = _summarise_records(df_existing)
                else:
                    log.info(
                        "  [%s|seed=%d] top_k=%d worst_k=%d hn=%s "
                        "cluster=%s stage=%s pre_relax=%s gap=%.3f "
                        "n_prompts=%d batch_size=%d max_llm_calls=%s "
                        "target_valid=%s",
                        cond.name, repeat, cond.top_k, cond.worst_k,
                        cond.hard_negative_mode, cond.cluster_positives,
                        cond.structure_stage, cond.include_pre_relax_memory,
                        cond.hard_negative_min_gap, n_prompts, batch_size,
                        max_llm_calls, target_valid_structures,
                    )
                    try:
                        bundle = build_memory_bundle_variant(
                            generated_csv=str(generated_csv),
                            archive_csv=str(archive_csv),
                            compound=comp,
                            top_k=cond.top_k,
                            worst_k=cond.worst_k,
                            structure_stage=cond.structure_stage,
                            hard_negative_min_gap=cond.hard_negative_min_gap,
                            hard_negative_mode=cond.hard_negative_mode,
                            cluster_positives=cond.cluster_positives,
                            seed=repeat,
                        )
                    except Exception as exc:
                        log.exception(
                            "  [%s|seed=%d] bundle build failed: %s",
                            cond.name, repeat, exc,
                        )
                        continue

                    if on_condition_built is not None:
                        try:
                            on_condition_built(bundle, cond)
                        except Exception as exc:
                            log.warning("on_condition_built hook failed: %s", exc)

                    try:
                        df_records = run_memory_agent(
                            composition=comp,
                            generated_csv=str(generated_csv),
                            archive_csv=str(archive_csv),
                            ppd_path=ppd_path,
                            top_k=cond.top_k,
                            worst_k=cond.worst_k,
                            hard_negative_min_gap=cond.hard_negative_min_gap,
                            structure_stage=cond.structure_stage,
                            include_pre_relax_memory=cond.include_pre_relax_memory,
                            n_prompts=n_prompts,
                            batch_size=batch_size,
                            max_attempts_per_prompt=max_attempts_per_prompt,
                            model=model,
                            temperature=temperature,
                            device=device,
                            output_csv=str(results_csv),
                            constraints=None,
                            max_structures=target_valid_structures,
                            max_llm_calls=max_llm_calls,
                            mlip=mlip,
                            mattersim_ckpt=mattersim_ckpt,
                            max_completion_tokens=max_completion_tokens,
                            prebuilt_bundle=bundle,
                            ehull_calc=ehull_calc,
                            energy_fn=energy_fn,
                        )
                    except Exception as exc:
                        log.exception(
                            "  [%s|seed=%d] LLM/eval failed: %s",
                            cond.name, repeat, exc,
                        )
                        continue

                    metrics = _summarise_records(df_records)

                prompt_metrics = _summarise_prompt_manifest(results_csv)
                row = {
                    "ablation": ablation_name,
                    "composition": comp,
                    "condition": cond.name,
                    "repeat": repeat,
                    "n_prompts": n_prompts,
                    "batch_size": batch_size,
                    "max_attempts_per_prompt": max_attempts_per_prompt,
                    "max_llm_calls": max_llm_calls,
                    "target_valid_structures": target_valid_structures,
                    "top_k": cond.top_k,
                    "worst_k": cond.worst_k,
                    "hard_negative_mode": cond.hard_negative_mode,
                    "cluster_positives": cond.cluster_positives,
                    "structure_stage": cond.structure_stage,
                    "include_pre_relax_memory": cond.include_pre_relax_memory,
                    "hard_negative_min_gap": cond.hard_negative_min_gap,
                    **metrics,
                    **prompt_metrics,
                    **{f"extra_{k}": v for k, v in cond.extra.items()},
                }
                summary_rows.append(row)
                pd.DataFrame(summary_rows).to_csv(summary_csv, index=False)
                log.info(
                    "  [%s|seed=%d] generated=%d valid=%d stable@0.1=%d "
                    "unique=%d pseudo_sun=%d best=%.4f",
                    cond.name, repeat, metrics["n_generated"], metrics["n_valid"],
                    metrics["n_stable_01"], metrics["n_unique"],
                    metrics["n_pseudo_sun"], metrics["best_e_hull"],
                )

    elapsed = time.time() - t_total
    log.info("[ablation:%s] done in %.1f min — summary at %s",
             ablation_name, elapsed / 60, summary_csv)
    return pd.DataFrame(summary_rows)
