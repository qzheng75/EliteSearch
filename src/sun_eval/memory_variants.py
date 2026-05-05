"""Variant memory bundle builders for ablation studies.

Wraps :mod:`sun_eval.trajectory_memory` to vary three orthogonal axes
that the trajectory-memory paper distinguishes:

1. ``hard_negative_mode``
   * ``"none"``           — keep only positive anchors (no negatives).
   * ``"paired_family"``  — default: same-family negative ≥ ``min_gap``
     above the anchor (current production behaviour).
   * ``"random_global"``  — random structure from anywhere in the
     trajectory whose ``e_above_hull`` is ``min_gap`` above the anchor;
     family information is ignored. Tests whether the gain comes from
     *structurally related* contrast or merely from "see one bad
     example".

2. ``structure_stage`` × ``include_pre_relax`` (handled by the caller
   via :func:`render_memory_block`):
   * post-relax only / pre-relax only / pre+post pair.

3. ``cluster_positives``
   * ``True``  — diverse family anchors via ``StructureMatcher`` (current
     production behaviour).
   * ``False`` — flat top-k by ``e_above_hull``; no clustering / family
     dedup. Each "family" becomes a 1-member shell so the rest of the
     pipeline (rendering, lesson construction) still works unchanged.

The output dict has the SAME shape as
:func:`sun_eval.trajectory_memory.build_memory_bundle` so it can be fed
straight to :func:`sun_eval.trajectory_memory.render_memory_block`.
"""
from __future__ import annotations

import logging
import random
from typing import Any, Dict, List, Optional, Sequence, Tuple

import pandas as pd
from pymatgen.analysis.structure_matcher import StructureMatcher

from sun_eval.trajectory_memory import (
    _build_memory_entry,
    _build_selected_family_summaries,
    _build_trajectory_lessons,
    _pick_same_family_hard_negative,
    _positive_sort_key,
    _select_diverse_positive_families,
    load_candidates_from_elitesearch,
)

log = logging.getLogger(__name__)


HardNegativeMode = str  # 'none' | 'paired_family' | 'random_global'


def _flat_top_k_positives(
    candidates: Sequence[Dict[str, Any]],
    top_k: int,
) -> Tuple[List[Dict[str, Any]], set]:
    """Top-``k`` lowest-``e_above_hull`` candidates with NO clustering.

    The whole point of this control is to break the family dedup, so we
    deliberately do not call ``StructureMatcher``: if two near-duplicates
    are both very low energy they may both be picked.
    """
    sorted_candidates = sorted(candidates, key=_positive_sort_key)
    selected = list(sorted_candidates[:top_k])
    used_ids = {c["structure_id"] for c in selected}
    return selected, used_ids


def _make_singleton_families(
    positives: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    families: List[Dict[str, Any]] = []
    for i, cand in enumerate(positives):
        families.append({
            "family_id": i,
            "representative_structure": cand["chosen_structure_obj"],
            "best_member": cand,
            "members": [cand],
            "size": 1,
            "best_objective": cand["objective"],
            "best_e_hull_distance": cand["e_hull_distance"],
        })
    return families


def _pick_random_global_hard_negative(
    candidates: Sequence[Dict[str, Any]],
    positive_entry: Dict[str, Any],
    used_ids: set,
    min_objective_gap: float,
    rng: random.Random,
) -> Optional[Dict[str, Any]]:
    """Random higher-energy structure ignoring family membership."""
    target = positive_entry["objective"]
    pool = [
        c for c in candidates
        if c["structure_id"] not in used_ids
        and c["objective"] > target + min_objective_gap
    ]
    if not pool:
        pool = [
            c for c in candidates
            if c["structure_id"] not in used_ids
            and c["objective"] > target
        ]
    if not pool:
        return None
    return rng.choice(pool)


def build_memory_bundle_variant(
    generated_csv: str,
    archive_csv: str,
    compound: str,
    *,
    top_k: int = 3,
    worst_k: int = 3,
    structure_stage: str = "best_available",
    hard_negative_min_gap: float = 0.03,
    hard_negative_mode: HardNegativeMode = "paired_family",
    cluster_positives: bool = True,
    seed: int = 0,
) -> Dict[str, Any]:
    """Build a memory bundle with the requested ablation knobs.

    Returns a dict in the same shape as
    :func:`sun_eval.trajectory_memory.build_memory_bundle`; extra keys
    ``hard_negative_mode`` / ``cluster_positives`` are recorded for
    artefact-level traceability.
    """
    if hard_negative_mode not in {"none", "paired_family", "random_global"}:
        raise ValueError(
            f"Bad hard_negative_mode={hard_negative_mode!r}; expected "
            f"'none' | 'paired_family' | 'random_global'."
        )
    if hard_negative_mode == "paired_family" and not cluster_positives:
        log.warning(
            "[memory_variants] hard_negative_mode='paired_family' requires "
            "clustering to define families; falling back to 'random_global'."
        )
        hard_negative_mode = "random_global"

    candidates = load_candidates_from_elitesearch(
        generated_csv=generated_csv,
        archive_csv=archive_csv,
        structure_stage=structure_stage,
    )
    if not candidates:
        raise RuntimeError(
            "No valid EliteSearch candidates with finite e_above_hull were "
            "found in the provided CSVs."
        )

    matcher = StructureMatcher(
        primitive_cell=False, scale=True, attempt_supercell=False,
    )

    if cluster_positives:
        family_reps, used_ids = _select_diverse_positive_families(
            candidates=candidates, top_k=top_k, matcher=matcher,
        )
        families = _build_selected_family_summaries(
            candidates=candidates,
            selected_families=family_reps,
            matcher=matcher,
        )
    else:
        flat_positives, used_ids = _flat_top_k_positives(
            candidates=candidates, top_k=top_k,
        )
        families = _make_singleton_families(flat_positives)

    positives: List[Dict[str, Any]] = []
    positive_by_family: Dict[int, Dict[str, Any]] = {}
    for family in families:
        entry = _build_memory_entry(
            record=family["best_member"],
            label="positive",
            rank=len(positives) + 1,
            family=family,
        )
        positives.append(entry)
        positive_by_family[family["family_id"]] = entry
        used_ids.add(entry["structure_id"])

    negatives: List[Dict[str, Any]] = []
    if hard_negative_mode != "none" and worst_k > 0:
        rng = random.Random(seed)
        for family in families:
            if len(negatives) >= worst_k:
                break
            positive_entry = positive_by_family[family["family_id"]]
            if hard_negative_mode == "paired_family":
                if family["size"] <= 1:
                    candidate = None
                else:
                    candidate = _pick_same_family_hard_negative(
                        family=family,
                        positive_entry=positive_entry,
                        used_ids=used_ids,
                        min_objective_gap=hard_negative_min_gap,
                    )
            else:
                candidate = _pick_random_global_hard_negative(
                    candidates=candidates,
                    positive_entry=positive_entry,
                    used_ids=used_ids,
                    min_objective_gap=hard_negative_min_gap,
                    rng=rng,
                )
            if candidate is None:
                continue
            entry = _build_memory_entry(
                record=candidate,
                label="negative",
                rank=len(negatives) + 1,
                family=family,
                paired_positive=positive_entry,
            )
            negatives.append(entry)
            used_ids.add(entry["structure_id"])

    lessons = _build_trajectory_lessons(
        positives=positives, negatives=negatives,
        max_lessons=min(3, len(positives)),
    )

    objective_series = pd.Series([c["objective"] for c in candidates])
    family_summary = []
    for family in families:
        best_member = family["best_member"]
        family_summary.append({
            "family_id": family["family_id"],
            "size": family["size"],
            "best_objective": family["best_objective"],
            "best_e_hull_distance": family["best_e_hull_distance"],
            "best_structure_id": best_member["structure_id"],
            "best_iteration": best_member["iteration"],
            "best_reduced_formula": best_member["reduced_formula"],
        })

    return {
        "compound": compound,
        "source_generated_csv": str(generated_csv),
        "source_archive_csv": str(archive_csv),
        "structure_stage": structure_stage,
        "requested_top_k": top_k,
        "requested_worst_k": worst_k,
        "selected_top_k": len(positives),
        "selected_worst_k": len(negatives),
        "selected_lesson_k": len(lessons),
        "hard_negative_min_gap": hard_negative_min_gap,
        "hard_negative_mode": hard_negative_mode,
        "cluster_positives": cluster_positives,
        "selection_summary": {
            "num_records_eligible": len(candidates),
            "num_families": len(families),
            "candidate_pool_size_for_family_selection":
                min(len(candidates), max(200, top_k * 50)),
            "best_objective": float(objective_series.min()),
            "median_objective": float(objective_series.median()),
            "worst_objective": float(objective_series.max()),
        },
        "family_summary": family_summary,
        "top_examples": positives,
        "worst_examples": negatives,
        "trajectory_lessons": lessons,
    }
