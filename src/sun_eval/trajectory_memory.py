"""Family-based in-context memory for CSP, ported from
``MatLLMEvo-ICL/src/utils/trajectory_memory.py`` and adapted to the
EliteSearch CSV schema.

Upstream operated on a MatLLMEvo-ICL ``trajectory.jsonl`` with a rich
record schema (``passes_target_filter``, ``objective``,
``selected_for_next_population``, ``parent_structure_ids``, ...). Most of
those fields don't exist in EliteSearch's
``results_all_generated.csv`` / ``results_archive.csv``, so the input
layer is rewired:

* Each CSV row is loaded into a ``candidate`` dict carrying the pre-relax
  structure (``structure_json``), the post-relax structure
  (``relaxed_structure_json``), and ``e_above_hull``.
* ``e_above_hull`` plays the role of both ``objective`` and
  ``e_hull_distance``.
* Rows are filtered to ``valid == True`` and finite ``e_above_hull``
  (analogous to upstream's ``evaluated & valid &
  passes_target_filter``).

The *selection logic* is preserved verbatim in spirit:

1. Cluster candidates into "families" via ``StructureMatcher`` on the
   chosen (post-relax preferred) structure.
2. Pick ``top_k`` *diverse* family anchors — one low-energy
   representative per structurally distinct basin.
3. For each anchor, pick a same-family *hard negative*: a higher-energy
   member of the same basin with at least ``hard_negative_min_gap`` gap.
4. Build short "trajectory lessons" contrasting positive/negative pairs,
   pointing at the pre→post-relax geometry delta.

``ref-1shot`` mode, ``config.py`` prompt templates, and
``data_loader`` are intentionally omitted — this port targets
zero-shot-style memory consumption only.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import pandas as pd
from pymatgen.analysis.structure_matcher import StructureMatcher
from pymatgen.core.structure import Structure

log = logging.getLogger(__name__)


# ── Input layer: load EliteSearch CSV rows → candidate dicts ────────────────

def _structure_from_json_cell(cell: Any) -> Optional[Structure]:
    if cell is None or (isinstance(cell, float) and pd.isna(cell)):
        return None
    if not isinstance(cell, str) or not cell.strip():
        return None
    try:
        return Structure.from_dict(json.loads(cell))
    except Exception:
        return None


def _as_float(value: Any) -> Optional[float]:
    if value is None or value == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _as_int(value: Any) -> Optional[int]:
    if value is None or value == "":
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _as_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in {"true", "1", "yes"}
    return bool(value)


def _structure_to_poscar_str(structure: Structure, precision: int = 6) -> str:
    """Serialize a Structure to a compact POSCAR-style string for the prompt."""
    fmt = f"{{:.{precision}f}}"
    species_counts: List[Tuple[str, int]] = []
    for site in structure:
        sp = site.species_string
        if species_counts and species_counts[-1][0] == sp:
            species_counts[-1] = (sp, species_counts[-1][1] + 1)
        else:
            species_counts.append((sp, 1))
    species = [sp for sp, _ in species_counts]
    counts = [c for _, c in species_counts]
    lines = [
        " ".join(f"{sp}{c}" for sp, c in species_counts),
        "1.0",
    ]
    for row in structure.lattice.matrix:
        lines.append("  " + " ".join(fmt.format(x) for x in row))
    lines.append(" ".join(species))
    lines.append(" ".join(str(c) for c in counts))
    lines.append("direct")
    for site in structure:
        coords = " ".join(fmt.format(x) for x in site.frac_coords)
        lines.append(f"   {coords} {site.species_string}")
    return "\n".join(lines)


def load_candidates_from_elitesearch(
    generated_csv: str,
    archive_csv: str,
    structure_stage: str = "best_available",
) -> List[Dict[str, Any]]:
    """Load candidate records from EliteSearch result CSVs.

    Each candidate carries both the pre-relax and post-relax structure
    (when available) plus a "chosen" structure that selection logic
    operates on, per ``structure_stage``:

    * ``post_relax`` — prefer relaxed; skip rows without a relaxed structure.
    * ``pre_relax`` — always use the pre-relax structure.
    * ``best_available`` — prefer relaxed, fall back to pre-relax.
    """
    if structure_stage not in {"post_relax", "pre_relax", "best_available"}:
        raise ValueError(f"Unsupported structure_stage={structure_stage}")

    candidates: List[Dict[str, Any]] = []

    def _collect(path: str, source: str) -> None:
        df = pd.read_csv(path)
        if "valid" in df.columns:
            df = df[df["valid"].apply(_as_bool)]
        if "e_above_hull" in df.columns:
            df = df[df["e_above_hull"].apply(
                lambda v: _as_float(v) is not None and _as_float(v) < 1e10
            )]
        for _, row in df.iterrows():
            pre = _structure_from_json_cell(row.get("structure_json"))
            post = _structure_from_json_cell(row.get("relaxed_structure_json"))
            if structure_stage == "pre_relax":
                chosen, chosen_stage = pre, "pre_relax"
            elif structure_stage == "post_relax":
                chosen, chosen_stage = post, "post_relax"
            else:  # best_available
                if post is not None:
                    chosen, chosen_stage = post, "post_relax"
                else:
                    chosen, chosen_stage = pre, "pre_relax"
            if chosen is None:
                continue
            objective = _as_float(row.get("e_above_hull"))
            if objective is None:
                continue
            candidates.append({
                "structure_id": len(candidates),
                "source": source,
                "iteration": _as_int(row.get("iteration")),
                "objective": objective,
                "e_hull_distance": objective,
                "reduced_formula": chosen.composition.reduced_formula,
                "pre_relax_structure": pre,
                "post_relax_structure": post,
                "chosen_structure_obj": chosen,
                "chosen_structure_stage": chosen_stage,
                "chosen_structure_text": _structure_to_poscar_str(chosen),
                "pre_relax_structure_text": (
                    _structure_to_poscar_str(pre) if pre is not None else ""
                ),
                "post_relax_structure_text": (
                    _structure_to_poscar_str(post) if post is not None else ""
                ),
            })

    _collect(generated_csv, "generated")
    _collect(archive_csv, "archive")

    log.info(
        f"Loaded {len(candidates)} candidate records "
        f"(structure_stage={structure_stage})."
    )
    return candidates


# ── Family clustering via StructureMatcher ──────────────────────────────────

def _positive_sort_key(record: Dict[str, Any]) -> Tuple[float, int]:
    return (
        record["objective"],
        record["iteration"] if record["iteration"] is not None else 10**9,
    )


def _negative_sort_key(
    record: Dict[str, Any], target_objective: float,
) -> Tuple[float, float, int]:
    return (
        max(record["objective"] - target_objective, 0.0),
        record["objective"],
        record["iteration"] if record["iteration"] is not None else 10**9,
    )


def _select_diverse_positive_families(
    candidates: Sequence[Dict[str, Any]],
    top_k: int,
    matcher: StructureMatcher,
) -> Tuple[List[Dict[str, Any]], set]:
    """Greedy selection of structurally-diverse low-energy anchors.

    Mirrors the upstream two-pass algorithm: scan a bounded pool first
    (most stable ``max(200, top_k * 50)``) for speed, then fall through
    to the rest of the list only if we still need more families.
    """
    sorted_candidates = sorted(candidates, key=_positive_sort_key)
    pool_size = min(len(sorted_candidates), max(200, top_k * 50))
    selected_families: List[Dict[str, Any]] = []
    used_ids: set = set()

    def _try_add(candidate: Dict[str, Any]) -> None:
        sid = candidate["structure_id"]
        if sid in used_ids:
            return
        for family in selected_families:
            try:
                if matcher.fit(candidate["chosen_structure_obj"],
                               family["representative_structure"]):
                    return
            except Exception:
                continue
        family_id = len(selected_families)
        selected_families.append({
            "family_id": family_id,
            "representative_structure": candidate["chosen_structure_obj"],
            "best_member": candidate,
        })
        used_ids.add(sid)

    for candidate in sorted_candidates[:pool_size]:
        if len(selected_families) >= top_k:
            break
        _try_add(candidate)

    for candidate in sorted_candidates[pool_size:]:
        if len(selected_families) >= top_k:
            break
        _try_add(candidate)

    return selected_families, used_ids


def _collect_family_members(
    candidates: Sequence[Dict[str, Any]],
    family: Dict[str, Any],
    matcher: StructureMatcher,
) -> List[Dict[str, Any]]:
    members: List[Dict[str, Any]] = []
    representative = family["representative_structure"]
    for candidate in candidates:
        try:
            if matcher.fit(candidate["chosen_structure_obj"], representative):
                members.append(candidate)
        except Exception:
            continue
    members.sort(key=_positive_sort_key)
    return members


def _build_selected_family_summaries(
    candidates: Sequence[Dict[str, Any]],
    selected_families: Sequence[Dict[str, Any]],
    matcher: StructureMatcher,
) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for family in selected_families:
        members = _collect_family_members(candidates, family, matcher)
        best_member = members[0] if members else family["best_member"]
        out.append({
            "family_id": family["family_id"],
            "representative_structure": family["representative_structure"],
            "best_member": best_member,
            "members": members,
            "size": len(members),
            "best_objective": best_member["objective"],
            "best_e_hull_distance": best_member["e_hull_distance"],
        })
    return out


def _pick_same_family_hard_negative(
    family: Dict[str, Any],
    positive_entry: Dict[str, Any],
    used_ids: set,
    min_objective_gap: float,
) -> Optional[Dict[str, Any]]:
    target_objective = positive_entry["objective"]
    above_gap: List[Dict[str, Any]] = []
    above_any: List[Dict[str, Any]] = []
    for member in family["members"]:
        sid = member["structure_id"]
        if sid in used_ids:
            continue
        if member["objective"] > target_objective:
            above_any.append(member)
            if member["objective"] > target_objective + min_objective_gap:
                above_gap.append(member)
    pool = above_gap or above_any
    if not pool:
        return None
    pool.sort(key=lambda r: _negative_sort_key(r, target_objective))
    return pool[0]


# ── Memory entries + lessons ────────────────────────────────────────────────

def _build_memory_entry(
    record: Dict[str, Any],
    label: str,
    rank: int,
    family: Dict[str, Any],
    paired_positive: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    role = "diverse_family_anchor" if label == "positive" else "hard_negative"
    objective = record["objective"]
    objective_gap = None
    paired_positive_id = None
    if label == "positive":
        summary = (
            f"Low-energy anchor from family F{family['family_id']} with "
            f"E_above_hull {objective:.6f} eV/atom after relaxation."
        )
    else:
        if paired_positive is not None:
            objective_gap = objective - paired_positive["objective"]
            paired_positive_id = paired_positive.get("structure_id")
        if objective_gap is None:
            summary = (
                f"Higher-energy rejection from family F{family['family_id']} "
                f"with E_above_hull {objective:.6f} eV/atom."
            )
        else:
            summary = (
                f"Hard negative from family F{family['family_id']}; "
                f"E_above_hull is worse than the paired anchor by "
                f"{objective_gap:.6f} eV/atom."
            )
    return {
        "memory_label": label,
        "memory_role": role,
        "memory_rank": rank,
        "structure_id": record["structure_id"],
        "source": record["source"],
        "iteration": record["iteration"],
        "objective": objective,
        "e_hull_distance": record["e_hull_distance"],
        "reduced_formula": record["reduced_formula"],
        "chosen_structure_stage": record["chosen_structure_stage"],
        "chosen_structure_text": record["chosen_structure_text"],
        "pre_relax_structure_text": record["pre_relax_structure_text"],
        "post_relax_structure_text": record["post_relax_structure_text"],
        "pre_relax_structure_obj": record["pre_relax_structure"],
        "post_relax_structure_obj": record["post_relax_structure"],
        "chosen_structure_obj": record["chosen_structure_obj"],
        "family_id": family["family_id"],
        "family_size": family["size"],
        "family_best_objective": family["best_objective"],
        "family_best_e_hull_distance": family["best_e_hull_distance"],
        "paired_positive_structure_id": paired_positive_id,
        "objective_gap_vs_paired_positive": objective_gap,
        "summary": summary,
    }


def _build_trajectory_lessons(
    positives: Sequence[Dict[str, Any]],
    negatives: Sequence[Dict[str, Any]],
    max_lessons: int = 3,
) -> List[Dict[str, Any]]:
    negatives_by_family = {entry["family_id"]: entry for entry in negatives}
    lessons: List[Dict[str, Any]] = []
    for positive in positives:
        if len(lessons) >= max_lessons:
            break
        negative = negatives_by_family.get(positive["family_id"])
        summary = (
            f"Family F{positive['family_id']} contains a low-energy basin "
            f"with relaxed E_above_hull {positive['objective']:.6f} eV/atom."
        )
        if negative is not None:
            gap = negative["objective"] - positive["objective"]
            summary += (
                f" A structurally related hard negative in the same family "
                f"is worse by {gap:.6f} eV/atom; use the contrast to infer "
                f"which distortions survive relaxation."
            )
        else:
            summary += (
                " Compare the pre-relax to post-relax geometry to see "
                "which distortions survive relaxation."
            )
        lessons.append({
            "lesson_rank": len(lessons) + 1,
            "family_id": positive["family_id"],
            "family_size": positive["family_size"],
            "summary": summary,
            "positive": positive,
            "negative": negative,
        })
    return lessons


# ── Bundle API ──────────────────────────────────────────────────────────────

def build_memory_bundle(
    generated_csv: str,
    archive_csv: str,
    compound: str,
    top_k: int = 3,
    worst_k: int = 3,
    structure_stage: str = "best_available",
    hard_negative_min_gap: float = 0.03,
) -> Dict[str, Any]:
    """Select diverse positive family anchors, same-family hard negatives,
    and short trajectory lessons from EliteSearch output CSVs."""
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
    selected_family_reps, used_ids = _select_diverse_positive_families(
        candidates=candidates, top_k=top_k, matcher=matcher,
    )
    families = _build_selected_family_summaries(
        candidates=candidates,
        selected_families=selected_family_reps,
        matcher=matcher,
    )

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
    for family in families:
        if len(negatives) >= worst_k:
            break
        positive_entry = positive_by_family[family["family_id"]]
        candidate = _pick_same_family_hard_negative(
            family=family,
            positive_entry=positive_entry,
            used_ids=used_ids,
            min_objective_gap=hard_negative_min_gap,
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


# ── Persistence ─────────────────────────────────────────────────────────────

def _strip_runtime_objs(entry: Dict[str, Any]) -> Dict[str, Any]:
    """Return a JSON-serialisable copy of a memory entry."""
    out = {k: v for k, v in entry.items() if not k.endswith("_obj")}
    for key in ("pre_relax_structure_obj", "post_relax_structure_obj",
                "chosen_structure_obj"):
        struct: Optional[Structure] = entry.get(key)
        if struct is not None:
            out[key.replace("_obj", "_json")] = json.dumps(struct.as_dict())
    return out


def write_memory_bundle(bundle: Dict[str, Any], output_dir: str) -> None:
    """Persist the memory bundle to JSON + flat CSV artefacts."""
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    serialisable = dict(bundle)
    serialisable["top_examples"] = [
        _strip_runtime_objs(e) for e in bundle.get("top_examples", [])
    ]
    serialisable["worst_examples"] = [
        _strip_runtime_objs(e) for e in bundle.get("worst_examples", [])
    ]
    serialisable["trajectory_lessons"] = [
        {
            **{k: v for k, v in lesson.items() if k not in {"positive", "negative"}},
            "positive": _strip_runtime_objs(lesson["positive"]),
            "negative": (
                _strip_runtime_objs(lesson["negative"])
                if lesson.get("negative") else None
            ),
        }
        for lesson in bundle.get("trajectory_lessons", [])
    ]
    with open(output_path / "memory_examples.json", "w") as f:
        json.dump(serialisable, f, indent=2)

    flat_rows = []
    for key in ("top_examples", "worst_examples"):
        for example in bundle.get(key, []):
            flat_rows.append({
                "memory_label": example["memory_label"],
                "memory_role": example["memory_role"],
                "memory_rank": example["memory_rank"],
                "family_id": example["family_id"],
                "family_size": example["family_size"],
                "structure_id": example["structure_id"],
                "iteration": example["iteration"],
                "objective": example["objective"],
                "e_hull_distance": example["e_hull_distance"],
                "chosen_structure_stage": example["chosen_structure_stage"],
                "objective_gap_vs_paired_positive":
                    example.get("objective_gap_vs_paired_positive"),
                "summary": example["summary"],
            })
    pd.DataFrame(flat_rows).to_csv(output_path / "memory_examples.csv", index=False)

    lesson_rows = []
    for lesson in bundle.get("trajectory_lessons", []):
        lesson_rows.append({
            "lesson_rank": lesson["lesson_rank"],
            "family_id": lesson["family_id"],
            "family_size": lesson["family_size"],
            "positive_structure_id": lesson["positive"]["structure_id"],
            "positive_objective": lesson["positive"]["objective"],
            "negative_structure_id": (
                lesson["negative"]["structure_id"]
                if lesson.get("negative") else None
            ),
            "negative_objective": (
                lesson["negative"]["objective"]
                if lesson.get("negative") else None
            ),
            "summary": lesson["summary"],
        })
    pd.DataFrame(lesson_rows).to_csv(
        output_path / "trajectory_lessons.csv", index=False,
    )


# ── Rendering ───────────────────────────────────────────────────────────────

def _render_memory_example(
    example: Dict[str, Any], fmt: str, include_pre_relax: bool,
) -> str:
    lines = [
        f"[{example['memory_label'].upper()} {example['memory_rank']} "
        f"| FAMILY F{example['family_id']}]",
        f"Role: {example['memory_role']}",
        f"Source: {example['source']}, iteration: {example['iteration']}",
        f"E_above_hull: {example['objective']:.6f} eV/atom",
        f"Family size: {example['family_size']}, "
        f"family best: {example['family_best_objective']:.6f} eV/atom",
        f"Summary: {example['summary']}",
    ]
    if example.get("objective_gap_vs_paired_positive") is not None:
        lines.append(
            f"Gap vs paired anchor: "
            f"{example['objective_gap_vs_paired_positive']:.6f} eV/atom"
        )
    if include_pre_relax and example.get("pre_relax_structure_text"):
        lines.extend([
            f"Pre-relax ({fmt}):",
            f"```{fmt}",
            example["pre_relax_structure_text"],
            "```",
        ])
    stage_label = example["chosen_structure_stage"].replace("_", "-").title()
    lines.extend([
        f"{stage_label} ({fmt}):",
        f"```{fmt}",
        example["chosen_structure_text"],
        "```",
    ])
    return "\n".join(lines)


def _render_trajectory_lesson(lesson: Dict[str, Any], fmt: str) -> str:
    positive = lesson["positive"]
    negative = lesson.get("negative")
    lines = [
        f"[LESSON {lesson['lesson_rank']} | FAMILY F{lesson['family_id']}]",
        f"Family size: {lesson['family_size']}",
        f"Summary: {lesson['summary']}",
        f"Positive anchor structure_id={positive['structure_id']} "
        f"E_above_hull={positive['objective']:.6f} eV/atom",
    ]
    if positive.get("pre_relax_structure_text"):
        lines.extend([
            f"Positive proposal before relaxation ({fmt}):",
            f"```{fmt}",
            positive["pre_relax_structure_text"],
            "```",
        ])
    if positive.get("post_relax_structure_text"):
        lines.extend([
            f"Positive relaxed outcome ({fmt}):",
            f"```{fmt}",
            positive["post_relax_structure_text"],
            "```",
        ])
    if negative:
        lines.append(
            f"Hard negative structure_id={negative['structure_id']} "
            f"E_above_hull={negative['objective']:.6f} eV/atom"
        )
        if negative.get("pre_relax_structure_text"):
            lines.extend([
                f"Hard negative proposal before relaxation ({fmt}):",
                f"```{fmt}",
                negative["pre_relax_structure_text"],
                "```",
            ])
        if negative.get("post_relax_structure_text"):
            lines.extend([
                f"Hard negative relaxed outcome ({fmt}):",
                f"```{fmt}",
                negative["post_relax_structure_text"],
                "```",
            ])
    return "\n".join(lines)


def render_memory_block(
    bundle: Dict[str, Any],
    fmt: str = "poscar",
    include_pre_relax: bool = False,
) -> str:
    """Render the memory bundle into a prompt-ready text block."""
    lines = [
        f"Target composition: {bundle['compound']}",
        f"Eligible records: {bundle['selection_summary']['num_records_eligible']}",
        f"Identified structure families: "
        f"{bundle['selection_summary']['num_families']}",
        "Family overview:",
    ]
    for family in bundle.get("family_summary", []):
        lines.append(
            f"- FAMILY F{family['family_id']}: size={family['size']}, "
            f"best_objective={family['best_objective']:.6f} eV/atom, "
            f"best_structure_id={family['best_structure_id']}"
        )

    lines.extend(["", "Diverse positive family anchors:"])
    for example in bundle.get("top_examples", []):
        lines.extend(["", _render_memory_example(example, fmt, include_pre_relax)])

    lines.extend(["", "Structurally related hard negatives:"])
    for example in bundle.get("worst_examples", []):
        lines.extend(["", _render_memory_example(example, fmt, include_pre_relax)])

    if bundle.get("trajectory_lessons"):
        lines.extend(["", "Trajectory lessons (proposal -> relaxation -> score):"])
        for lesson in bundle.get("trajectory_lessons", []):
            lines.extend(["", _render_trajectory_lesson(lesson, fmt)])

    return "\n".join(lines).strip()


def collect_memory_structure_pool(bundle: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Return memory structures as runtime objects for similarity checking."""
    pool: List[Dict[str, Any]] = []
    seen = set()
    for key in ("top_examples", "worst_examples"):
        for example in bundle.get(key, []):
            sid = example.get("structure_id")
            if sid in seen:
                continue
            structure = example.get("chosen_structure_obj")
            if structure is None:
                continue
            pool.append({
                "source_type": f"memory_{example['memory_label']}",
                "source_id": sid,
                "family_id": example.get("family_id"),
                "structure": structure,
                "summary": example.get("summary", ""),
            })
            seen.add(sid)
    return pool
