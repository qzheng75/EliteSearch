"""DPP-based context selection (greedy MAP approximation)."""
from __future__ import annotations

import math

import numpy as np

from elitesearch.archive import ArchiveEntry
from elitesearch.fingerprint import cosine_similarity
from elitesearch.constraints import ConstraintSet


def dpp_select(
    archive: list[ArchiveEntry],
    n_demos: int,
    token_budget: int = 10000,
    tokens_per_demo: int = 800,
    reserve_tokens: int = 2000,
    current_iter: int = 1,
    seed_decay_rate: float = 0.7,
    constraints: "ConstraintSet | None" = None,
    constraint_boost: float = 2.0,
) -> list[ArchiveEntry]:
    """Greedy MAP approximation of DPP context selection.

    Selects up to `n_demos` entries from `archive` to maximise both quality
    (low e_above_hull) and diversity (dissimilar fingerprints).

    Quality: exp(-e_above_hull). Diversity: 1 - max cosine similarity to
    previously selected. Warm-start seeds receive a multiplicative penalty
    of ``exp(-seed_decay_rate * current_iter)``.

    When *constraints* are active, entries that satisfy all constraints
    receive a multiplicative *constraint_boost* to their quality score,
    steering the demos toward structures the LLM should emulate.

    If enough constraint-compliant entries exist (>= n_demos), non-compliant
    entries are filtered out entirely so all demos are positive examples.
    When compliant entries are scarce, an adaptive boost (up to 10x) is
    applied to make the few compliant entries much more likely to be selected.
    """
    if not archive:
        return []

    max_demos = min(n_demos, (token_budget - reserve_tokens) // tokens_per_demo)
    if max_demos <= 0:
        return []

    has_constraints = constraints is not None and not constraints.empty

    # --- Adaptive filtering / boosting based on compliant entry count ---
    if has_constraints:
        compliant_mask = [constraints.validate(e.struct)[0] for e in archive]
        n_compliant = sum(compliant_mask)

        if n_compliant >= max_demos:
            # Enough compliant entries — hard-filter to only show positive demos.
            archive = [e for e, ok in zip(archive, compliant_mask) if ok]
            # All entries are now compliant, so the boost is moot.
            effective_boost = 1.0
        else:
            # Few compliant entries — use an adaptive boost.
            # Scale from constraint_boost (when ~50% compliant) up to 10x
            # (when very few are compliant).
            if n_compliant > 0 and len(archive) > 0:
                compliant_frac = n_compliant / len(archive)
                # Boost increases as compliant fraction decreases:
                # frac=0.5 -> ~2x, frac=0.1 -> ~10x
                effective_boost = min(
                    max(constraint_boost, 1.0 / max(compliant_frac, 0.1)),
                    10.0,
                )
            else:
                effective_boost = constraint_boost
    else:
        effective_boost = 1.0

    seed_penalty = math.exp(-seed_decay_rate * current_iter)

    def _constraint_factor(entry: ArchiveEntry) -> float:
        if not has_constraints:
            return 1.0
        ok, _ = constraints.validate(entry.struct)
        return effective_boost if ok else 1.0

    quality = np.array([
        np.exp(-max(e.e_above_hull, 0.0))
        * (seed_penalty if e.is_seed else 1.0)
        * _constraint_factor(e)
        for e in archive
    ])

    selected_indices: list[int] = []
    selected_fps: list[np.ndarray] = []

    for _ in range(max_demos):
        best_idx = -1
        best_score = -np.inf

        for i, entry in enumerate(archive):
            if i in selected_indices:
                continue
            if selected_fps:
                sims = [cosine_similarity(entry.fingerprint, sfp) for sfp in selected_fps]
                diversity = 1.0 - max(sims)
            else:
                diversity = 1.0

            score = quality[i] * diversity
            if score > best_score:
                best_score = score
                best_idx = i

        if best_idx == -1:
            break
        selected_indices.append(best_idx)
        selected_fps.append(archive[best_idx].fingerprint)

    return [archive[i] for i in selected_indices]
