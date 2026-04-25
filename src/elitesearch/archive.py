"""Archive entry data class, warm-start loaders, and update policy."""
from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import numpy as np
from pymatgen.analysis.phase_diagram import PatchedPhaseDiagram
from pymatgen.analysis.structure_matcher import StructureMatcher
from pymatgen.core import Structure
from pymatgen.core.composition import Composition
from pymatgen.io.vasp.inputs import Poscar

from .fingerprint import structure_fingerprint

if TYPE_CHECKING:
    from .constraints import ConstraintSet

log = logging.getLogger(__name__)


def _formula_elements(formula: str) -> frozenset[str]:
    try:
        return frozenset(str(e) for e in Composition(formula).elements)
    except Exception:
        return frozenset()


class ArchiveEntry:
    __slots__ = (
        "struct", "relaxed_struct", "struct_str", "e_above_hull",
        "fingerprint", "iteration", "is_seed",
    )

    def __init__(
        self,
        struct: Structure,
        struct_str: str,
        e_above_hull: float,
        fingerprint: np.ndarray,
        iteration: int,
        is_seed: bool = False,
        relaxed_struct: Structure | None = None,
    ):
        self.struct = struct
        self.relaxed_struct = relaxed_struct
        self.struct_str = struct_str
        self.e_above_hull = e_above_hull
        self.fingerprint = fingerprint
        self.iteration = iteration
        self.is_seed = is_seed


def warm_start_archive(
    ppd: PatchedPhaseDiagram,
    target_composition: str,
    k_seeds: int = 5,
    constraints: "ConstraintSet | None" = None,
) -> list[ArchiveEntry]:
    """Seed archive from PPD with structures sharing elements with the target.

    When *constraints* are provided, seeds that satisfy them are prioritised.
    Exact-match seeds (same reduced composition as the target) are added
    first, then remaining slots are filled with subsystem seeds.  Within
    each tier, constraint-compliant entries are preferred over non-compliant.
    """
    target_els = _formula_elements(target_composition)
    target_reduced = Composition(target_composition).reduced_composition

    # Tier 0: exact-composition matches (highest priority).
    exact_compliant: list[tuple[float, Structure]] = []
    exact_fallback: list[tuple[float, Structure]] = []
    # Tier 1: subsystem structures.
    compliant: list[tuple[float, Structure]] = []
    fallback: list[tuple[float, Structure]] = []

    for entry in ppd.all_entries:
        if not hasattr(entry, "structure") or entry.structure is None:
            continue
        try:
            comp = entry.composition
            entry_els = frozenset(str(e) for e in comp.elements)
            if not entry_els or not entry_els.issubset(target_els):
                continue
            e_hull = float(ppd.get_e_above_hull(entry, allow_negative=True))
            is_exact = comp.reduced_composition == target_reduced
            if constraints is not None and not constraints.empty:
                ok, _ = constraints.validate(entry.structure)
                if is_exact:
                    (exact_compliant if ok else exact_fallback).append(
                        (e_hull, entry.structure)
                    )
                else:
                    (compliant if ok else fallback).append(
                        (e_hull, entry.structure)
                    )
            else:
                if is_exact:
                    exact_compliant.append((e_hull, entry.structure))
                else:
                    compliant.append((e_hull, entry.structure))
        except Exception:
            continue

    for lst in (exact_compliant, exact_fallback, compliant, fallback):
        lst.sort(key=lambda x: x[0])

    # Priority order: exact-compliant > exact-fallback > subsys-compliant > subsys-fallback
    ordered: list[tuple[float, Structure]] = []
    for pool in (exact_compliant, exact_fallback, compliant, fallback):
        remaining = k_seeds - len(ordered)
        if remaining <= 0:
            break
        ordered.extend(pool[:remaining])

    if not ordered:
        log.info("[warm-start] No suitable seed structures found in PPD.")
        return []

    seeds: list[ArchiveEntry] = []
    for e_hull, struct in ordered:
        try:
            struct_str = str(Poscar(struct))
        except Exception:
            continue
        fp = structure_fingerprint(struct)
        seeds.append(ArchiveEntry(struct, struct_str, e_hull, fp, iteration=0, is_seed=True))

    n_exact = min(len(exact_compliant) + len(exact_fallback), k_seeds)
    n_compliant = sum(
        1 for _, s in ordered
        if constraints is not None and not constraints.empty
        and constraints.validate(s)[0]
    )
    log.info(
        f"[warm-start] Loaded {len(seeds)} seed structures from PPD "
        f"({n_exact} exact-composition, {n_compliant} constraint-compliant)."
    )
    return seeds


def fetch_mp_warm_start(
    target_composition: str,
    k_seeds: int = 10,
    api_key: str | None = None,
    constraints: "ConstraintSet | None" = None,
) -> list[ArchiveEntry]:
    """Fetch seed structures from the Materials Project API by chemsys.

    When *constraints* are provided, compliant structures are prioritised.
    """
    try:
        from mp_api.client import MPRester
    except ImportError:
        log.warning("[mp-warm-start] mp_api not installed — skipping MP fetch.")
        return []

    target_comp = Composition(target_composition)
    target_els = sorted(str(e) for e in target_comp.elements)
    target_reduced = target_comp.reduced_composition
    chemsys = "-".join(target_els)

    log.info(f"[mp-warm-start] Querying MP for chemsys={chemsys} …")

    try:
        with MPRester(api_key) as mpr:
            docs = mpr.materials.summary.search(
                chemsys=chemsys,
                fields=["material_id", "structure", "energy_above_hull", "composition"],
            )
    except Exception as exc:
        log.warning(f"[mp-warm-start] MP API query failed: {exc}")
        return []

    if not docs:
        log.info("[mp-warm-start] No structures returned from MP.")
        return []

    # Tier 0: exact-composition matches (highest priority).
    exact_compliant: list[tuple[float, Structure]] = []
    exact_fallback: list[tuple[float, Structure]] = []
    # Tier 1: subsystem structures.
    compliant: list[tuple[float, Structure]] = []
    fallback: list[tuple[float, Structure]] = []

    for doc in docs:
        try:
            comp = doc.composition
            entry_els = frozenset(str(e) for e in comp.elements)
            if not entry_els.issubset(frozenset(target_els)):
                continue
            e_hull = float(doc.energy_above_hull) if doc.energy_above_hull is not None else float("inf")
            is_exact = comp.reduced_composition == target_reduced
            if constraints is not None and not constraints.empty:
                ok, _ = constraints.validate(doc.structure)
                if is_exact:
                    (exact_compliant if ok else exact_fallback).append(
                        (e_hull, doc.structure)
                    )
                else:
                    (compliant if ok else fallback).append(
                        (e_hull, doc.structure)
                    )
            else:
                if is_exact:
                    exact_compliant.append((e_hull, doc.structure))
                else:
                    compliant.append((e_hull, doc.structure))
        except Exception:
            continue

    for lst in (exact_compliant, exact_fallback, compliant, fallback):
        lst.sort(key=lambda x: x[0])

    # Priority order: exact-compliant > exact-fallback > subsys-compliant > subsys-fallback
    ordered: list[tuple[float, Structure]] = []
    for pool in (exact_compliant, exact_fallback, compliant, fallback):
        remaining = k_seeds - len(ordered)
        if remaining <= 0:
            break
        ordered.extend(pool[:remaining])

    seeds: list[ArchiveEntry] = []
    for e_hull, struct in ordered:
        try:
            struct_str = str(Poscar(struct))
        except Exception:
            continue
        fp = structure_fingerprint(struct)
        seeds.append(ArchiveEntry(struct, struct_str, e_hull, fp, iteration=0, is_seed=True))

    n_exact = min(len(exact_compliant) + len(exact_fallback), k_seeds)
    n_compliant = sum(
        1 for _, s in ordered
        if constraints is not None and not constraints.empty
        and constraints.validate(s)[0]
    )
    log.info(
        f"[mp-warm-start] Loaded {len(seeds)} seed structures from Materials Project "
        f"({n_exact} exact-composition, {n_compliant} constraint-compliant)."
    )
    return seeds


def archive_update(
    archive: list[ArchiveEntry],
    new_entries: list[ArchiveEntry],
    k: int,
    matcher: StructureMatcher,
) -> list[ArchiveEntry]:
    """Novelty-biased elite update: dedupe, sort by e_hull, evict seeds."""
    novel_new: list[ArchiveEntry] = []
    for ne in new_entries:
        ne_cmp = ne.relaxed_struct if ne.relaxed_struct is not None else ne.struct
        is_dup = False
        for ae in archive:
            ae_cmp = ae.relaxed_struct if ae.relaxed_struct is not None else ae.struct
            try:
                if matcher.fit(ne_cmp, ae_cmp):
                    is_dup = True
                    break
            except Exception:
                pass
        if not is_dup:
            novel_new.append(ne)

    all_entries = archive + novel_new

    def sort_key(e: ArchiveEntry) -> float:
        return e.e_above_hull + (1000.0 if e.is_seed else 0.0)

    all_entries.sort(key=sort_key)

    real_count = sum(1 for e in all_entries if not e.is_seed)
    if real_count >= k:
        all_entries = [e for e in all_entries if not e.is_seed]

    return all_entries[:k]
