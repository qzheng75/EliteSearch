"""Stability evaluation: PPD loading and CHGNet + no-correction E_hull."""
from __future__ import annotations

import gzip
import logging
import pickle

import numpy as np
from pymatgen.analysis.phase_diagram import PatchedPhaseDiagram
from pymatgen.core import Structure

from .ehull_calculator import EHullCalculator

log = logging.getLogger(__name__)


def load_ppd(ppd_path: str) -> PatchedPhaseDiagram:
    """Load a PatchedPhaseDiagram from a gzipped pickle file."""
    log.info(f"[ppd] Loading {ppd_path} …")
    with gzip.open(ppd_path, "rb") as f:
        ppd = pickle.load(f)
    if not isinstance(ppd, PatchedPhaseDiagram):
        raise TypeError(f"Expected PatchedPhaseDiagram, got {type(ppd).__name__}")
    log.info(f"[ppd] Loaded PatchedPhaseDiagram with {len(ppd.all_entries)} entries.")
    return ppd


def evaluate_stability(
    struct: Structure,
    ehull_calc: EHullCalculator,
    energy_fn,
) -> tuple[float, Structure | None]:
    """Relax with the supplied energy_fn and compute E_hull via EHullCalculator."""
    total_energy, relaxed_struct = energy_fn(struct)
    if np.isinf(total_energy) or np.isnan(total_energy):
        return np.inf, None
    se_list = [{
        "structure": relaxed_struct if relaxed_struct is not None else struct,
        "energy": total_energy,
    }]
    seh_list = ehull_calc.get_e_hull(se_list)
    return float(seh_list[0]["e_hull"]), relaxed_struct


def evaluate_stability_batch(
    structs: list[Structure],
    ehull_calc: EHullCalculator,
    batch_energy_fn,
) -> list[tuple[float, Structure | None]]:
    """Batched counterpart to :func:`evaluate_stability`.

    Runs one batched relax call on ``structs``, then one batched E_hull
    lookup on the survivors. Returns a list aligned with ``structs``; failed
    entries are ``(inf, None)``.
    """
    if not structs:
        return []

    energies = batch_energy_fn(structs)
    out: list[tuple[float, Structure | None]] = [
        (np.inf, None)
    ] * len(structs)

    live: list[tuple[int, Structure, float]] = []
    for i, (energy, relaxed) in enumerate(energies):
        if np.isinf(energy) or np.isnan(energy):
            continue
        s = relaxed if relaxed is not None else structs[i]
        live.append((i, s, float(energy)))

    if not live:
        return out

    se_list = [{"structure": s, "energy": e} for _, s, e in live]
    # EHullCalculator.get_e_hull sorts by e_hull internally; rebuild an
    # index → e_hull map by matching on identity rather than trusting order.
    seh_list = ehull_calc.get_e_hull(se_list)
    e_hull_by_id: dict[int, float] = {}
    for entry in seh_list:
        e_hull_by_id[id(entry["structure"])] = float(entry["e_hull"])

    for idx, s, _ in live:
        e_hull = e_hull_by_id.get(id(s))
        if e_hull is None:
            out[idx] = (np.inf, None)
            continue
        relaxed = energies[idx][1]
        out[idx] = (e_hull, relaxed)

    return out
