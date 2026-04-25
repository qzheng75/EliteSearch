"""Class for calculating energy to the hull given structures."""

from __future__ import annotations

from typing import List, Dict, Any, Optional
import pickle
import gzip
from tqdm import tqdm

from pymatgen.core.structure import Structure
from pymatgen.entries.computed_entries import ComputedStructureEntry
from pymatgen.entries.compatibility import Compatibility
from pymatgen.analysis.phase_diagram import PatchedPhaseDiagram


class EHullCalculator:
    """Class for calculating energy to the hull given structures.

    Args:
        ppd_path: path to patched phase diagram as reference
            to calculate E_hull.
        apply_mp2020_correction: if True, each entry is passed through
            :class:`MaterialsProject2020Compatibility` before the E_hull
            lookup — required when the relaxer is a GGA-calibrated MLIP such
            as MatterSim whose raw energies are on the uncorrected MP scale
            while the supplied PPD already contains MP2020 corrections.
            CHGNet's own energies should remain uncorrected, so leave this
            False for the CHGNet path.
        energy_correction_scheme: override the compatibility object. If None
            and ``apply_mp2020_correction`` is True, defaults to
            ``MaterialsProject2020Compatibility()``. Ignored when
            ``apply_mp2020_correction`` is False.
    """
    def __init__(
        self,
        ppd_path: str,
        apply_mp2020_correction: bool = False,
        energy_correction_scheme: Optional[Compatibility] = None,
    ) -> None:
        """Initialize EHullCalculator with path to patched phase diagram."""
        print("Initialize EHullCalcul with patched phase diagram.")
        self.ppd_mp = self.load_gzip(ppd_path)
        self.apply_mp2020_correction = apply_mp2020_correction
        if apply_mp2020_correction and energy_correction_scheme is None:
            from pymatgen.entries.compatibility import MaterialsProject2020Compatibility
            energy_correction_scheme = MaterialsProject2020Compatibility()
        self.energy_correction_scheme = energy_correction_scheme

    def __call__(
        self,
        se_list: List[dict],
    ) -> List[dict]:
        """Get energy to the hull from list of dict containing structures
        and energy."""
        return self.get_e_hull(se_list)

    def get_e_hull(
        self,
        se_list: List[dict],
    ) -> List[dict]:
        """Get energy to the hull from list of dict containing structures
        and energy.

        Args:
            se_list: list of dict containing structures and energies.

        Returns:
            seh_list: list of dict containing structures, energies, and
            energies to the hull.
        """
        entries = self.build_up_entry(
            se_list,
            energy_correction_scheme=(
                self.energy_correction_scheme
                if self.apply_mp2020_correction
                else None
            ),
        )
        e_hull = self.compute_e_hull(entries, self.ppd_mp)

        seh_list = []
        for i, se_dict in enumerate(se_list):
            se_dict['e_hull'] = e_hull[i]
            seh_list.append(se_dict)

        seh_list = sorted(seh_list, key=lambda k: k['e_hull'])
        return seh_list

    @staticmethod
    def build_up_entry(
        se_list: List[dict],
        energy_correction_scheme: Optional[Compatibility] = None,
    ) -> List[ComputedStructureEntry]:
        """Build up the list of computed structure entries.

        When ``energy_correction_scheme`` is supplied, each entry is populated
        with the VASP-like metadata (``run_type``, ``hubbards``,
        ``potcar_symbols``, ``oxide_type``) that MP2020 inspects, then
        processed through the compatibility object so that
        :class:`~pymatgen.entries.computed_entries.ComputedStructureEntry.correction`
        is set before hull lookup.
        """
        entries = []
        for se_dict in se_list:
            structure = se_dict.get('structure')
            energy = se_dict.get('energy')
            if energy_correction_scheme is not None:
                entry = _build_mp_compatible_entry(structure, energy)
                energy_correction_scheme.process_entry(entry)
            else:
                entry = ComputedStructureEntry(structure=structure, energy=energy)
            entries.append(entry)
        return entries

    @staticmethod
    def compute_e_hull(
        entries: List[ComputedStructureEntry],
        ppd: PatchedPhaseDiagram,
    )  -> Dict[str, float]:
        """Compute energy to the hull for each entry."""
        if not isinstance(entries, list):
            raise TypeError(f'entries must be a list, but got {type(entries)}')
        if not isinstance(ppd, PatchedPhaseDiagram):
            raise TypeError(f'ppd must be a PatchedPhaseDiagram, but got {type(ppd)}')
        e_hull = []
        for entry in tqdm(entries):
            e_hull.append(ppd.get_e_above_hull(entry, allow_negative = True))
        return e_hull

    @staticmethod
    def load_gzip(gzip_path: str) -> Any:
        """Load gzip file (PatchedPhaseDiagram)."""
        if not isinstance(gzip_path, str):
            raise TypeError(f'gzip_path must be a string, but got {type(gzip_path)}')
        with gzip.open(gzip_path, 'rb') as f:
            data = pickle.load(f)
        return data

    def __repr__(self):
        return f'EHullCalculator(phase_diagram={self.ppd_mp})'


def _build_mp_compatible_entry(
    structure: Structure,
    energy: float,
    user_potcar_functional: str = "PBE",
) -> ComputedStructureEntry:
    """Construct a ComputedStructureEntry carrying the MPRelaxSet-derived
    metadata that :class:`MaterialsProject2020Compatibility` needs to decide
    which corrections apply.

    Ported from MatterGen's ``VasprunLike``
    (https://github.com/microsoft/mattergen/blob/main/mattergen/evaluation/utils/vasprunlike.py).
    The compatibility object reads ``run_type``, ``hubbards``,
    ``is_hubbard``, ``potcar_symbols`` from ``parameters`` and
    ``oxide_type`` from ``data`` to look up the per-species/run-type
    correction table.
    """
    import re

    from pymatgen.analysis.structure_analyzer import oxide_type
    from pymatgen.io.vasp.sets import MPRelaxSet

    mp_set = MPRelaxSet(
        structure,
        user_incar_settings={"KSPACING": 0.5},
        user_kpoints_settings=None,
    )

    potcar_symbols = [
        f"{user_potcar_functional.upper()} {sym}" for sym in mp_set.potcar_symbols
    ]

    if mp_set.incar.get("LDAU", False):
        symbols = [re.split(r"_", s.split()[1])[0] for s in potcar_symbols]
        us = mp_set.incar.get("LDAUU", [])
        js = mp_set.incar.get("LDAUJ", [])
        if len(js) != len(us):
            js = [0] * len(us)
        if len(us) == len(symbols):
            hubbards = {symbols[i]: us[i] - js[i] for i in range(len(symbols))}
        elif sum(us) == 0 and sum(js) == 0:
            hubbards = {}
        else:
            hubbards = {}
    else:
        hubbards = {}

    is_hubbard = len(hubbards) > 0 and sum(hubbards.values()) > 1e-8
    run_type = "GGA+U" if is_hubbard else "GGA"

    return ComputedStructureEntry(
        structure=structure,
        energy=energy,
        correction=0.0,
        parameters={
            "is_hubbard": is_hubbard,
            "hubbards": hubbards,
            "run_type": run_type,
            "potcar_symbols": potcar_symbols,
        },
        data={
            "oxide_type": oxide_type(structure),
            "aspherical": mp_set.incar.get("LASPH", False),
        },
    )
