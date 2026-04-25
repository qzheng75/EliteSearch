"""POSCAR assembly, parsing, and structure validation."""
from __future__ import annotations

from typing import TYPE_CHECKING, Optional

from pymatgen.core import Lattice, Structure
from pymatgen.core.composition import Composition
from pymatgen.io.vasp.inputs import Poscar

from .prompt import AtomSitesOnlyOutput, CrystalStructureOutput, SeedCell

if TYPE_CHECKING:
    from .constraints import ConstraintSet


def assemble_poscar(composition: str, s: CrystalStructureOutput) -> str:
    """Build a POSCAR string from the LLM's structured output.

    Groups atoms by element (POSCAR convention) while preserving the
    fractional coordinates the LLM supplied.
    """
    try:
        lattice = Lattice(
            [list(s.lattice_vector_a), list(s.lattice_vector_b), list(s.lattice_vector_c)]
        )
    except Exception as exc:
        raise ValueError(f"invalid lattice vectors: {exc}") from exc

    species = [site.element for site in s.atom_sites]
    coords = [[site.x, site.y, site.z] for site in s.atom_sites]
    if not species:
        raise ValueError("empty atom_sites")

    structure = Structure(lattice, species, coords, coords_are_cartesian=False)
    comment = (
        f"{composition} | sg={s.space_group_symbol} #{s.space_group_number}"
    )
    return str(Poscar(structure, comment=comment))


def assemble_poscar_from_sites(
    composition: str,
    seed_cell: SeedCell,
    sites: AtomSitesOnlyOutput,
) -> str:
    """Build a POSCAR string by merging a pre-filled cell with LLM-returned sites.

    Used for ``--template cell`` and ``--template cell+sg`` modes where the
    harness supplies the lattice (and optionally a space-group label) and
    the model only returns atom positions.
    """
    try:
        lattice = Lattice(
            [
                list(seed_cell.lattice_vector_a),
                list(seed_cell.lattice_vector_b),
                list(seed_cell.lattice_vector_c),
            ]
        )
    except Exception as exc:
        raise ValueError(f"invalid seed-cell lattice vectors: {exc}") from exc

    species = [site.element for site in sites.atom_sites]
    coords = [[site.x, site.y, site.z] for site in sites.atom_sites]
    if not species:
        raise ValueError("empty atom_sites")

    structure = Structure(lattice, species, coords, coords_are_cartesian=False)
    sg_bits: list[str] = []
    if seed_cell.space_group_symbol is not None:
        sg_bits.append(seed_cell.space_group_symbol)
    if seed_cell.space_group_number is not None:
        sg_bits.append(f"#{seed_cell.space_group_number}")
    sg_label = " ".join(sg_bits) if sg_bits else "templated"
    comment = f"{composition} | {sg_label} | template"
    return str(Poscar(structure, comment=comment))


def parse_poscar_string(poscar_str: str) -> Optional[Structure]:
    """Parse a POSCAR string into a pymatgen Structure. Returns None on failure."""
    try:
        return Poscar.from_str(poscar_str).structure
    except Exception:
        return None


def validate_structure(
    struct: Structure,
    target_composition: str,
    constraints: Optional["ConstraintSet"] = None,
) -> tuple[bool, str]:
    """Full validity check: base checks + constraints (hard reject).

    For callers that need to distinguish base failures from constraint
    failures, use :func:`validate_structure_base` and
    ``constraints.validate()`` separately.
    """
    ok, reason = validate_structure_base(struct, target_composition)
    if not ok:
        return False, reason

    if constraints is not None and not constraints.empty:
        ok, reason = constraints.validate(struct)
        if not ok:
            return False, reason

    return True, "ok"


def validate_structure_base(
    struct: Structure,
    target_composition: str,
) -> tuple[bool, str]:
    """Tier-1 + Tier-2 validity checks: composition and distances only.

    These are hard requirements that can never be relaxed (wrong formula
    or overlapping atoms make a structure physically meaningless). The
    POSCAR flow requires exactly one formula unit — supercells are rejected.
    """
    try:
        target_comp = Composition(target_composition)
        target_reduced = target_comp.reduced_composition
        struct_reduced = struct.composition.reduced_composition
        if target_reduced != struct_reduced:
            return False, f"composition mismatch: got {struct_reduced} want {target_reduced}"
        expected_natoms = int(sum(target_comp.values()))
        actual_natoms = struct.num_sites
        if actual_natoms != expected_natoms:
            return False, (
                f"supercell detected: got {actual_natoms} atoms but expected "
                f"{expected_natoms} for one formula unit of {target_comp.formula}. "
                f"List exactly {expected_natoms} atoms in the asymmetric unit."
            )
    except Exception as e:
        return False, f"composition parse error: {e}"

    try:
        min_dist = float("inf")
        for i in range(len(struct)):
            for j in range(i + 1, len(struct)):
                d = struct.get_distance(i, j)
                if d < min_dist:
                    min_dist = d
        if min_dist < 0.5:
            return False, f"overlapping atoms: min distance {min_dist:.3f} Å"
        if min_dist < 1.0:
            return False, f"suspiciously short bond: {min_dist:.3f} Å"
    except Exception as e:
        return False, f"distance check error: {e}"

    return True, "ok"
