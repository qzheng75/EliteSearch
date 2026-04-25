"""Pydantic schemas and prompt construction for the LLM."""
from __future__ import annotations

from typing import TYPE_CHECKING, Literal

from pydantic import BaseModel, Field
from pymatgen.core.composition import Composition

if TYPE_CHECKING:
    from pymatgen.core import Structure

    from .archive import ArchiveEntry
    from .constraints import ConstraintSet


TemplateMode = Literal["none", "cell", "cell+sg"]


class PoscarAtomSite(BaseModel):
    """A single atom site in fractional (direct) coordinates."""
    element: str = Field(description="Element symbol, e.g. 'Na', 'Cl', 'Fe'")
    x: float = Field(description="Fractional coordinate x in [0, 1)")
    y: float = Field(description="Fractional coordinate y in [0, 1)")
    z: float = Field(description="Fractional coordinate z in [0, 1)")


class CrystalStructureOutput(BaseModel):
    """Structured POSCAR-style output from the LLM for a single crystal structure."""
    reasoning: str = Field(
        description="Brief reasoning for the chosen space group and structural parameters"
    )
    space_group_symbol: str = Field(
        description="Hermann-Mauguin space group symbol, e.g. 'Pm-3m', 'P63/mmc'"
    )
    space_group_number: int = Field(
        description="International space group number (1-230)"
    )
    lattice_vector_a: list[float] = Field(
        description="Lattice vector a as a 3-element list [ax, ay, az] in Angstroms"
    )
    lattice_vector_b: list[float] = Field(
        description="Lattice vector b as a 3-element list [bx, by, bz] in Angstroms"
    )
    lattice_vector_c: list[float] = Field(
        description="Lattice vector c as a 3-element list [cx, cy, cz] in Angstroms"
    )
    atom_sites: list[PoscarAtomSite] = Field(
        description=(
            "All atom sites in the unit cell, in fractional (direct) coordinates. "
            "List exactly one formula unit of atoms — no supercells."
        )
    )


class BatchStructureOutput(BaseModel):
    """A batch of crystal structures from the LLM."""
    structures: list[CrystalStructureOutput]


class AtomSitesOnlyOutput(BaseModel):
    """Sites-only output for template modes that pre-fill the cell.

    The lattice vectors (and, in cell+sg mode, the space group) are supplied
    by the harness as part of the prompt; the LLM only returns brief
    reasoning plus the atom list in fractional coordinates.
    """
    reasoning: str = Field(
        description="Brief reasoning for the chosen site assignments"
    )
    atom_sites: list[PoscarAtomSite] = Field(
        description=(
            "All atom sites in the unit cell, in fractional (direct) "
            "coordinates. List exactly one formula unit of atoms — no supercells."
        )
    )


class AtomSitesOnlyBatch(BaseModel):
    """A batch of sites-only outputs."""
    structures: list[AtomSitesOnlyOutput]


class SeedCell(BaseModel):
    """Pre-filled lattice (and optional space-group label) supplied to the LLM.

    ``source_formula`` / ``source_sg`` are informational — printed in the
    prompt so the model sees where the cell came from.
    """
    lattice_vector_a: list[float]
    lattice_vector_b: list[float]
    lattice_vector_c: list[float]
    space_group_symbol: str | None = None
    space_group_number: int | None = None
    source_formula: str | None = None
    source_sg: str | None = None


def _rescale_lattice_by_atom_count(
    matrix: list[list[float]],
    source_n_atoms: int,
    target_n_atoms: int,
) -> list[list[float]]:
    """Isotropically rescale a lattice so volume-per-atom stays constant."""
    if source_n_atoms <= 0 or target_n_atoms <= 0:
        return matrix
    scale = (target_n_atoms / source_n_atoms) ** (1.0 / 3.0)
    return [[v * scale for v in row] for row in matrix]


def seed_cell_from_demo(
    demo: "ArchiveEntry",
    target_composition: str,
    include_spacegroup: bool,
) -> SeedCell:
    """Build a SeedCell from an archive demo, rescaled to the target N atoms.

    The returned cell preserves the demo's shape (lattice-vector directions
    and ratios) but is isotropically rescaled so V/atom matches the demo.
    The space group is copied from the demo only when ``include_spacegroup``
    is True (used for ``--template cell+sg``).
    """
    matrix = [list(v) for v in demo.struct.lattice.matrix]
    source_n = demo.struct.num_sites
    target_n = int(sum(Composition(target_composition).values()))
    matrix = _rescale_lattice_by_atom_count(matrix, source_n, target_n)

    sg_sym: str | None = None
    sg_num: int | None = None
    if include_spacegroup:
        try:
            sg_sym, sg_num = demo.struct.get_space_group_info()
        except Exception:
            sg_sym, sg_num = None, None

    source_sg_label: str | None
    try:
        s, n = demo.struct.get_space_group_info()
        source_sg_label = f"{s} #{n}"
    except Exception:
        source_sg_label = None

    return SeedCell(
        lattice_vector_a=matrix[0],
        lattice_vector_b=matrix[1],
        lattice_vector_c=matrix[2],
        space_group_symbol=sg_sym,
        space_group_number=sg_num,
        source_formula=demo.struct.composition.reduced_formula,
        source_sg=source_sg_label,
    )


def _format_seed_cell(seed: SeedCell) -> str:
    """Render a SeedCell as a POSCAR-style block for the user prompt."""
    lines = ["  Lattice vectors (Å):"]
    for name, vec in (
        ("a", seed.lattice_vector_a),
        ("b", seed.lattice_vector_b),
        ("c", seed.lattice_vector_c),
    ):
        lines.append(
            f"    {name} = [{vec[0]:.5f}, {vec[1]:.5f}, {vec[2]:.5f}]"
        )
    if seed.space_group_symbol is not None or seed.space_group_number is not None:
        sg_bits: list[str] = []
        if seed.space_group_symbol is not None:
            sg_bits.append(seed.space_group_symbol)
        if seed.space_group_number is not None:
            sg_bits.append(f"#{seed.space_group_number}")
        lines.append("  Required space group: " + " ".join(sg_bits))
    provenance: list[str] = []
    if seed.source_formula is not None:
        provenance.append(f"shape taken from {seed.source_formula}")
    if seed.source_sg is not None:
        provenance.append(f"sg {seed.source_sg}")
    if provenance:
        lines.append("  (" + ", ".join(provenance) + ", rescaled to target atom count)")
    return "\n".join(lines)


def _format_cartesian_sites(struct: "Structure") -> str:
    """Format all atom sites as POSCAR-style direct coordinates."""
    lines = []
    for site in struct:
        sym = site.specie.symbol
        x, y, z = site.frac_coords
        lines.append(f"    {sym:2s} {x:.5f} {y:.5f} {z:.5f}")
    return "\n".join(lines)


def _format_lattice_vectors(struct: "Structure") -> str:
    """Format lattice vectors as three POSCAR-style rows."""
    matrix = struct.lattice.matrix
    rows = []
    for vec, name in zip(matrix, ("a", "b", "c")):
        rows.append(
            f"    {name} = [{vec[0]:.5f}, {vec[1]:.5f}, {vec[2]:.5f}]"
        )
    return "\n".join(rows)


def format_demo(
    entry: "ArchiveEntry",
    constraint_violation: str | None = None,
) -> str:
    """Format a single archive entry as a demonstration.

    Parameters
    ----------
    entry:
        The archive entry to format.
    constraint_violation:
        If not ``None``, this demo is labelled as a **negative example**
        with the given violation reason so the LLM learns what to avoid.
    """
    formula = entry.struct.composition.reduced_formula
    sg = entry.struct.get_space_group_info()
    base = (
        f"formula={formula}, "
        f"spacegroup={sg[0]} #{sg[1]}, "
        f"E_above_hull={entry.e_above_hull:.4f} eV/atom"
    )
    lattice = (
        "  Lattice vectors (Å):\n"
        + _format_lattice_vectors(entry.struct)
    )
    sites_header = "  Atom sites (element fract_x fract_y fract_z):"
    sites_block = _format_cartesian_sites(entry.struct)

    if constraint_violation is not None:
        return (
            f"NEGATIVE example — DOES NOT satisfy constraints ({base}):\n"
            f"{lattice}\n"
            f"{sites_header}\n{sites_block}\n"
            f"Violation: {constraint_violation}\n"
            f"DO NOT imitate this structure's violated properties."
        )
    return (
        f"Example structure ({base}):\n"
        f"{lattice}\n"
        f"{sites_header}\n{sites_block}"
    )


def build_prompt(
    composition: str,
    demos: list["ArchiveEntry"],
    batch_size: int,
    repetitive_structs: list[str] | None = None,
    constraint_instructions: str = "",
    constraints: "ConstraintSet | None" = None,
    template_mode: TemplateMode = "none",
    seed_cell: SeedCell | None = None,
) -> tuple[str, str]:
    """Build the (system, user) prompt for crystal structure generation.

    ``template_mode`` controls how much of the POSCAR the LLM must produce:

    * ``"none"`` — LLM emits the full structure (lattice + sites + SG).
    * ``"cell"`` — harness pre-fills the lattice via ``seed_cell``; LLM
      emits only atom sites.
    * ``"cell+sg"`` — harness pre-fills lattice + space group; LLM emits
      only atom sites, respecting the declared symmetry.
    """
    if template_mode != "none" and seed_cell is None:
        raise ValueError(
            f"template_mode={template_mode!r} requires a seed_cell."
        )
    comp = Composition(composition)
    formula_sum = comp.formula
    mw = comp.weight
    elements_str = ", ".join(str(e) for e in comp.elements)
    n_atoms_per_fu = int(sum(comp.values()))
    per_element_counts = ", ".join(
        f"{int(amt)} {el}" for el, amt in comp.items()
    )

    demo_block = ""
    if demos:
        demo_lines: list[str] = []
        for d in demos:
            violation: str | None = None
            if constraints is not None and not constraints.empty:
                ok, reason = constraints.validate(d.struct)
                if not ok:
                    violation = reason
            demo_lines.append(format_demo(d, constraint_violation=violation))

        seen_sgs = set()
        for d in demos:
            try:
                seen_sgs.add(d.struct.get_space_group_info()[0])
            except Exception:
                pass
        seen_sg_str = ", ".join(sorted(seen_sgs)) if seen_sgs else "none"

        sg_constrained = (
            constraints is not None
            and not constraints.empty
            and constraints.has_spacegroup_constraint
        )
        if sg_constrained:
            diversity_bullets = (
                "IMPORTANT — maximize structural DIVERSITY within the allowed "
                "space group(s):\n"
                "  • Use DIFFERENT Wyckoff site assignments and atomic arrangements\n"
                "    for each structure.\n"
                "  • Explore a wide range of lattice parameter ratios (c/a, b/a)\n"
                "    and absolute lattice parameter values.\n"
                "  • Vary coordination environments (e.g. tetrahedral, octahedral,\n"
                "    prismatic, layered, chain).\n"
                "  • Try different numbers of formula units (Z values) if compatible.\n"
                "  • Do NOT simply copy or perturb the examples — propose genuinely\n"
                "    novel atomic arrangements within the required symmetry."
            )
        else:
            diversity_bullets = (
                "IMPORTANT — maximize structural DIVERSITY in your proposals:\n"
                "  • Each of your structures MUST use a DIFFERENT space group from the others\n"
                "    AND from those listed above.\n"
                "  • Vary coordination environments (e.g. tetrahedral, octahedral, prismatic).\n"
                "  • Explore a wide range of lattice parameter ratios (c/a, b/a).\n"
                "  • Consider both high-symmetry (cubic, hexagonal) and lower-symmetry\n"
                "    (monoclinic, triclinic, orthorhombic) options.\n"
                "  • Do NOT simply copy or perturb the examples — propose genuinely novel\n"
                "    structural motifs."
            )

        demo_block = (
            "\n\nHere are example structures from the same chemical space "
            "(some may be marked as NEGATIVE examples that violate constraints — "
            "learn from their energy/lattice but avoid their violated properties):\n"
            + "\n".join(f"  [{i+1}] {line}" for i, line in enumerate(demo_lines))
            + f"\n\nThe above examples use space groups: {seen_sg_str}.\n"
            + diversity_bullets
        )

    repetitive_block = ""
    if repetitive_structs:
        recent_reps = repetitive_structs[-5:]
        rep_summaries = []
        for i, s in enumerate(recent_reps):
            rep_summaries.append(f"  [R{i+1}]\n{s.strip()[:300]}")
        repetitive_block = (
            "\n\nWARNING — The following structures were previously generated but "
            "after relaxation they collapsed to structures already in the archive. "
            "Do NOT propose structures similar to these — they are WASTED attempts:\n"
            + "\n".join(rep_summaries)
            + "\nGenerate structures that are structurally DISTINCT from the above."
        )

    if template_mode == "none":
        system_prompt = (
            "You are an expert computational materials scientist specialising in "
            "crystal structure prediction. Your task is to propose plausible crystal "
            "structures for a given composition that are likely to be thermodynamically "
            "stable (low energy above the convex hull).\n\n"
            "You will output structures in POSCAR-style form: three explicit lattice "
            "vectors (each a length-3 list of Cartesian components in Å) plus a list "
            "of atom sites in fractional (direct) coordinates.\n\n"
            "Rules:\n"
            "1. The composition is FIXED — do not change the stoichiometry.\n"
            "2. Choose space groups and lattice vectors consistent with known crystal "
            "   chemistry for the given elements. The declared space_group_symbol / "
            "   space_group_number is informational — the lattice vectors and atom "
            "   sites you provide are the sole source of truth for the structure.\n"
            "3. Fractional coordinates must be in [0, 1). No two atoms may be closer "
            "   than 1.5 Å.\n"
            "4. Generate diverse structures — different space groups, different "
            "   coordination environments.\n"
            "5. Provide lattice_vector_a, lattice_vector_b, lattice_vector_c as "
            "   three-element lists of floats (Cartesian components in Å).\n"
            "6. In atom_sites, list every atom in the unit cell explicitly as "
            "   {element, x, y, z}. Do NOT apply any implicit symmetry — the three "
            "   vectors plus the listed atoms fully define the cell.\n"
            "7. CRITICAL — do NOT generate a supercell. List exactly ONE formula unit "
            "   of atoms in atom_sites. For example, if the composition is BiF4, "
            "   list exactly 1 Bi + 4 F = 5 atoms total."
            + constraint_instructions
        )
    else:
        sg_rule = ""
        if template_mode == "cell+sg":
            sg_rule = (
                "\n4. The pre-filled SPACE GROUP is binding — atom positions you "
                "   propose must be consistent with that symmetry."
            )
        system_prompt = (
            "You are an expert computational materials scientist specialising in "
            "crystal structure prediction. You are given a PARTIAL POSCAR (a "
            "'template'): the lattice vectors"
            + (" and the space group" if template_mode == "cell+sg" else "")
            + " are already fixed by the user. Your job is to fill in the atom "
            "sites in fractional (direct) coordinates so the resulting structure "
            "is plausible and thermodynamically competitive for the given "
            "composition.\n\n"
            "Rules:\n"
            "1. The composition is FIXED — do not change the stoichiometry.\n"
            "2. Do NOT modify the pre-filled lattice vectors"
            + (" or space group" if template_mode == "cell+sg" else "")
            + ". You will not output them; the harness uses the pre-filled values.\n"
            "3. Fractional coordinates must be in [0, 1). No two atoms may be "
            "   closer than 1.5 Å in the given cell."
            + sg_rule
            + "\n5. List every atom in the unit cell explicitly as "
            "{element, x, y, z}. Do NOT rely on implicit symmetry expansion — "
            "the sites you list are taken verbatim.\n"
            "6. CRITICAL — do NOT generate a supercell. List exactly ONE formula "
            "   unit of atoms."
            + constraint_instructions
        )

    seed_block = ""
    if seed_cell is not None:
        seed_block = (
            "\n\n=== PRE-FILLED POSCAR TEMPLATE (DO NOT MODIFY) ===\n"
            + _format_seed_cell(seed_cell)
            + "\nFill only the atom sites. Use this exact cell for every "
            "structure in the batch."
        )

    if template_mode == "none":
        output_instruction = (
            f"Return exactly {batch_size} structures in the JSON schema provided."
        )
    else:
        output_instruction = (
            f"Return exactly {batch_size} sites-only completions in the JSON "
            "schema provided. Each completion contains only `reasoning` and "
            "`atom_sites` — the cell"
            + (" and space group" if template_mode == "cell+sg" else "")
            + " come from the pre-filled template above."
        )

    user_prompt = (
        f"Generate {batch_size} distinct crystal structures for composition: {composition}\n\n"
        f"Fixed composition details:\n"
        f"  Formula sum:    {formula_sum}\n"
        f"  Molecular weight: {mw:.3f} g/mol\n"
        f"  Elements present: {elements_str}\n"
        f"  Atoms per formula unit: {n_atoms_per_fu} ({per_element_counts})\n"
        f"  You MUST list exactly {n_atoms_per_fu} atoms in atom_sites — no supercells."
        f"{seed_block}"
        f"{demo_block}"
        f"{repetitive_block}\n\n"
        f"{output_instruction}"
    )

    return system_prompt, user_prompt
