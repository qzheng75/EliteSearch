"""EliteSearch: Evolutionary ICL crystal structure search."""
from .archive import ArchiveEntry, warm_start_archive, fetch_mp_warm_start, archive_update
from .poscar import (
    assemble_poscar,
    assemble_poscar_from_sites,
    parse_poscar_string,
    validate_structure,
    validate_structure_base,
)
from .constraints import (
    CategoricalConstraint,
    ConstraintSet,
    LatticeTypeConstraint,
    QuantitativeConstraint,
    SpaceGroupConstraint,
)
from .fingerprint import (
    structure_fingerprint,
    cosine_similarity,
    set_fingerprint_species,
)
from .dpp import dpp_select
from .prompt import (
    AtomSitesOnlyBatch,
    AtomSitesOnlyOutput,
    BatchStructureOutput,
    CrystalStructureOutput,
    SeedCell,
    TemplateMode,
    build_prompt,
    format_demo,
    seed_cell_from_demo,
)
from .llm import generate_structures
from .stability import (
    load_ppd,
    evaluate_stability,
    evaluate_stability_batch,
)
from .energy import (
    make_chgnet_energy_fn,
    make_chgnet_batch_energy_fn,
    make_mattersim_energy_fn,
    make_mattersim_batch_energy_fn,
)
from .ehull_calculator import EHullCalculator
from .loop import run_evolutionary_loop

__all__ = [
    "ArchiveEntry",
    "warm_start_archive",
    "fetch_mp_warm_start",
    "archive_update",
    "assemble_poscar",
    "assemble_poscar_from_sites",
    "parse_poscar_string",
    "validate_structure",
    "validate_structure_base",
    "CategoricalConstraint",
    "ConstraintSet",
    "LatticeTypeConstraint",
    "QuantitativeConstraint",
    "SpaceGroupConstraint",
    "structure_fingerprint",
    "cosine_similarity",
    "set_fingerprint_species",
    "dpp_select",
    "AtomSitesOnlyBatch",
    "AtomSitesOnlyOutput",
    "BatchStructureOutput",
    "CrystalStructureOutput",
    "SeedCell",
    "TemplateMode",
    "build_prompt",
    "format_demo",
    "seed_cell_from_demo",
    "generate_structures",
    "load_ppd",
    "evaluate_stability",
    "evaluate_stability_batch",
    "make_chgnet_energy_fn",
    "make_chgnet_batch_energy_fn",
    "make_mattersim_energy_fn",
    "make_mattersim_batch_energy_fn",
    "EHullCalculator",
    "run_evolutionary_loop",
]
