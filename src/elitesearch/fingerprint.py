"""SOAP-based structural fingerprints for DPP diversity scoring.

SOAP feature vectors depend on the species list passed at construction
time. To keep fingerprints across an EliteSearch run comparable, we cache
one `SOAP` instance per sorted species tuple. Call
`set_fingerprint_species(...)` once at the start of a run with the full
set of species you expect to see (typically the target composition's
elements plus any warm-start seed elements); subsequent
`structure_fingerprint(struct)` calls will reuse that descriptor.
"""
from __future__ import annotations

import logging

import numpy as np
from dscribe.descriptors import SOAP
from pymatgen.core import Structure
from pymatgen.io.ase import AseAtomsAdaptor

log = logging.getLogger(__name__)

_ADAPTOR = AseAtomsAdaptor()

# Default SOAP hyperparameters (same as sun_agent defaults).
_R_CUT = 6.0
_N_MAX = 6
_L_MAX = 4

_SOAP_CACHE: dict[tuple[str, ...], SOAP] = {}
_ACTIVE_SPECIES: tuple[str, ...] | None = None


def _get_soap(species: tuple[str, ...]) -> SOAP:
    if species not in _SOAP_CACHE:
        _SOAP_CACHE[species] = SOAP(
            species=list(species),
            r_cut=_R_CUT,
            n_max=_N_MAX,
            l_max=_L_MAX,
            average="inner",
            periodic=True,
        )
    return _SOAP_CACHE[species]


def set_fingerprint_species(species: list[str] | tuple[str, ...]) -> None:
    """Fix the species list used for subsequent `structure_fingerprint` calls.

    All fingerprints produced afterwards will share the same feature
    dimension, making cosine similarity between them meaningful.
    """
    global _ACTIVE_SPECIES
    _ACTIVE_SPECIES = tuple(sorted(set(species)))
    _get_soap(_ACTIVE_SPECIES)  # warm the cache
    log.info(
        f"[soap] Active species set to {_ACTIVE_SPECIES} "
        f"(feature dim = {_SOAP_CACHE[_ACTIVE_SPECIES].get_number_of_features()})"
    )


def structure_fingerprint(struct: Structure) -> np.ndarray:
    """Averaged SOAP descriptor (L2-normalized) for a structure.

    Uses the active species list if set; otherwise falls back to a SOAP
    instance built from this structure's own species.
    """
    try:
        struct_species = tuple(sorted({str(sp) for sp in struct.species}))
        if _ACTIVE_SPECIES is not None and set(struct_species).issubset(_ACTIVE_SPECIES):
            soap = _get_soap(_ACTIVE_SPECIES)
        else:
            soap = _get_soap(struct_species)

        atoms = _ADAPTOR.get_atoms(struct)
        vec = np.asarray(soap.create(atoms)).flatten().astype(float)
        norm = np.linalg.norm(vec)
        return vec / norm if norm > 0 else vec
    except Exception as exc:
        log.warning(
            f"[soap] Fingerprint failed for "
            f"{struct.composition.reduced_formula}: {exc}"
        )
        if _ACTIVE_SPECIES is not None:
            return np.zeros(_get_soap(_ACTIVE_SPECIES).get_number_of_features())
        return np.zeros(1)


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    if a.shape != b.shape:
        return 0.0
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na < 1e-10 or nb < 1e-10:
        return 0.0
    return float(np.dot(a, b) / (na * nb))
