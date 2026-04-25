"""Modular constraint system for crystal structure generation.

Two constraint families:

* **CategoricalConstraint** — hard yes/no gate (e.g. space group, lattice type).
  A generated structure either satisfies the constraint or is rejected.

* **QuantitativeConstraint** — soft target with tolerance (e.g. band gap, density).
  Structures are scored by proximity to the target; those outside the tolerance
  are rejected.  (No concrete subclasses yet — add them as needed.)

All active constraints are collected in a ``ConstraintSet`` which provides
three integration points used by the rest of the pipeline:

1. ``prompt_instructions()`` — text injected into the LLM prompt.
2. ``validate(struct)`` — hard pass/fail check after CIF parsing.
3. ``score(struct)`` — scalar penalty added to the objective (quantitative only).
"""
from __future__ import annotations

import abc
import logging
from dataclasses import dataclass, field
from typing import Optional

from pymatgen.core import Structure

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Abstract bases
# ---------------------------------------------------------------------------

class CategoricalConstraint(abc.ABC):
    """Hard constraint — the structure either satisfies it or is rejected."""

    @abc.abstractmethod
    def prompt_instruction(self) -> str:
        """One-line instruction to include in the LLM system/user prompt."""

    @abc.abstractmethod
    def validate(self, struct: Structure) -> tuple[bool, str]:
        """Return (ok, reason).  *reason* is only used when ok is False."""

    @property
    @abc.abstractmethod
    def name(self) -> str:
        """Short identifier for logging / CLI."""


class QuantitativeConstraint(abc.ABC):
    """Soft constraint — scored by distance to a target value."""

    @abc.abstractmethod
    def prompt_instruction(self) -> str:
        """One-line instruction to include in the LLM system/user prompt."""

    @abc.abstractmethod
    def validate(self, struct: Structure) -> tuple[bool, str]:
        """Hard gate: reject structures outside the tolerance window."""

    @abc.abstractmethod
    def score(self, struct: Structure) -> float:
        """Return a non-negative penalty (0 = perfectly on target)."""

    @property
    @abc.abstractmethod
    def name(self) -> str:
        """Short identifier for logging / CLI."""


# ---------------------------------------------------------------------------
# Concrete categorical constraints
# ---------------------------------------------------------------------------

class SpaceGroupConstraint(CategoricalConstraint):
    """Restrict generation to one or more space groups.

    Accepts Hermann-Mauguin symbols (e.g. ``"Fm-3m"``) and/or international
    numbers (e.g. ``225``).  The generated structure must match *any one* of
    the allowed values.
    """

    def __init__(
        self,
        symbols: list[str] | None = None,
        numbers: list[int] | None = None,
    ) -> None:
        if not symbols and not numbers:
            raise ValueError("Provide at least one space group symbol or number.")
        self._symbols: frozenset[str] = frozenset(symbols or [])
        self._numbers: frozenset[int] = frozenset(numbers or [])

    @property
    def name(self) -> str:
        parts: list[str] = []
        if self._symbols:
            parts.append(",".join(sorted(self._symbols)))
        if self._numbers:
            parts.append(",".join(str(n) for n in sorted(self._numbers)))
        return f"spacegroup({' / '.join(parts)})"

    # -- prompt ---------------------------------------------------------------

    def prompt_instruction(self) -> str:
        allowed: list[str] = []
        for sym in sorted(self._symbols):
            allowed.append(sym)
        for num in sorted(self._numbers):
            allowed.append(f"#{num}")
        joined = ", ".join(allowed)
        return (
            f"CONSTRAINT — space group: the structure MUST belong to one of the "
            f"following space groups: {joined}.  Do NOT use any other space group."
        )

    # -- validation -----------------------------------------------------------

    def validate(self, struct: Structure) -> tuple[bool, str]:
        try:
            sg_symbol, sg_number = struct.get_space_group_info()
        except Exception as exc:
            return False, f"could not determine space group: {exc}"

        if sg_symbol in self._symbols:
            return True, "ok"
        if sg_number in self._numbers:
            return True, "ok"

        return False, (
            f"space group {sg_symbol} (#{sg_number}) not in allowed set "
            f"{self._format_allowed()}"
        )

    def _format_allowed(self) -> str:
        parts: list[str] = list(sorted(self._symbols))
        parts.extend(f"#{n}" for n in sorted(self._numbers))
        return "{" + ", ".join(parts) + "}"


class LatticeTypeConstraint(CategoricalConstraint):
    """Restrict generation to a specific lattice system.

    Allowed values: ``cubic``, ``hexagonal``, ``trigonal``,
    ``tetragonal``, ``orthorhombic``, ``monoclinic``, ``triclinic``.
    """

    _VALID_TYPES = frozenset({
        "cubic", "hexagonal", "trigonal", "tetragonal",
        "orthorhombic", "monoclinic", "triclinic",
    })

    def __init__(self, lattice_types: list[str]) -> None:
        normalised = [t.lower().strip() for t in lattice_types]
        bad = [t for t in normalised if t not in self._VALID_TYPES]
        if bad:
            raise ValueError(
                f"Unknown lattice type(s): {bad}. "
                f"Choose from {sorted(self._VALID_TYPES)}."
            )
        if not normalised:
            raise ValueError("Provide at least one lattice type.")
        self._allowed: frozenset[str] = frozenset(normalised)

    @property
    def name(self) -> str:
        return f"lattice({','.join(sorted(self._allowed))})"

    def prompt_instruction(self) -> str:
        joined = ", ".join(sorted(self._allowed))
        return (
            f"CONSTRAINT — lattice system: the structure MUST have a "
            f"{joined} lattice. Choose space groups and lattice parameters "
            f"consistent with this requirement."
        )

    def validate(self, struct: Structure) -> tuple[bool, str]:
        try:
            lattice_type = struct.get_space_group_info()[0]
            # Use spglib for the crystal system
            from pymatgen.symmetry.analyzer import SpacegroupAnalyzer
            sga = SpacegroupAnalyzer(struct, symprec=0.1)
            crystal_system = sga.get_crystal_system()
        except Exception as exc:
            return False, f"could not determine lattice type: {exc}"

        if crystal_system in self._allowed:
            return True, "ok"

        return False, (
            f"lattice type '{crystal_system}' not in allowed set "
            f"{{{', '.join(sorted(self._allowed))}}}"
        )


# ---------------------------------------------------------------------------
# Constraint aggregator
# ---------------------------------------------------------------------------

@dataclass
class ConstraintSet:
    """Collects all active constraints and provides unified access."""

    categorical: list[CategoricalConstraint] = field(default_factory=list)
    quantitative: list[QuantitativeConstraint] = field(default_factory=list)

    # -- convenience ----------------------------------------------------------

    @property
    def empty(self) -> bool:
        return not self.categorical and not self.quantitative

    @property
    def has_spacegroup_constraint(self) -> bool:
        """True if any active categorical constraint is a SpaceGroupConstraint."""
        return any(isinstance(c, SpaceGroupConstraint) for c in self.categorical)

    def summary(self) -> str:
        """One-line human-readable summary of all active constraints."""
        if self.empty:
            return "none"
        names = [c.name for c in self.categorical] + [c.name for c in self.quantitative]
        return ", ".join(names)

    # -- prompt integration ---------------------------------------------------

    def prompt_instructions(self) -> str:
        """Block of text to inject into the LLM prompt (empty if no constraints)."""
        if self.empty:
            return ""
        lines = [c.prompt_instruction() for c in self.categorical]
        lines += [c.prompt_instruction() for c in self.quantitative]
        return (
            "\n\n=== GENERATION CONSTRAINTS ===\n"
            + "\n".join(f"  • {line}" for line in lines)
            + "\nAll constraints above are MANDATORY."
        )

    # -- validation (hard gate) -----------------------------------------------

    def validate(self, struct: Structure) -> tuple[bool, str]:
        """Run all hard-gate checks.  Returns on the first failure."""
        for c in self.categorical:
            ok, reason = c.validate(struct)
            if not ok:
                return False, f"[{c.name}] {reason}"
        for c in self.quantitative:
            ok, reason = c.validate(struct)
            if not ok:
                return False, f"[{c.name}] {reason}"
        return True, "ok"

    # -- scoring (quantitative only) ------------------------------------------

    def score_penalty(self, struct: Structure) -> float:
        """Sum of penalties from all quantitative constraints (0 if none)."""
        return sum(c.score(struct) for c in self.quantitative)
