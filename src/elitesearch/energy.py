from __future__ import annotations

import logging

import numpy as np
from pymatgen.core import Structure

log = logging.getLogger(__name__)


def _build_chgnet_relaxer(device: str):
    try:
        import torch  # noqa: F401 — only used implicitly via CHGNet
        from chgnet.graph import CrystalGraphConverter
        from chgnet.model import CHGNet, StructOptimizer
    except ImportError as e:
        raise ImportError(f"CHGNet not available: {e}")

    chgnet = CHGNet.load()
    try:
        chgnet = chgnet.to(device)
    except Exception as exc:
        log.warning(f"[chgnet] Could not move model to {device}: {exc}")
    converter = CrystalGraphConverter(
        atom_graph_cutoff=6,
        bond_graph_cutoff=3,
        algorithm="fast",
        on_isolated_atoms="warn",
    )
    chgnet.graph_converter = converter

    use_device = device if isinstance(device, str) else str(device)
    relaxer = StructOptimizer(model=chgnet, use_device=use_device)
    return chgnet, relaxer


def make_chgnet_energy_fn(
    device: str = "cpu",
    fmax: float = 0.05,
    steps: int = 200,
):
    """Return a callable ``struct -> (total_energy_eV, relaxed_structure)``.

    Uses CHGNet + :class:`StructOptimizer` for relaxation. CHGNet predicts a
    per-atom energy ``e``; the returned value is the *total* energy
    ``e * num_sites``. CHGNet energies are on an uncorrected GGA-PBE scale and
    must be paired with the no-correction E_hull path
    (:class:`EHullCalculator`).

    Returns ``(inf, None)`` on failure.
    """
    chgnet, relaxer = _build_chgnet_relaxer(device)

    def energy_fn(struct: Structure) -> tuple[float, Structure | None]:
        try:
            result = relaxer.relax(
                struct, fmax=fmax, steps=steps, verbose=False,
            )
            relaxed_struct: Structure = result["final_structure"]
            prediction = chgnet.predict_structure(relaxed_struct)
            total_energy = float(prediction["e"]) * relaxed_struct.num_sites
            return total_energy, relaxed_struct
        except Exception as e:
            log.warning(f"[chgnet] Relaxation failed: {e}")
            return np.inf, None

    return energy_fn


def make_chgnet_batch_energy_fn(
    device: str = "cpu",
    fmax: float = 0.05,
    steps: int = 200,
):
    """Return a callable ``list[Structure] -> list[(energy_eV, relaxed or None)]``.

    CHGNet's :class:`StructOptimizer` relaxes one structure at a time, so the
    loop over candidates is unavoidable here. What we *can* batch is the
    post-relax energy prediction via ``chgnet.predict_structure([...])``,
    which builds a single graph batch instead of one per call and cuts the
    per-structure overhead on GPU noticeably.

    Failures are returned in-place as ``(inf, None)`` so the caller can keep
    list positions aligned with the input.
    """
    chgnet, relaxer = _build_chgnet_relaxer(device)

    def batch_energy_fn(
        structs: list[Structure],
    ) -> list[tuple[float, Structure | None]]:
        relaxed: list[Structure | None] = []
        for s in structs:
            try:
                result = relaxer.relax(s, fmax=fmax, steps=steps, verbose=False)
                relaxed.append(result["final_structure"])
            except Exception as exc:
                log.warning(f"[chgnet] Relaxation failed: {exc}")
                relaxed.append(None)

        survivors = [(i, s) for i, s in enumerate(relaxed) if s is not None]
        out: list[tuple[float, Structure | None]] = [
            (np.inf, None)
        ] * len(structs)
        if not survivors:
            return out

        try:
            preds = chgnet.predict_structure(
                [s for _, s in survivors]
            )
            if isinstance(preds, dict):
                preds = [preds]
        except Exception as exc:
            log.warning(f"[chgnet] Batched predict failed ({exc}); falling back per-struct.")
            preds = []
            for _, s in survivors:
                try:
                    preds.append(chgnet.predict_structure(s))
                except Exception as exc2:
                    log.warning(f"[chgnet] Per-struct predict failed: {exc2}")
                    preds.append(None)

        for (idx, s), pred in zip(survivors, preds):
            if pred is None:
                out[idx] = (np.inf, None)
                continue
            try:
                total_energy = float(pred["e"]) * s.num_sites
                out[idx] = (total_energy, s)
            except Exception as exc:
                log.warning(f"[chgnet] Energy extraction failed: {exc}")
                out[idx] = (np.inf, None)

        return out

    return batch_energy_fn


def make_mattersim_energy_fn(
    device: str = "cuda",
    fmax: float = 0.05,
    steps: int = 500,
    load_path: str | None = None,
    filter: str = "EXPCELLFILTER",
):
    """Return a callable ``struct -> (total_energy_eV, relaxed_structure)``.

    Uses MatterSim's :class:`BatchRelaxer` (single-structure batches) for
    relaxation. MatterSim predicts an uncorrected total energy in eV; to
    compare against the MP convex hull you must apply the MP2020 correction
    on the final entry — pair this energy function with
    :class:`EHullCalculator` constructed with ``apply_mp2020_correction=True``.

    Mirrors MatterGen's ``mattergen.evaluation.utils.relaxation.relax_atoms``:
    https://github.com/microsoft/mattergen/blob/main/mattergen/evaluation/utils/relaxation.py

    Args:
        device: torch device string ("cpu", "cuda", "cuda:0", ...).
        fmax: force convergence tolerance (eV/Å).
        steps: maximum relaxation steps.
        load_path: optional MatterSim checkpoint path; ``None`` uses the
            default checkpoint bundled with MatterSim.
        filter: ASE filter used by BatchRelaxer (e.g. "EXPCELLFILTER" to
            relax cell + positions).

    Returns ``(inf, None)`` on failure.
    """
    try:
        from mattersim.applications.batch_relax import BatchRelaxer
        from mattersim.forcefield.potential import Potential
        from pymatgen.io.ase import AseAtomsAdaptor
    except ImportError as e:
        raise ImportError(f"MatterSim not available: {e}")

    potential = Potential.from_checkpoint(
        device=device, load_path=load_path, load_training_state=False,
    )
    relaxer = BatchRelaxer(
        potential=potential, filter=filter, fmax=fmax, max_n_steps=steps,
    )
    adaptor = AseAtomsAdaptor()

    def energy_fn(struct: Structure) -> tuple[float, Structure | None]:
        try:
            atoms = adaptor.get_atoms(struct)
            trajectories = relaxer.relax([atoms])
            # trajectories is a dict keyed by job id; grab the single entry.
            traj = next(iter(trajectories.values()))
            relaxed_atoms = traj[-1]
            total_energy = float(relaxed_atoms.info["total_energy"])
            relaxed_struct = adaptor.get_structure(relaxed_atoms)
            return total_energy, relaxed_struct
        except Exception as e:
            log.warning(f"[mattersim] Relaxation failed: {e}")
            return np.inf, None

    return energy_fn


def make_mattersim_batch_energy_fn(
    device: str = "cuda",
    fmax: float = 0.05,
    steps: int = 500,
    load_path: str | None = None,
    filter: str = "EXPCELLFILTER",
):
    """Return a callable ``list[Structure] -> list[(energy_eV, relaxed or None)]``.

    This is what :class:`mattersim.applications.batch_relax.BatchRelaxer` is
    designed for — a single call relaxes every atoms object in the list in
    one GPU launch instead of ``len(list)`` sequential launches, which is
    the dominant cost on the default ``--mlip mattersim --device cuda`` path.

    The returned list preserves input order. Entries that MatterSim failed
    to relax (missing trajectory or an exception during the batch call) are
    returned as ``(inf, None)``; a whole-batch failure returns that for
    every position.
    """
    try:
        from mattersim.applications.batch_relax import BatchRelaxer
        from mattersim.forcefield.potential import Potential
        from pymatgen.io.ase import AseAtomsAdaptor
    except ImportError as e:
        raise ImportError(f"MatterSim not available: {e}")

    potential = Potential.from_checkpoint(
        device=device, load_path=load_path, load_training_state=False,
    )
    relaxer = BatchRelaxer(
        potential=potential, filter=filter, fmax=fmax, max_n_steps=steps,
    )
    adaptor = AseAtomsAdaptor()

    def batch_energy_fn(
        structs: list[Structure],
    ) -> list[tuple[float, Structure | None]]:
        if not structs:
            return []

        atoms_list = []
        bad_indices: set[int] = set()
        for i, s in enumerate(structs):
            try:
                atoms_list.append(adaptor.get_atoms(s))
            except Exception as exc:
                log.warning(f"[mattersim] ASE conversion failed at idx {i}: {exc}")
                bad_indices.add(i)
                atoms_list.append(None)

        live_pairs = [
            (i, a) for i, a in enumerate(atoms_list) if i not in bad_indices
        ]
        out: list[tuple[float, Structure | None]] = [
            (np.inf, None)
        ] * len(structs)
        if not live_pairs:
            return out

        try:
            # BatchRelaxer returns a dict keyed by the atoms object's position
            # in the input list (see mattersim docs); iterate by enumeration
            # to stay robust to whatever key scheme the installed version uses.
            trajectories = relaxer.relax([a for _, a in live_pairs])
        except Exception as exc:
            log.warning(f"[mattersim] Batch relaxation failed: {exc}")
            return out

        traj_values = list(trajectories.values()) if isinstance(
            trajectories, dict
        ) else list(trajectories)

        if len(traj_values) != len(live_pairs):
            log.warning(
                f"[mattersim] Batch returned {len(traj_values)} trajectories "
                f"for {len(live_pairs)} inputs; falling back to per-struct."
            )
            for (idx, atoms) in live_pairs:
                try:
                    sub = relaxer.relax([atoms])
                    traj = next(iter(sub.values()))
                    relaxed_atoms = traj[-1]
                    total_energy = float(relaxed_atoms.info["total_energy"])
                    relaxed_struct = adaptor.get_structure(relaxed_atoms)
                    out[idx] = (total_energy, relaxed_struct)
                except Exception as exc:
                    log.warning(f"[mattersim] Fallback relax failed at idx {idx}: {exc}")
                    out[idx] = (np.inf, None)
            return out

        for (idx, _), traj in zip(live_pairs, traj_values):
            try:
                relaxed_atoms = traj[-1]
                total_energy = float(relaxed_atoms.info["total_energy"])
                relaxed_struct = adaptor.get_structure(relaxed_atoms)
                out[idx] = (total_energy, relaxed_struct)
            except Exception as exc:
                log.warning(f"[mattersim] Result extraction failed at idx {idx}: {exc}")
                out[idx] = (np.inf, None)

        return out

    return batch_energy_fn
