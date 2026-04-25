"""S.U.N. score — CHGNet (no-correction) or MatterSim (MP2020-corrected).

Compute the S.U.N. (Stable, Unique, Novel) score for a batch of generated
crystal structures.  Relaxation is done by the chosen MLIP:

* ``--mlip chgnet``  — CHGNet relaxation + uncorrected E_hull path.
* ``--mlip mattersim`` — MatterSim relaxation + MP2020-corrected E_hull,
  matching MatterGen's evaluation protocol.

E_hull is computed via :class:`elitesearch.ehull_calculator.EHullCalculator`,
configured with ``apply_mp2020_correction`` to match the chosen MLIP.

The PPD used as the novelty reference comes from Materials Project
(entries already carry MP2020 corrections). Pair the CHGNet path with
``apply_mp2020_correction=False`` and the MatterSim path with
``apply_mp2020_correction=True`` so energies and hull are on the same
scale.
"""
from __future__ import annotations

import argparse
import gzip
import pickle
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from pymatgen.analysis.phase_diagram import PatchedPhaseDiagram
from pymatgen.analysis.structure_matcher import StructureMatcher
from pymatgen.core import Structure
from pymatgen.io.ase import AseAtomsAdaptor
from pymatgen.io.cif import CifParser

from elitesearch.ehull_calculator import EHullCalculator

warnings.filterwarnings("ignore")


def load_ppd(ppd_path: str) -> PatchedPhaseDiagram:
    """Load a PatchedPhaseDiagram from a gzipped pickle file."""
    print(f"[ppd] Loading {ppd_path} …")
    with gzip.open(ppd_path, "rb") as f:
        ppd = pickle.load(f)
    if not isinstance(ppd, PatchedPhaseDiagram):
        raise TypeError(f"Expected PatchedPhaseDiagram, got {type(ppd).__name__}")
    print(f"[ppd] Loaded PatchedPhaseDiagram with "
          f"{len(ppd.all_entries)} entries.")
    return ppd


def extract_reference_structures(ppd: PatchedPhaseDiagram) -> list[Structure]:
    """Extract reference structures from the PPD for novelty matching."""
    structures = []
    for entry in ppd.all_entries:
        if hasattr(entry, "structure") and entry.structure is not None:
            structures.append(entry.structure)
    print(f"[ppd] Extracted {len(structures)} reference structures "
          f"for novelty matching.")
    return structures


def compute_uniqueness(
    structures: list[Structure],
    matcher: StructureMatcher,
) -> list[bool]:
    """True for each structure with no duplicate in the batch."""
    n = len(structures)
    unique = [True] * n
    for i in tqdm(range(n), desc="[unique] pairwise matching"):
        if not unique[i]:
            continue
        for j in range(i + 1, n):
            if not unique[j]:
                continue
            try:
                if matcher.fit(structures[i], structures[j]):
                    unique[j] = False
            except Exception:
                pass
    return unique


def compute_novelty(
    generated: list[Structure],
    ref_structures: list[Structure],
    matcher: StructureMatcher,
) -> list[bool]:
    """True for each generated structure not found in the reference."""
    novel = []
    for gen in tqdm(generated, desc="[novel]  vs. reference"):
        is_novel = True
        for ref in ref_structures:
            try:
                if matcher.fit(gen, ref):
                    is_novel = False
                    break
            except Exception:
                pass
        novel.append(is_novel)
    return novel


def load_generated_structures(path: str) -> list[tuple[str, Structure]]:
    """Load CIF files from a directory or a single .xyz file."""
    p = Path(path)
    results, skipped = [], 0

    if p.is_dir():
        cif_files = sorted(p.glob("*.cif"))
        if not cif_files:
            raise FileNotFoundError(f"No CIF files found in: {path}")

        for cif_file in tqdm(cif_files, desc="[generated] loading CIFs"):
            try:
                parser = CifParser(str(cif_file))
                structs = parser.parse_structures(primitive=True)
                if structs:
                    results.append((cif_file.stem, structs[0]))
                else:
                    skipped += 1
            except Exception as exc:
                print(f"  WARNING: could not parse {cif_file.name}: {exc}")
                skipped += 1
    elif p.is_file() and p.suffix.lower() == ".xyz":
        from ase.io import read as ase_read
        adaptor = AseAtomsAdaptor()
        atoms_list = ase_read(str(p), index=":")
        for i, atoms in enumerate(tqdm(atoms_list, desc="[generated] loading XYZ")):
            try:
                struct = adaptor.get_structure(atoms)
                sid = atoms.info.get("structure_id", str(i))
                results.append((str(sid), struct))
            except Exception as exc:
                print(f"  WARNING: could not convert structure {i}: {exc}")
                skipped += 1
    else:
        raise ValueError(
            f"--generated must be a directory or a .xyz file. Got: {path}"
        )

    print(f"[generated] {len(results)} structures loaded ({skipped} skipped).")
    return results


def relax_structures_chgnet(
    structures: list[Structure],
    device: str,
    fmax: float,
    steps: int,
) -> list[tuple[Structure, float, bool]]:
    """Relax structures with CHGNet + StructOptimizer.

    Returns a list of ``(relaxed_structure, total_energy_eV, converged)``.
    CHGNet predicts a per-atom energy; the returned total energy is
    ``e * num_sites``.
    """
    try:
        from chgnet.graph import CrystalGraphConverter
        from chgnet.model import CHGNet, StructOptimizer
    except ImportError as e:
        raise ImportError(f"CHGNet not available: {e}")

    print(f"\n[chgnet] Relaxing {len(structures)} structures on device='{device}' …")
    chgnet = CHGNet.load()
    try:
        chgnet = chgnet.to(device)
    except Exception as exc:
        print(f"  WARNING: could not move CHGNet to {device}: {exc}")
    converter = CrystalGraphConverter(
        atom_graph_cutoff=6,
        bond_graph_cutoff=3,
        algorithm="fast",
        on_isolated_atoms="warn",
    )
    chgnet.graph_converter = converter
    use_device = device if isinstance(device, str) else str(device)
    relaxer = StructOptimizer(model=chgnet, use_device=use_device)

    results: list[tuple[Structure, float, bool]] = []
    n_unconverged = 0

    for i, struct in enumerate(tqdm(structures, desc="  relaxing")):
        try:
            out = relaxer.relax(struct, fmax=fmax, steps=steps, verbose=False)
            relaxed_struct: Structure = out["final_structure"]
            converged = bool(out.get("converged", True))
            if not converged:
                n_unconverged += 1
                print(f"  WARNING: structure {i} did not converge within {steps} steps.")
            prediction = chgnet.predict_structure(relaxed_struct)
            total_energy = float(prediction["e"]) * relaxed_struct.num_sites
            results.append((relaxed_struct, total_energy, converged))
        except Exception as exc:
            print(f"  WARNING: relaxation failed for structure {i}: {exc}")
            results.append((struct, float("nan"), False))

    if n_unconverged:
        print(f"[chgnet] {n_unconverged}/{len(structures)} did not converge.")
    return results


def relax_structures_mattersim(
    structures: list[Structure],
    device: str,
    fmax: float,
    steps: int,
    load_path: str | None = None,
    filter: str = "EXPCELLFILTER",
) -> list[tuple[Structure, float, bool]]:
    """Relax structures with MatterSim's ``BatchRelaxer`` in a single batch.

    Returns a list of ``(relaxed_structure, total_energy_eV, converged)``
    preserving input order. The MatterSim total energy is on an uncorrected
    GGA-PBE scale; the caller is responsible for feeding it to an
    ``EHullCalculator`` built with ``apply_mp2020_correction=True`` so the
    MP2020 correction is applied before the hull lookup.

    All structures are relaxed in one ``relaxer.relax([...])`` call, which
    is what ``BatchRelaxer`` is designed for — one GPU launch instead of
    N sequential launches. Per-struct tqdm is therefore not shown. If the
    whole-batch call raises or returns a mismatched number of trajectories,
    we fall back to relaxing the survivors one-at-a-time.

    Mirrors ``elitesearch.energy.make_mattersim_batch_energy_fn`` and
    MatterGen's ``utils/relaxation.py:relax_atoms``:
    https://github.com/microsoft/mattergen/blob/main/mattergen/evaluation/utils/relaxation.py
    """
    try:
        from mattersim.applications.batch_relax import BatchRelaxer
        from mattersim.forcefield.potential import Potential
    except ImportError as e:
        raise ImportError(f"MatterSim not available: {e}")

    print(f"\n[mattersim] Relaxing {len(structures)} structures on device='{device}' (single batch) …")
    potential = Potential.from_checkpoint(
        device=device, load_path=load_path, load_training_state=False,
    )
    relaxer = BatchRelaxer(
        potential=potential, filter=filter, fmax=fmax, max_n_steps=steps,
    )
    adaptor = AseAtomsAdaptor()

    # Convert to ASE Atoms up front so a single bad structure doesn't
    # poison the whole batch.
    atoms_list: list = []
    bad_indices: set[int] = set()
    for i, s in enumerate(structures):
        try:
            atoms_list.append(adaptor.get_atoms(s))
        except Exception as exc:
            print(f"  WARNING: ASE conversion failed for structure {i}: {exc}")
            bad_indices.add(i)
            atoms_list.append(None)

    results: list[tuple[Structure, float, bool]] = [
        (s, float("nan"), False) for s in structures
    ]
    live_pairs = [(i, a) for i, a in enumerate(atoms_list) if i not in bad_indices]
    if not live_pairs:
        return results

    def _relax_one(idx: int, atoms) -> tuple[Structure, float, bool]:
        try:
            sub = relaxer.relax([atoms])
            traj = next(iter(sub.values()))
            relaxed_atoms = traj[-1]
            total_energy = float(relaxed_atoms.info["total_energy"])
            relaxed_struct = adaptor.get_structure(relaxed_atoms)
            converged = len(traj) < steps + 1
            return relaxed_struct, total_energy, converged
        except Exception as exc:
            print(f"  WARNING: per-struct relax failed for structure {idx}: {exc}")
            return structures[idx], float("nan"), False

    try:
        trajectories = relaxer.relax([a for _, a in live_pairs])
    except Exception as exc:
        print(f"  WARNING: batch relaxation failed ({exc}); falling back to per-struct.")
        for idx, atoms in tqdm(live_pairs, desc="  relaxing (fallback)"):
            results[idx] = _relax_one(idx, atoms)
        n_unconverged = sum(1 for _, _, c in results if not c)
        if n_unconverged:
            print(f"[mattersim] {n_unconverged}/{len(structures)} did not converge.")
        return results

    traj_values = (
        list(trajectories.values()) if isinstance(trajectories, dict)
        else list(trajectories)
    )
    if len(traj_values) != len(live_pairs):
        print(
            f"  WARNING: batch returned {len(traj_values)} trajectories for "
            f"{len(live_pairs)} inputs; falling back to per-struct."
        )
        for idx, atoms in tqdm(live_pairs, desc="  relaxing (fallback)"):
            results[idx] = _relax_one(idx, atoms)
    else:
        for (idx, _), traj in zip(live_pairs, traj_values):
            try:
                relaxed_atoms = traj[-1]
                total_energy = float(relaxed_atoms.info["total_energy"])
                relaxed_struct = adaptor.get_structure(relaxed_atoms)
                converged = len(traj) < steps + 1
                results[idx] = (relaxed_struct, total_energy, converged)
            except Exception as exc:
                print(f"  WARNING: result extraction failed for structure {idx}: {exc}")
                results[idx] = (structures[idx], float("nan"), False)

    n_unconverged = sum(1 for _, _, c in results if not c)
    if n_unconverged:
        print(f"[mattersim] {n_unconverged}/{len(structures)} did not converge.")
    return results


def main(args: argparse.Namespace) -> None:
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    apply_mp2020 = args.mlip == "mattersim"
    corr_str = "MP2020-corrected" if apply_mp2020 else "no MP2020 correction"

    print(f"\n{'='*60}")
    print(f"  S.U.N. Score  —  {args.mlip} + EHullCalculator ({corr_str})")
    print(f"  Device     : {device}")
    print(f"{'='*60}\n")

    # 1. Generated structures
    generated_path = Path(args.generated)
    labeled_gen = load_generated_structures(generated_path)
    labels = [lbl for lbl, _ in labeled_gen]
    gen_structures = [s for _, s in labeled_gen]
    n_total = len(gen_structures)
    if n_total == 0:
        print("ERROR: no generated structures loaded. Exiting.")
        sys.exit(1)

    # 2. Load PPD reference (for novelty matching only).
    ppd = load_ppd(args.ppd)
    ref_structures = extract_reference_structures(ppd)

    # 3. Relax with the chosen MLIP
    if args.mlip == "chgnet":
        relaxed_triples = relax_structures_chgnet(
            gen_structures, device, args.fmax, args.steps,
        )
    else:
        relaxed_triples = relax_structures_mattersim(
            gen_structures, device, args.fmax, args.steps,
            load_path=args.mattersim_ckpt,
        )
    relaxed_structures = [r for r, _, _ in relaxed_triples]
    raw_energies       = [e for _, e, _ in relaxed_triples]
    converged_flags    = [c for _, _, c in relaxed_triples]

    # 4. E_hull via the repo's EHullCalculator
    print(f"\n[ehull] Computing energy above hull ({corr_str}) …")
    ehull_calc = EHullCalculator(args.ppd, apply_mp2020_correction=apply_mp2020)

    se_list = []
    for struct, energy in zip(relaxed_structures, raw_energies):
        se_list.append({"structure": struct, "energy": energy})

    seh_list = ehull_calc.get_e_hull(se_list)

    # get_e_hull mutates and returns a sorted copy — rebuild in original
    # order via object identity of the structure.
    ehull_map = {id(d["structure"]): d["e_hull"] for d in seh_list}
    e_above_hull_vals = [
        ehull_map.get(id(s), float("inf"))
        for s in relaxed_structures
    ]
    e_above_hull_vals = [
        float("inf") if (e is None or (isinstance(e, float) and np.isnan(e))) else e
        for e in e_above_hull_vals
    ]

    stable_flags = [e <= args.ehull_tol for e in e_above_hull_vals]

    # 5. Uniqueness (intra-batch, relaxed structures)
    print()
    matcher = StructureMatcher(
        ltol=args.ltol,
        stol=args.stol,
        angle_tol=args.angle_tol,
        primitive_cell=True,
        scale=True,
        attempt_supercell=False,
    )
    unique_flags = compute_uniqueness(relaxed_structures, matcher)

    # 6. Novelty (vs. PPD reference structures, pre-relaxation)
    print()
    novel_flags = compute_novelty(gen_structures, ref_structures, matcher)

    # 7. S.U.N.
    sun_flags = [
        s and u and n
        for s, u, n in zip(stable_flags, unique_flags, novel_flags)
    ]

    # 8. Report
    n_stable      = sum(stable_flags)
    n_unique      = sum(unique_flags)
    n_novel       = sum(novel_flags)
    n_sun         = sum(sun_flags)
    n_unconverged = sum(not c for c in converged_flags)
    n_no_ehull    = sum(np.isinf(e) for e in e_above_hull_vals)

    print(f"\n{'='*60}")
    print(f"  Results  ({args.mlip} + {corr_str})")
    print(f"{'='*60}")
    print(f"  Total structures            : {n_total}")
    print(f"  Unconverged relaxations     : {n_unconverged:4d}  "
          f"({100*n_unconverged/n_total:.1f}%)")
    print(f"  No ehull (outside PPD)      : {n_no_ehull:4d}  "
          f"({100*n_no_ehull/n_total:.1f}%)")
    print(f"  Stable  (≤ {args.ehull_tol} eV/at)    : {n_stable:4d}  "
          f"({100*n_stable/n_total:.1f}%)")
    print(f"  Unique                      : {n_unique:4d}  "
          f"({100*n_unique/n_total:.1f}%)")
    print(f"  Novel                       : {n_novel:4d}  "
          f"({100*n_novel/n_total:.1f}%)")
    print(f"  S.U.N.                      : {n_sun:4d}  "
          f"({100*n_sun/n_total:.1f}%)")
    print(f"{'='*60}\n")

    # 9. Write CSV
    energies_per_atom = [
        e / max(len(s), 1) if not np.isnan(e) else np.nan
        for e, s in zip(raw_energies, relaxed_structures)
    ]
    results_df = pd.DataFrame({
        "label":                    labels,
        "formula": [
            s.composition.reduced_formula for s in relaxed_structures
        ],
        f"{args.mlip}_total_energy_eV":  raw_energies,
        f"{args.mlip}_energy_per_atom":  energies_per_atom,
        "e_above_hull_eV_atom": [
            "inf" if np.isinf(e) else round(e, 6)
            for e in e_above_hull_vals
        ],
        "relaxation_converged": converged_flags,
        "stable":  stable_flags,
        "unique":  unique_flags,
        "novel":   novel_flags,
        "sun":     sun_flags,
    })
    result_fname = f"sun_{args.mlip}_results.csv"
    if generated_path.is_dir():
        output_csv = generated_path / result_fname
    else:
        output_csv = generated_path.parent / result_fname
    results_df.to_csv(output_csv, index=False)
    print(f"[output] Results saved to: {output_csv}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Compute S.U.N. score (CHGNet or MatterSim + EHullCalculator).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--generated", required=True,
                   help="Directory of CIF files or a .xyz file.")
    p.add_argument("--ppd", default="data/2023-02-07-ppd-mp.pkl.gz",
                   help="Path to PatchedPhaseDiagram gzipped pickle.")
    p.add_argument("--mlip", choices=["chgnet", "mattersim"], default="mattersim",
                   help="MLIP used for relaxation and energy prediction. "
                        "'mattersim' enables the MP2020 correction on the "
                        "E_hull path.")
    p.add_argument("--mattersim_ckpt", default=None,
                   help="Optional MatterSim checkpoint path "
                        "(ignored for --mlip chgnet).")
    p.add_argument("--ehull_tol", type=float, default=0.1,
                   help="E_above_hull threshold for 'stable' (eV/atom).")
    p.add_argument("--ltol", type=float, default=0.2,
                   help="StructureMatcher length tolerance.")
    p.add_argument("--stol", type=float, default=0.3,
                   help="StructureMatcher site tolerance.")
    p.add_argument("--angle_tol", type=float, default=5.0,
                   help="StructureMatcher angle tolerance (degrees).")
    p.add_argument("--fmax", type=float, default=0.05,
                   help="Force convergence for MLIP relaxation (eV/Å).")
    p.add_argument("--steps", type=int, default=500,
                   help="Max relaxation steps.")
    p.add_argument("--device", type=str, default="cuda",
                   help="Torch device. Auto-detected if not set.")
    return p.parse_args()


if __name__ == "__main__":
    main(parse_args())
