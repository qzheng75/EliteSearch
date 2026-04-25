# EliteSearch

Evolutionary in-context-learning (ICL) loop for LLM-based crystal structure prediction. An elite archive is warm-started from the Patched Phase Diagram + Materials Project, then iteratively refined by (a) DPP-selecting diverse demos from the archive, (b) prompting an LLM for a batch of CIFs, (c) relaxing with CHGNet or MatterSim, (d) scoring E_above_hull, (e) novelty-deduping via `StructureMatcher`, and (f) updating the archive.

The `sun_eval` package provides the MatLLMSearch-style baseline (memory-ICL agent + SUN evaluation) used for comparison.

## Layout

- `src/elitesearch/` — evolutionary loop, archive, DPP, constraints, MLIP energy wrappers, prompt/POSCAR helpers.
- `src/sun_eval/` — Memory-ICL agent (`llm_gen_memory.py`) and SUN evaluator (`sun.py`).
- `scripts/` — thin CLI entry points (see below).
- `data/` — pickled PPD (`2023-02-07-ppd-mp.pkl.gz`) and other reference data.
- `results/` — per-composition CSVs / XYZs produced by the scripts.

## Scripts

### `scripts/run_elite_search.py`
Single-composition EliteSearch run. Thin CLI wrapper around `elitesearch.run_evolutionary_loop`.

Key flags: `--composition` (required), `--iters`, `--batch_size`, `--archive_k`, `--n_demos`, `--model`, `--temperature`, `--mlip {chgnet,mattersim}` (MatterSim enables the MP2020 correction), `--spacegroup`, `--lattice_type`, `--template {none,cell,cell+sg}` (CrystaLLM-style POSCAR templating).

Example:
```
uv run python scripts/run_elite_search.py --composition Ag6O2 --iters 20 --mlip mattersim --device cuda
```

### `scripts/run_eval_suite_elite.py`
Sweeps EliteSearch across the 8-composition MatLLMSearch CSP benchmark (`Ag6O2, Bi2F8, Co2Sb2, Co4B2, Cr4Si4, KZnF3, Sr2O4, YMg3`, plus `Na3AlCl6`). Initialises the MLIP once and reuses it for every composition; writes `results/elite-search-suite/<composition>/results.csv` per system and an aggregated `all_runs.csv`.

Extra flags on top of the single-run script: `--compositions` (override the default list), `--skip_existing`, `--output_dir`.

Example:
```
uv run python scripts/run_eval_suite_elite.py --iters 25 --mlip mattersim --device cuda --skip_existing
```

### `scripts/run_agent_memory.py`
CLI entry point for the memory-ICL SUN agent (MatLLMSearch-style baseline). Delegates to `sun_eval.llm_gen_memory.main`. Consumes a composition directory containing `results_all_generated.csv` + `results_archive.csv` and emits `sun_agent_memory_<mlip>_results_unrelaxed.xyz`.

### `scripts/run_sun_eval.py`
CLI entry point for SUN evaluation (CHGNet / MatterSim + `EHullCalculator`). Delegates to `sun_eval.sun.main`. Takes a generated `.xyz` and reports Stable / Unique / Novel counts against the hull.

### `scripts/run_memory_sun_suite.sh`
Bash driver that walks every composition directory under a suite root (default `results/elite-search-suite`), runs `run_agent_memory.py` to produce the unrelaxed XYZ, then feeds it to `run_sun_eval.py`. Env overrides: `PPD`, `MLIP` (default `mattersim`), `DEVICE` (default `cuda`), `EXTRA_GEN_ARGS`, `EXTRA_SUN_ARGS`.

Usage:
```
scripts/run_memory_sun_suite.sh [SUITE_DIR]
```

## Typical workflow

1. `python scripts/run_eval_suite_elite.py ...` to produce `results/elite-search-suite/<comp>/` with an archive CSV per composition.
2. `scripts/run_memory_sun_suite.sh results/elite-search-suite` to run the MatLLMSearch baseline on top of those archives and score SUN.
3. Compare EliteSearch archive CSVs against the `sun_agent_memory_*` outputs.

## Requirements

Python ≥ 3.12, managed via `uv` (see `pyproject.toml` / `uv.lock`). A `.env` file supplies `OPENAI_API_KEY` and optionally `MP_API_KEY`.
