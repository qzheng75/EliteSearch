# Hard-negative ablation (1-shot memory ICL)

Tests whether the *contrast pair* in trajectory memory matters, and
whether the contrast must come from the **same structural family**.

## Conditions

| name              | hard_negative_mode | worst_k | what's in the prompt                                  |
| ----------------- | ------------------ | ------- | ----------------------------------------------------- |
| `no_negative`     | `none`             | 0       | top-`k` family anchors only                           |
| `paired_family`   | `paired_family`    | `worst_k` | anchors + same-family negative (≥ `min_gap` above)  |
| `random_global`   | `random_global`    | `worst_k` | anchors + random higher-energy structure (any family) |

Everything else is held fixed: `top_k`, `structure_stage`, `include_pre_relax_memory`,
`batch_size`, `model`, `temperature`, MLIP. So any difference is attributable to the
negative-selection rule alone.

## What you need first

A trajectory per composition under `--suite_dir`. Produce it with:

```bash
uv run python scripts/run_eval_suite_elite.py \
    --output_dir results/elite-search-suite \
    --mlip mattersim --device cuda
```

Each `results/elite-search-suite/<composition>/` should contain
`results_all_generated.csv` and `results_archive.csv` after this finishes.
The ablation reads those CSVs and never re-runs the search.

## Run

```bash
uv run python examples/hard_examples/run.py \
    --suite_dir results/elite-search-suite \
    --output_dir results/ablation/hard_examples \
    --mlip mattersim --device cuda \
    --batch_size 10 --n_repeats 3
```

## Outputs

```
results/ablation/hard_examples/
  summary.csv                                  # one row per (comp, condition, repeat)
  <composition>/<condition>/seed<r>/
    results.csv                                # per-structure (valid, e_above_hull, is_unique, is_sun)
    sun_agent_memory_results_memory/           # rendered memory_block.txt + bundle artefacts + prompts
    sun_agent_memory_results_unrelaxed.xyz
    sun_agent_memory_results_relaxed.xyz
```

Aggregate `summary.csv` by `(condition)` and report:
- Stable@0.1 = `n_stable_01 / n_valid` (or `/ n_generated` for unconditional rate)
- Pseudo-SUN = `n_pseudo_sun / n_generated` (uses archive uniqueness — see note)
- best `e_above_hull`, mean `e_above_hull`

For the **paper-grade SUN** with PPD-novelty, run
`scripts/run_sun_eval.py --generated <relaxed.xyz> --ppd <PPD>` on each
`*_relaxed.xyz` and merge those numbers into the summary.
