# Memory vs Memory-Free 1-Shot

This experiment compares trajectory-memory 1-shot generation with
memory-free 1-shot generation for fixed compositions.

Default compositions:

- `Na3AlCl6`
- `Ag6O2`
- `Bi2F8`

Memory condition:

- Positive + paired-family negative trajectory memory
- `top_k = 4`
- `worst_k = 4`
- Clustered positive anchors
- Post-relax structures used for family selection and positive anchors
- Pre-relax proposals also rendered in the memory block

Memory-free condition:

- Same generation schema, MLIP evaluation path, e-hull calculator, archive
  reference pool, batch size, prompt count, and repeat count
- No trajectory memory block

Prerequisite per composition:

```text
<SUITE_DIR>/<composition>/results_all_generated.csv
<SUITE_DIR>/<composition>/results_archive.csv
```

Generate or complete these trajectories:

```bash
bash examples/memory_vs_free/prepare_trajectories.sh
```

The trajectory script defaults to `OUT_ROOT=results/single`,
`COMPOSITIONS="Na3AlCl6 Ag6O2 Bi2F8"`, and `SKIP_EXISTING=1`, so an
existing `results/single/Na3AlCl6` trajectory is reused while missing
composition directories are generated.

Example:

```bash
SUITE_DIR=results/single \
OUT_ROOT=results/memory_vs_free \
bash examples/memory_vs_free/run.sh
```

Equivalent direct Python command:

```bash
python examples/memory_vs_free/run.py \
  --suite_dir results/single \
  --output_dir results/memory_vs_free \
  --compositions Na3AlCl6 Ag6O2 Bi2F8 \
  --batch_size 1 \
  --n_prompts 120 \
  --target_valid_structures 40 \
  --n_repeats 3 \
  --memory_top_k 4 \
  --memory_worst_k 4 \
  --max_completion_tokens 6000
```

Outputs:

```text
results/memory_vs_free/summary.csv
results/memory_vs_free/<composition>/memory_based/seed*/results.csv
results/memory_vs_free/<composition>/memory_free/seed*/results.csv
```

The summary includes `n_llm_calls`, parsed/evaluated counts, valid counts,
stable counts, unique counts, SUN counts, `best_e_hull`, `mean_e_hull`,
`median_e_hull`, and the number of memory positives/negatives actually
rendered for the memory condition.
