# k-classes ablation (1-shot memory ICL)

Two questions answered together:

1. **How many memory classes (k)?** Sweep `k ∈ {1, 2, 3, 5, 8}` for
   diverse family anchors and look for marginal-benefit saturation.
2. **Does family clustering matter?** For each k, optionally run a
   *no-cluster* control that just picks the top-k lowest-`E_above_hull`
   candidates without StructureMatcher dedup. If both controls are equal,
   the family/DPP step is unnecessary; if clustered wins, the gain is
   from *diversity*, not just from "show me the most stable structure".

## Conditions

For each `k`:

| name              | cluster_positives | hard_negative_mode | description                                               |
| ----------------- | ----------------- | ------------------ | --------------------------------------------------------- |
| `k=N`             | True              | `paired_family`    | Diverse family anchors + same-family hard negative        |
| `k=N_no_cluster`  | False             | `random_global`    | Top-N lowest-energy candidates, no clustering / dedup     |

`paired_family` requires families, so the no-cluster control falls back
to `random_global` for negatives — the comparison is therefore "diverse
families + paired neg" vs "flat top-k + random global neg". If you want
to isolate the clustering knob alone, run a third sub-control with
`hard_negative_mode='none'` on both sides (set `--worst_k_cap 0` and
re-run).

## What you need first

A trajectory per composition under `--suite_dir` (see top-level README).

## Run

```bash
# Just the k sweep:
uv run python examples/k_classes/run.py \
    --suite_dir results/elite-search-suite \
    --output_dir results/ablation/k_classes \
    --mlip mattersim --device cuda \
    --k_values 1 2 3 5 8 \
    --batch_size 10 --n_repeats 3

# k sweep + no-cluster control at each k:
uv run python examples/k_classes/run.py \
    --suite_dir results/elite-search-suite \
    --output_dir results/ablation/k_classes \
    --mlip mattersim --device cuda \
    --k_values 1 2 3 5 8 --include_no_cluster \
    --batch_size 10 --n_repeats 3
```

## Plots to make from `summary.csv`

- x = `top_k`, y = `n_stable_01 / n_generated`, hue = `cluster_positives`
- Same with `n_pseudo_sun`, `best_e_hull`, `mean_e_hull`
- Token cost vs k (memory length grows ~linearly in k) — to argue the
  marginal gain is worth the prompt-token cost.
