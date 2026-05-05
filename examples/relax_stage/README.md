# Pre/post-relax ablation (1-shot memory ICL)

Tests **what geometry signal** in the trajectory most helps a 1-shot LLM:
the relaxed answer, the raw proposal, or both as a paired "lesson".

## Conditions

| name        | structure_stage | include_pre_relax_memory | what's in the prompt                                  |
| ----------- | --------------- | ------------------------ | ----------------------------------------------------- |
| `post_only` | `post_relax`    | False                    | Post-relax POSCARs only                               |
| `pre_only`  | `pre_relax`     | False                    | Pre-relax (raw LLM proposals) only                    |
| `pre_post`  | `post_relax`    | True                     | Post-relax + paired pre-relax for each example        |

Family clustering, `top_k`, `worst_k`, `min_gap`, hard-negative mode
(`paired_family`), batch size, model, and MLIP are held fixed.

> Why `pre_post` clusters with `post_relax`: families should be defined
> by what the MLIP actually converges to (otherwise pre-relax garbage
> coordinates can fragment a single basin into many "families"). Only
> the *display* gains the pre-relax companion. This keeps the ablation
> a single-factor comparison.

## What you need first

A trajectory per composition under `--suite_dir` (see top-level README).

## Run

```bash
uv run python examples/relax_stage/run.py \
    --suite_dir results/elite-search-suite \
    --output_dir results/ablation/relax_stage \
    --mlip mattersim --device cuda \
    --batch_size 10 --n_repeats 3
```

## Outputs

Same layout as the other ablations; `summary.csv` has one row per
`(composition, condition, repeat)`.

## What to read off the summary

- Compare `post_only` vs `pre_post`: is the pre-relax companion adding
  signal, or just inflating the prompt?
- Compare `post_only` vs `pre_only`: is the relaxed geometry the
  necessary teacher (MLIP grounding), or do raw proposals already
  suffice?
- Compare `pre_only` vs `pre_post`: how much of the gain comes from
  having the relaxed answer at all.
