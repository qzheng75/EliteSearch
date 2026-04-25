#!/usr/bin/env bash
# Run the memory-ICL SUN agent on every composition under
# results/elite-search-suite/, then run SUN eval on each resulting
# *_unrelaxed.xyz.
#
# Usage:
#   scripts/run_memory_sun_suite.sh [SUITE_DIR]
#
# SUITE_DIR defaults to results/elite-search-suite.

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

SUITE_DIR="${1:-results/elite-search-suite}"
PPD="${PPD:-data/2023-02-07-ppd-mp.pkl.gz}"
MLIP="${MLIP:-mattersim}"
DEVICE="${DEVICE:-cuda}"
XYZ_NAME="sun_agent_memory_${MLIP}_results_unrelaxed.xyz"

if [[ ! -d "$SUITE_DIR" ]]; then
    echo "Suite directory not found: $SUITE_DIR" >&2
    exit 1
fi

EXTRA_GEN_ARGS=(${EXTRA_GEN_ARGS:-})
EXTRA_SUN_ARGS=(${EXTRA_SUN_ARGS:-})

RUN="uv run"

shopt -s nullglob
for comp_dir in "$SUITE_DIR"/*/; do
    comp_dir="${comp_dir%/}"
    composition="$(basename "$comp_dir")"

    if [[ ! -f "$comp_dir/results_all_generated.csv" || ! -f "$comp_dir/results_archive.csv" ]]; then
        echo "[skip] $composition: missing results_all_generated.csv or results_archive.csv"
        continue
    fi

    echo "======================================================================"
    echo "[gen] $composition  ($comp_dir)"
    echo "======================================================================"
    $RUN python scripts/run_agent_memory.py \
        --composition "$composition" \
        --dir "$comp_dir" \
        --ppd "$PPD" \
        --mlip "$MLIP" \
        --device "$DEVICE" \
        "${EXTRA_GEN_ARGS[@]}"

    xyz_path="$comp_dir/$XYZ_NAME"
    if [[ ! -f "$xyz_path" ]]; then
        echo "[warn] $composition: expected $xyz_path not found, skipping SUN eval"
        continue
    fi

    echo "----------------------------------------------------------------------"
    echo "[sun] $composition  ($xyz_path)"
    echo "----------------------------------------------------------------------"
    $RUN python scripts/run_sun_eval.py \
        --generated "$xyz_path" \
        --ppd "$PPD" \
        --mlip "$MLIP" \
        --device "$DEVICE" \
        "${EXTRA_SUN_ARGS[@]}"
done

echo "[done] suite complete."
