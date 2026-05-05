#!/usr/bin/env bash
# -----------------------------------------------------------------------------
# Run all memory ablations (hard_examples → relax_stage → k_classes).
#
# Prerequisite (per composition): EliteSearch trajectory in
#   <SUITE_DIR>/<composition>/results_all_generated.csv
#   <SUITE_DIR>/<composition>/results_archive.csv
#
# Default layout matches a single-comp run:
#   results/single/Na3AlCl6/*.csv   → set SUITE_DIR=results/single
#
# Environment (override as needed):
#   SUITE_DIR          default: results/single
#   COMPOSITIONS       space-separated formula list; default: Na3AlCl6
#   OUT_ROOT           default: results/ablation
#   PPD                default: data/2023-02-07-ppd-mp.pkl.gz
#   MLIP               chgnet|mattersim  default: mattersim
#   DEVICE             passed to MatterSim/CHGNet  default: cuda
#   MODEL              LLM model id  default: gpt-4o-mini
#
# Per LLM call (each condition × repeat): BATCH_SIZE controls how many
# structures a single completion asks for. Large BATCH_SIZE often fails
# structured parsing on chat models. For larger experiments, prefer many
# one-structure rounds:
#   ONE_STRUCTURE_ROUNDS=80 TARGET_VALID_STRUCTURES=40 ...
# This sets BATCH_SIZE=1, runs up to 80 LLM calls, and stops after 40 valid
# evaluated structures if it gets there.
#
#   BATCH_SIZE / N_GENERATED_TARGET   default: 10
#   N_PROMPTS / ROUNDS_PER_CONDITION  default: 1
#   ONE_STRUCTURE_ROUNDS              optional alias: BATCH_SIZE=1 and N_PROMPTS=value
#   MAX_ATTEMPTS_PER_PROMPT           default: 1
#   MAX_LLM_CALLS                     optional; default: N_PROMPTS * MAX_ATTEMPTS_PER_PROMPT
#   TARGET_VALID_STRUCTURES           optional early stop after N valid evaluated structures
#   TARGET_STRUCTURES                 alias for TARGET_VALID_STRUCTURES
#   MAX_COMPLETION_TOKENS  optional; if unset, Python auto: min(128k, max(16k,3500*batch))
#   OPENAI_CHAT_OUT_CAP    hard cap on completion tokens (default 16384 in llm_gen_memory).
#                          gpt-4o-mini rejects much larger values → empty generations.
#   ELITESEARCH_NO_COMPLETION_CAP=1  disable that cap (for models with high output limits).
#   N_REPEATS          per-condition LLM stochastic repeats  default: 3
#   SKIP_EXISTING      1 = skip combos that already have results.csv  default: 0
#   INCLUDE_NO_CLUSTER k_classes: 1 adds k=N_no_cluster controls  default: 1
#   K_VALUES           k sweep for k_classes  default: "1 2 3 5 8"
# -----------------------------------------------------------------------------
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

PPD="${PPD:-data/2023-02-07-ppd-mp.pkl.gz}"
if [[ ! -f "${PPD}" ]]; then
  echo "WARN: PPD file not found at ${PPD} (cwd=$(pwd)); set PPD=/abs/path" >&2
fi

SUITE_DIR="${SUITE_DIR:-results/single}"
OUT_ROOT="${OUT_ROOT:-results/ablation}"
MLIP="${MLIP:-mattersim}"
DEVICE="${DEVICE:-cuda}"
MODEL="${MODEL:-gpt-4o-mini}"
N_PROMPTS="${N_PROMPTS:-${ROUNDS_PER_CONDITION:-1}}"
if [[ -n "${ONE_STRUCTURE_ROUNDS:-}" ]]; then
  BATCH_SIZE="1"
  N_PROMPTS="${ONE_STRUCTURE_ROUNDS}"
elif [[ -n "${N_GENERATED_TARGET:-}" ]]; then
  BATCH_SIZE="${N_GENERATED_TARGET}"
else
  BATCH_SIZE="${BATCH_SIZE:-10}"
fi
MAX_ATTEMPTS_PER_PROMPT="${MAX_ATTEMPTS_PER_PROMPT:-1}"
TARGET_VALID_STRUCTURES="${TARGET_VALID_STRUCTURES:-${TARGET_STRUCTURES:-}}"
N_REPEATS="${N_REPEATS:-3}"
SKIP_EXISTING="${SKIP_EXISTING:-0}"
INCLUDE_NO_CLUSTER="${INCLUDE_NO_CLUSTER:-1}"
K_VALUES="${K_VALUES:-1 2 3 5 8}"

PYTHON="${PYTHON:-python}"

read -r -a COMP_ARR <<< "${COMPOSITIONS:-Na3AlCl6}"
COMP_ARGS=(--compositions "${COMP_ARR[@]}")

SKIP_FLAG=()
if [[ "${SKIP_EXISTING}" == "1" ]]; then
  SKIP_FLAG=(--skip_existing)
fi

echo "=============================================================================="
echo "EliteSearch ablation suite"
echo "  repo:        ${REPO_ROOT}"
echo "  suite_dir:   ${SUITE_DIR}"
echo "  compositions:${COMP_ARR[*]}"
echo "  output:      ${OUT_ROOT}/"
echo "  mlip/device: ${MLIP} ${DEVICE}"
echo "  model:       ${MODEL}"
echo "  batch_size:  ${BATCH_SIZE}"
echo "  prompts:     ${N_PROMPTS}  attempts/prompt: ${MAX_ATTEMPTS_PER_PROMPT}"
if [[ -n "${MAX_LLM_CALLS:-}" ]]; then
  echo "  max calls:   ${MAX_LLM_CALLS}"
else
  echo "  max calls:   auto (${N_PROMPTS} × ${MAX_ATTEMPTS_PER_PROMPT})"
fi
if [[ -n "${TARGET_VALID_STRUCTURES:-}" ]]; then
  echo "  target valid:${TARGET_VALID_STRUCTURES}"
fi
echo "=============================================================================="

run_one () {
  local name="$1"
  shift
  echo ""
  echo ">>> ${name}"
  "${PYTHON}" "$@"
}

COMMON=(
  --suite_dir "${SUITE_DIR}"
  --ppd "${PPD}"
  --mlip "${MLIP}"
  --device "${DEVICE}"
  --model "${MODEL}"
  --batch_size "${BATCH_SIZE}"
  --n_prompts "${N_PROMPTS}"
  --max_attempts_per_prompt "${MAX_ATTEMPTS_PER_PROMPT}"
  --n_repeats "${N_REPEATS}"
  "${SKIP_FLAG[@]}"
)

if [[ -n "${MAX_LLM_CALLS:-}" ]]; then
  COMMON+=(--max_llm_calls "${MAX_LLM_CALLS}")
fi

if [[ -n "${TARGET_VALID_STRUCTURES:-}" ]]; then
  COMMON+=(--target_valid_structures "${TARGET_VALID_STRUCTURES}")
fi

if [[ -n "${MAX_COMPLETION_TOKENS:-}" ]]; then
  COMMON+=(--max_completion_tokens "${MAX_COMPLETION_TOKENS}")
fi

# --- Hard negatives ---
run_one hard_examples examples/hard_examples/run.py \
  "${COMMON[@]}" \
  --output_dir "${OUT_ROOT}/hard_examples" \
  "${COMP_ARGS[@]}"

# --- Relaxed vs unrelaxed in memory ---
run_one relax_stage examples/relax_stage/run.py \
  "${COMMON[@]}" \
  --output_dir "${OUT_ROOT}/relax_stage" \
  "${COMP_ARGS[@]}"

# --- k sweep (+ optional no-cluster controls) ---
K_EXTRA=()
if [[ "${INCLUDE_NO_CLUSTER}" == "1" ]]; then
  K_EXTRA=(--include_no_cluster)
fi

read -r -a KV_ARR <<< "${K_VALUES}"
run_one k_classes examples/k_classes/run.py \
  "${COMMON[@]}" \
  --output_dir "${OUT_ROOT}/k_classes" \
  "${COMP_ARGS[@]}" \
  "${K_EXTRA[@]}" \
  --k_values "${KV_ARR[@]}"

echo ""
echo "[done] All ablations finished."
echo "  Summaries: ${OUT_ROOT}/*/summary.csv"
