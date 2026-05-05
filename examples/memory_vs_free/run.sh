#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${REPO_ROOT}"

SUITE_DIR="${SUITE_DIR:-results/single}"
OUT_ROOT="${OUT_ROOT:-results/memory_vs_free}"
PPD="${PPD:-data/2023-02-07-ppd-mp.pkl.gz}"
MLIP="${MLIP:-mattersim}"
DEVICE="${DEVICE:-cuda}"
MODEL="${MODEL:-gpt-4o-mini}"
COMPOSITIONS="${COMPOSITIONS:-Na3AlCl6 Ag6O2 Bi2F8}"
BATCH_SIZE="${BATCH_SIZE:-1}"
N_PROMPTS="${N_PROMPTS:-120}"
TARGET_VALID_STRUCTURES="${TARGET_VALID_STRUCTURES:-40}"
N_REPEATS="${N_REPEATS:-3}"
MAX_COMPLETION_TOKENS="${MAX_COMPLETION_TOKENS:-6000}"
MEMORY_TOP_K="${MEMORY_TOP_K:-4}"
MEMORY_WORST_K="${MEMORY_WORST_K:-4}"
PYTHON="${PYTHON:-python}"

read -r -a COMP_ARR <<< "${COMPOSITIONS}"

echo "=============================================================================="
echo "Memory vs memory-free 1-shot generation"
echo "  repo:         ${REPO_ROOT}"
echo "  suite_dir:    ${SUITE_DIR}"
echo "  compositions: ${COMP_ARR[*]}"
echo "  output:       ${OUT_ROOT}"
echo "  mlip/device:  ${MLIP} ${DEVICE}"
echo "  model:        ${MODEL}"
echo "  batch_size:   ${BATCH_SIZE}"
echo "  prompts:      ${N_PROMPTS}"
echo "  target valid: ${TARGET_VALID_STRUCTURES}"
echo "  repeats:      ${N_REPEATS}"
echo "  memory:       k=${MEMORY_TOP_K}, negatives=${MEMORY_WORST_K}, clustered pre+post"
echo "=============================================================================="

"${PYTHON}" examples/memory_vs_free/run.py \
  --suite_dir "${SUITE_DIR}" \
  --output_dir "${OUT_ROOT}" \
  --ppd "${PPD}" \
  --mlip "${MLIP}" \
  --device "${DEVICE}" \
  --model "${MODEL}" \
  --batch_size "${BATCH_SIZE}" \
  --n_prompts "${N_PROMPTS}" \
  --target_valid_structures "${TARGET_VALID_STRUCTURES}" \
  --n_repeats "${N_REPEATS}" \
  --max_completion_tokens "${MAX_COMPLETION_TOKENS}" \
  --memory_top_k "${MEMORY_TOP_K}" \
  --memory_worst_k "${MEMORY_WORST_K}" \
  --compositions "${COMP_ARR[@]}"

echo ""
echo "[done] Summary: ${OUT_ROOT}/summary.csv"
