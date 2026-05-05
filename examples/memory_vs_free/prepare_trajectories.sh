#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${REPO_ROOT}"

OUT_ROOT="${OUT_ROOT:-results/single}"
PPD="${PPD:-data/2023-02-07-ppd-mp.pkl.gz}"
MLIP="${MLIP:-mattersim}"
DEVICE="${DEVICE:-cuda}"
MODEL="${MODEL:-gpt-4o-mini}"
COMPOSITIONS="${COMPOSITIONS:-Na3AlCl6 Ag6O2 Bi2F8}"
ITERS="${ITERS:-25}"
BATCH_SIZE="${BATCH_SIZE:-5}"
ARCHIVE_K="${ARCHIVE_K:-20}"
N_DEMOS="${N_DEMOS:-5}"
TEMPERATURE="${TEMPERATURE:-0.8}"
MAX_RETRIES="${MAX_RETRIES:-3}"
SKIP_EXISTING="${SKIP_EXISTING:-1}"
PYTHON="${PYTHON:-python}"

read -r -a COMP_ARR <<< "${COMPOSITIONS}"

SKIP_FLAG=()
if [[ "${SKIP_EXISTING}" == "1" ]]; then
  SKIP_FLAG=(--skip_existing)
fi

echo "=============================================================================="
echo "Prepare EliteSearch trajectories for memory-vs-free"
echo "  repo:         ${REPO_ROOT}"
echo "  output_dir:   ${OUT_ROOT}"
echo "  compositions: ${COMP_ARR[*]}"
echo "  mlip/device:  ${MLIP} ${DEVICE}"
echo "  model:        ${MODEL}"
echo "  iters:        ${ITERS}"
echo "  batch_size:   ${BATCH_SIZE}"
echo "  archive_k:    ${ARCHIVE_K}"
echo "  n_demos:      ${N_DEMOS}"
echo "  skip_existing:${SKIP_EXISTING}"
echo "=============================================================================="

"${PYTHON}" scripts/run_eval_suite_elite.py \
  --ppd "${PPD}" \
  --iters "${ITERS}" \
  --batch_size "${BATCH_SIZE}" \
  --archive_k "${ARCHIVE_K}" \
  --n_demos "${N_DEMOS}" \
  --model "${MODEL}" \
  --temperature "${TEMPERATURE}" \
  --max_retries "${MAX_RETRIES}" \
  --device "${DEVICE}" \
  --output_dir "${OUT_ROOT}" \
  --mlip "${MLIP}" \
  "${SKIP_FLAG[@]}" \
  --compositions "${COMP_ARR[@]}"

echo ""
echo "[done] Trajectories under: ${OUT_ROOT}/<composition>/"
echo "       Expected files: results_all_generated.csv and results_archive.csv"
