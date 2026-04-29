#!/bin/bash
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
ROOT_DIR=$(cd "${SCRIPT_DIR}/.." && pwd)

RUN_GT=${RUN_GT:-true}
RUN_BENCH=${RUN_BENCH:-true}
RUN_GAMMA_SWEEP=${RUN_GAMMA_SWEEP:-true}

SECTIONS=(
  general
  eventRates
  batchSizes
  bulkDeletion
  batchDeletion
  randomDrop
  randomContamination
  conceptDrifts
  multiModal
  wordContamination
  algorithm_opt
)

run_section() {
  local section="$1"
  local compute_script="${SCRIPT_DIR}/compute_${section}.sh"
  local run_script="${SCRIPT_DIR}/run_${section}.sh"
  if [[ "${RUN_GT}" == "true" && -f "${compute_script}" ]]; then
    bash "${compute_script}"
  fi
  if [[ "${RUN_BENCH}" == "true" && -f "${run_script}" ]]; then
    bash "${run_script}"
  fi
}

cd "${ROOT_DIR}"

for section in "${SECTIONS[@]}"; do
  echo "===== Reproducing section: ${section} ====="
  run_section "${section}"
done

if [[ "${RUN_GAMMA_SWEEP}" == "true" ]]; then
  echo "===== Running GammaFresh gamma sweep ====="
  if [[ "${RUN_GT}" == "true" ]]; then
    bash "${SCRIPT_DIR}/compute_gammaSweep.sh"
  fi
  if [[ "${RUN_BENCH}" == "true" ]]; then
    bash "${SCRIPT_DIR}/run_gammaSweep.sh"
  fi
fi

echo "Paper reproduction workflow completed."
