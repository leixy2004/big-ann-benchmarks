#!/bin/bash
set -euo pipefail

ALGORITHMS=("gammafresh")
DATASETS=("random-xs")
RUNBOOKS=("0.001" "0.01" "0.1" "1.0" "10.0" "100.0")

for RUN in "${RUNBOOKS[@]}"; do
  for ALGO in "${ALGORITHMS[@]}"; do
    for DS in "${DATASETS[@]}"; do
      echo "Running gamma sweep with algorithm: $ALGO, dataset: $DS, gamma: $RUN"
      python3 run.py --neurips23track congestion --algorithm "$ALGO" --nodocker --rebuild --runbook_path neurips23/runbooks/congestion/gamma_sweep/gamma_"$RUN".yaml --dataset "$DS"
    done
  done
done

echo "Gamma sweep experiments completed."
