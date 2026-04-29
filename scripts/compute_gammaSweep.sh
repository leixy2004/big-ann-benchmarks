#!/bin/bash
set -euo pipefail

DATASETS=("random-xs")
RUNBOOKS=("0.001" "0.01" "0.1" "1.0" "10.0" "100.0")

for RUN in "${RUNBOOKS[@]}"; do
  for DS in "${DATASETS[@]}"; do
    python3 benchmark/congestion/compute_gt.py --runbook neurips23/runbooks/congestion/gamma_sweep/gamma_"$RUN".yaml --dataset "$DS" --gt_cmdline_tool ~/DiskANN/build/apps/utils/compute_groundtruth
  done
done

echo "Gamma sweep ground truth completed."
