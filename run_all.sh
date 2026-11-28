#!/usr/bin/env bash
# Runs every experiment for each seed sequentially. Usage: ./run_all.sh [seeds...]  (default: 0 1 2)
set -euo pipefail
cd "$(dirname "$0")"
SEEDS=("${@:-0 1 2}")
for seed in ${SEEDS[@]}; do
  for cfg in full_ft compress_drop compress_loop2 compress_loop2_inject loop_r2; do
    if [[ -f runs/${cfg}_s${seed}/summary.json ]]; then echo "skip ${cfg}_s${seed}"; continue; fi
    .venv/bin/python src/train.py --config configs/${cfg}.yaml --seed "$seed"
  done
done
.venv/bin/python src/analyze.py
