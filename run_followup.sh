#!/usr/bin/env bash
# Waits for run_all.sh to finish, then runs the gate-LR follow-up for seeds 0-2 and re-analyzes.
set -euo pipefail
cd "$(dirname "$0")"
while pgrep -f run_all.sh >/dev/null; do sleep 60; done
for seed in 0 1 2; do
  [[ -f runs/compress_loop2_inject_glr_s${seed}/summary.json ]] && continue
  .venv/bin/python src/train.py --config configs/compress_loop2_inject_glr.yaml --seed "$seed"
done
.venv/bin/python src/analyze.py
