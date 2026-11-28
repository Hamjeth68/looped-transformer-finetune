#!/usr/bin/env bash
# Preregistered token-budget sweep. Start ONLY after the preregistration is on Zenodo.
# Usage: ./run_sweep.sh   (~15 h on an Apple M4)
set -euo pipefail
cd "$(dirname "$0")"
while pgrep -f "run_all.sh|run_followup.sh|run_backfill.sh" >/dev/null; do sleep 60; done
for budget in 1k 3k; do
  for seed in 0 1 2; do
    for v in compress_drop compress_loop2; do
      [[ -f runs/${v}_${budget}_s${seed}/summary.json ]] && continue
      .venv/bin/python src/train.py --config "configs/${v}_${budget}.yaml" --seed "$seed"
    done
  done
done
.venv/bin/python src/analyze.py
