#!/usr/bin/env bash
# Runs everything still outstanding, strictly in sequence (no pgrep-based waiting, which deadlocked
# when scripts were chained in one shell command):
#   1. gate-LR follow-up, seeds 0-2                         (~45 min)
#   2. backfill: re-run runs that lack test_block_losses.json (~1.75 h)
#   3. with --sweep only: the preregistered budget sweep     (~15 h)
#      Pass --sweep ONLY after the preregistration is published on Zenodo.
# Usage: caffeinate -is ./run_remaining.sh [--sweep]
set -euo pipefail
cd "$(dirname "$0")"

for seed in 0 1 2; do
  [[ -f runs/compress_loop2_inject_glr_s${seed}/summary.json ]] && continue
  .venv/bin/python src/train.py --config configs/compress_loop2_inject_glr.yaml --seed "$seed"
done

mkdir -p runs_superseded
for d in runs/*_s[0-9]; do
  [[ -f $d/summary.json && ! -f $d/test_block_losses.json ]] || continue
  name=$(basename "$d"); cfg=${name%_s*}; seed=${name##*_s}
  mv "$d" "runs_superseded/$name"
  .venv/bin/python src/train.py --config "configs/$cfg.yaml" --seed "$seed"
done

if [[ "${1:-}" == "--sweep" ]]; then
  ./run_sweep.sh   # the preregistered runner; it skips runs that already have summary.json
fi

.venv/bin/python src/analyze.py
.venv/bin/python src/paired.py
.venv/bin/python src/paper_numbers.py
