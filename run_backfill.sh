#!/usr/bin/env bash
# Re-runs the runs that finished before per-block test losses were saved (needed for the paired
# test). Waits for run_all.sh / run_followup.sh, archives the old run dirs, then re-runs them.
set -euo pipefail
cd "$(dirname "$0")"
while pgrep -f "run_all.sh|run_followup.sh" >/dev/null; do sleep 60; done
mkdir -p runs_superseded
for d in runs/*_s[0-9]; do
  [[ -f $d/summary.json && ! -f $d/test_block_losses.json ]] || continue
  name=$(basename "$d"); cfg=${name%_s*}; seed=${name##*_s}
  mv "$d" "runs_superseded/$name"
  .venv/bin/python src/train.py --config "configs/$cfg.yaml" --seed "$seed"
done
.venv/bin/python src/analyze.py
