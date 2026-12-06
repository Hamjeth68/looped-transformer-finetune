#!/usr/bin/env bash
# v3 fairness study. Stage 0 (layer ranking, no training) may run before registration; every
# training run (stages 1-3) starts ONLY after the v3 preregistration is public.
#   stage 0: python src/layer_importance.py          -> ledger/layer_importance.json (minutes)
#   stage 1: LR selection, 4 LRs x 4 arms, seed 100, 1k steps, WikiText-103
#   stage 2: confirmatory runs, 5 arms x seeds 0-2 (3k steps; x125 arm 3.75k), with downstream eval
#   stage 3: paired analysis -> ledger/paired_tests_v3.json
# Usage: caffeinate -is ./run_v3.sh <v3-preregistration-DOI>
set -euo pipefail
cd "$(dirname "$0")"
[[ "${1:-}" == 10.5281/zenodo.* ]] || { echo "usage: $0 <v3 preregistration DOI>  (register first)" >&2; exit 1; }
[[ -f ledger/layer_importance.json ]] || { echo "run stage 0 first: .venv/bin/python src/layer_importance.py" >&2; exit 1; }
echo "v3 preregistration: $1" | tee -a runs/v3_prereg_doi.txt
PY=.venv/bin/python

# stage 1: LR selection (selection uses the full validation split, never the test split)
$PY src/make_v3_configs.py --stage lr
for arm in v3_drop_best v3_loop_best v3_drop_ref v3_loop_ref; do
  [[ -f configs/v3/${arm}_lrsel.yaml ]] || continue          # ref arms absent if chosen block == 18-23
  for lr in 2e-5 5e-5 1e-4 2e-4; do
    [[ -f runs/${arm}_lrsel_lr$($PY -c "print(f'{float(\"$lr\"):g}')")_s100/summary.json ]] && continue
    $PY src/train.py --config configs/v3/${arm}_lrsel.yaml --seed 100 --lr "$lr"
  done
done
$PY src/make_v3_configs.py --stage confirm                    # writes the chosen LR into each config

# stage 2: confirmatory arms first, exploratory reference arms last
for seed in 0 1 2; do
  for arm in v3_drop_best v3_loop_best v3_drop_best_x125 v3_drop_ref v3_loop_ref; do
    [[ -f configs/v3/${arm}.yaml ]] || continue
    [[ -f runs/${arm}_s${seed}/summary.json ]] && continue
    $PY src/train.py --config configs/v3/${arm}.yaml --seed "$seed"
  done
done

# stage 3
$PY src/paired.py --study v3
