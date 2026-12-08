#!/usr/bin/env bash
# v2 budget study on WikiText-103 training data. Start ONLY after the v2 preregistration is public.
#   confirmatory: 10k steps, seeds 0-2, both arms   (~33 h on an Apple M4)
#   exploratory : full fine-tune 10k steps, seeds 0-2 (compute-matched control, ~16 h)
#   exploratory : 30k steps, seed 0, both arms      (~33 h)
# Usage: caffeinate -is ./run_v2.sh <v2-preregistration-DOI>
set -euo pipefail
cd "$(dirname "$0")"
# Hub auth: load only HF_TOKEN from .env (other variables there would change the run environment)
if [[ -z "${HF_TOKEN:-}" && -f .env ]]; then
  HF_TOKEN="$(sed -n 's/^HF_TOKEN=//p' .env | tr -d '\r"')"
  [[ -n "$HF_TOKEN" ]] && export HF_TOKEN
fi
[[ "${1:-}" == 10.5281/zenodo.* ]] || { echo "usage: $0 <v2 preregistration DOI>  (register first)" >&2; exit 1; }
echo "v2 preregistration: $1" | tee -a runs/v2_prereg_doi.txt
for seed in 0 1 2; do
  for v in compress_drop compress_loop2; do
    [[ -f runs/${v}_wt103_10k_s${seed}/summary.json ]] && continue
    .venv/bin/python src/train.py --config "configs/${v}_wt103_10k.yaml" --seed "$seed"
  done
done
.venv/bin/python src/paired.py --study v2      # confirmatory result is final at this point
for seed in 0 1 2; do
  [[ -f runs/full_ft_wt103_10k_s${seed}/summary.json ]] && continue
  .venv/bin/python src/train.py --config configs/full_ft_wt103_10k.yaml --seed "$seed"
done
.venv/bin/python src/paired.py --study v2
for v in compress_drop compress_loop2; do
  [[ -f runs/${v}_wt103_30k_s0/summary.json ]] && continue
  .venv/bin/python src/train.py --config "configs/${v}_wt103_30k.yaml" --seed 0
done
.venv/bin/python src/paired.py --study v2
