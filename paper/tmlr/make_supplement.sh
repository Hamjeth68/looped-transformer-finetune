#!/usr/bin/env bash
# Build an anonymised code/data supplement for double-blind review: paper/tmlr/supplement.zip
set -euo pipefail
cd "$(dirname "$0")/../.."
OUT=paper/tmlr/supplement; rm -rf "$OUT" paper/tmlr/supplement.zip; mkdir -p "$OUT"
cp -R src configs tests ledger runs requirements.txt run_all.sh run_sweep.sh run_remaining.sh "$OUT"/
mkdir -p "$OUT/figures" && cp -R figures/paper "$OUT/figures/"
sed -e 's/^\\author{.*}$/\\author{Anonymous}/' -e 's/ on Zenodo\././' paper/prereg/prereg.tex > "$OUT/preregistration.tex"
find "$OUT" -name __pycache__ -prune -exec rm -rf {} +
cat > "$OUT/README.md" <<'MD'
# Supplementary code and data (anonymised for review)

Reproduces every number and figure in the submission. See `src/` for training (`train.py`), layer
surgery (`looped.py`), paired bootstrap (`paired.py`) and paper numbers/figures. `runs/` holds the
logged runs (metrics, summaries, per-block test losses); `ledger/` holds the paired tests and the
protocol audit with page references; `preregistration.tex` is the registered analysis plan.

    pip install -r requirements.txt
    python -m pytest -q tests
    ./run_all.sh 0 1 2 && ./run_sweep.sh
    python src/paired.py && python src/paper_numbers.py && python src/paper_figures.py
MD
if grep -rIil "misree\|hamjeth\|orcid\|healthelic\|github.com/Hamjeth" "$OUT"; then
  echo "ERROR: identifying text found in the files above" >&2; exit 1
fi
(cd "$OUT" && zip -qr ../supplement.zip .) && rm -rf "$OUT"
echo "built paper/tmlr/supplement.zip ($(du -h paper/tmlr/supplement.zip | cut -f1))"
