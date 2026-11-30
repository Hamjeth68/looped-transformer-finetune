#!/usr/bin/env bash
# Build a self-contained arXiv source bundle: paper/arxiv/ and loop-or-drop-v1-source.zip.
# arXiv cannot follow ../ paths, so figures are copied in and \graphicspath is rewritten.
# Usage: cd paper && ./make_arxiv.sh
set -euo pipefail
cd "$(dirname "$0")"
rm -rf arxiv loop-or-drop-v1-source.zip
mkdir -p arxiv/figures
tectonic --keep-intermediates main.tex >/dev/null      # produces main.bbl for arXiv
sed 's#\\graphicspath{{../figures/paper/}}#\\graphicspath{{figures/}}#' main.tex > arxiv/main.tex
cp numbers.tex results_table.tex references.bib main.bbl arxiv/
for f in $(grep -o 'includegraphics[^{]*{[^}]*}' main.tex | sed 's/.*{\(.*\)}/\1/'); do
  cp "../figures/paper/$f" arxiv/figures/
done
rm -f main.aux main.log main.out main.bbl main.blg
if grep -n 'XXXXXXXX\|\\todo{' arxiv/main.tex; then
  echo "WARNING: placeholders above are still in the manuscript" >&2
fi
(cd arxiv && tectonic main.tex >/dev/null && rm main.pdf)   # check the bundle builds on its own
(cd arxiv && zip -qr ../loop-or-drop-v1-source.zip .)
echo "built paper/arxiv/ and paper/loop-or-drop-v1-source.zip"
