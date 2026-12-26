# Loop or Drop?

Code, data and paper for "Loop or Drop? A Parameter-Matched Control and an Evidence Audit for Retrofitting Recurrence into Pretrained Language Models" (preregistered; paper and preregistration on Zenodo).

- Tests: `.venv/bin/python -m pytest -q tests` (surgery correctness on a tiny random model, no download).
- Model surgery: `src/looped.py`. Training: `src/train.py`. Analysis: `src/paired.py` (paired bootstrap), `src/paper_numbers.py` and `src/paper_figures.py` generate every number and figure in `paper/`.
- Runs live in `runs/`; superseded runs stay in `runs_superseded/`. Never delete or overwrite runs.
- Numbers in the paper are generated, never typed. Load the `research-integrity` skill before touching results, `paper/`, `results.md` or `outreach/`.
- `publish_hf.py` uploads to Hugging Face. Only he runs it.
