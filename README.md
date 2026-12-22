# Loop or Drop?

[![Paper DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24665636.svg)](https://doi.org/10.5281/zenodo.24665636)
[![Preregistration DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24621749.svg)](https://doi.org/10.5281/zenodo.24621749)
[![v3 results DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25460377.svg)](https://doi.org/10.5281/zenodo.25460377)

Code, data and paper for **Loop or Drop? A Parameter-Matched Control and an Evidence Audit for
Retrofitting Recurrence into Pretrained Language Models** (Hamjeth Misree, 2026).

- Paper: https://doi.org/10.5281/zenodo.24665636 (PDF and LaTeX source in [`paper/`](paper/))
- Preregistration (registered before the budget sweep): https://doi.org/10.5281/zenodo.24621749
- Follow-up preregistrations: [v2](https://doi.org/10.5281/zenodo.24885822) (larger training budget)
  and [v3](https://doi.org/10.5281/zenodo.24886037) (fairness study)
- Hugging Face dataset: [`Hamjeth/loop-or-drop`](https://huggingface.co/datasets/Hamjeth/loop-or-drop)
  (currently private, see [below](#hugging-face-dataset))
- v3 fairness follow-up results (separate record, preregistered at https://doi.org/10.5281/zenodo.24886037): https://doi.org/10.5281/zenodo.25460377

## Result in brief

Many papers turn a pretrained LM into a looped (weight-tied, recurrent-depth) model, but most
remove layers **and** add a loop at the same time. The missing control is the same model with the
same layers removed and **no** loop, trained identically. On SmolLM2-135M (3 seeds, paired
bootstrap, preregistered):

| fine-tuning steps | drop 6 layers | drop 6 + loop 6 others ×2 | Δ loss (loop − drop) | verdict |
|---|---|---|---|---|
| 1,000 | 34.54 ppl | 34.30 ppl | −0.0070 nats [−0.0088, −0.0052] | loop better |
| 3,000 | 31.21 ppl | 30.92 ppl | −0.0093 nats [−0.0115, −0.0072] | loop better |

Looping helps in every seed, but the gain stays inside the preregistered ±0.02-nat margin set as
the smallest gain worth its ~25% extra layer compute. Both compressed models remain worse than the
untouched pretrained model (26.13 ppl). The repo also contains a full-text audit of five recent
retrofitting papers against a six-item control protocol ([`ledger/`](ledger/)).

All numbers in the paper are generated from logged runs by `src/paired.py` and
`src/paper_numbers.py`; nothing is typed by hand.

## Hugging Face dataset

[`Hamjeth/loop-or-drop`](https://huggingface.co/datasets/Hamjeth/loop-or-drop) is a copy of this
study's committed files. It is **private** for now, so the link returns "not found" unless you are
signed in with an account that has access.

It is an archive of code, results and paper, not a table of training examples, so the dataset viewer
is off and `datasets.load_dataset` is not the way to read it. Download the files instead:

```bash
hf auth login                                  # an account with access
hf download Hamjeth/loop-or-drop --repo-type dataset --local-dir loop-or-drop
```

| included | left out |
|---|---|
| `src/`, `configs/`, `tests/`, run scripts | `data/` (tokenised WikiText blocks) |
| `runs/`, `runs_superseded/`, `results.md` | `*.log`, `*.pt` |
| `ledger/`, `figures/`, `paper/` | ONNX model exports |
| `viz/`, `README.md`, `LICENSE`, `CITATION.cff` | `.env`, `docs/`, notes, drafts, upload instructions, `paper/tmlr/` |

The training and evaluation data are not redistributed. The scripts load them from their original
Hugging Face repositories (for example `Salesforce/wikitext`).

### Publishing

[`publish_hf.py`](publish_hf.py) uploads the files in the last git commit (`HEAD`), so uncommitted
changes are never sent. It stops if it finds a secret-like string or if the target repository is neither
private nor gated (access requests on).

```bash
.venv/bin/python publish_hf.py             # dry run: file count and size, no network
.venv/bin/python publish_hf.py --upload    # upload, using HF_TOKEN from .env
```

The workflow [`publish-hf.yml`](.github/workflows/publish-hf.yml) runs the same upload on each push to
`v3-fairness`. It authenticates through a Hugging Face Trusted Publisher, so no token is stored in
GitHub.

## Citation

```bibtex
@misc{misree2026loopordrop,
  title     = {Loop or Drop? A Parameter-Matched Control and an Evidence Audit for Retrofitting
               Recurrence into Pretrained Language Models},
  author    = {Misree, Hamjeth},
  year      = {2026},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.24665636},
  url       = {https://doi.org/10.5281/zenodo.24665636}
}
```

GitHub's "Cite this repository" button uses [`CITATION.cff`](CITATION.cff).

## What the experiment does

Take a small pretrained model, rewire part of its layer stack into a **looped block**, fine-tune
on WikiText-2, and compare against an ordinary fine-tune and against simply deleting layers. The
central comparison (`compress_loop2` vs `compress_drop`) is **parameter-matched** (same 24
pretrained layers), not compute-matched: the looped arm uses ~25% more layer compute. The
compute-matched partner of `compress_loop2` (depth 30) is `full_ft`.

## Setup

| item | choice | why |
|---|---|---|
| model | `HuggingFaceTB/SmolLM2-135M` (30 layers, Llama arch, Apache-2.0) | small enough to fine-tune on an M4 laptop in minutes |
| data | WikiText-2 raw (`Salesforce/wikitext`), 256-token blocks | standard perplexity benchmark with a fixed test split |
| training | AdamW (β 0.9/0.95), lr 5e-5, 30-step warmup, cosine to 10%, batch 8×256, grad-clip 1.0, fp32 | identical for every variant |
| eval | token-weighted cross-entropy on the **full** test split; val subset (128 blocks) during training | |
| seeds | 0, 1, 2 | paired by seed: same seed ⇒ same data order |
| budgets | 300 (exploratory), 1,000 and 3,000 steps (preregistered) | `configs/*_1k.yaml`, `*_3k.yaml` |

## Variants (`configs/`)

Layer plans use the syntax `"0-11, (12-17)x2, 24-29"` = layers 0–11 once, block 12–17 twice with
shared weights, then 24–29 (layers 18–23 removed). See `src/looped.py`.

| config | plan | effective depth | unique layers | tests |
|---|---|---|---|---|
| `full_ft` | `0-29` | 30 | 30 | control: normal fine-tune |
| `loop_r2` | `0-11, (12-17)x2, 18-29` | 36 | 30 | more compute, no new params |
| `compress_drop` | `0-11, 12-17, 24-29` | 24 | 24 | control: just delete 6 layers |
| `compress_loop2` | `0-11, (12-17)x2, 24-29` | 30 | 24 | delete 6 layers, re-use 6 others → same compute as `full_ft` |
| `compress_loop2_inject` | same + input injection | 30 | 24 | gated re-injection of the loop-entry state (`h += g_k · h_entry`, g zero-init) |
| `compress_loop2_inject_glr` | same, gate LR 1e-2 | 30 | 24 | exploratory: does the gate need its own learning rate? |

Implementation details that matter:

- Weight tying is real: the same `nn.Module` appears at several positions, so gradients from each
  iteration accumulate into one set of weights (tested in `tests/`).
- Each position gets its own attention `layer_idx`, so KV-cached generation stays correct with
  shared weights (tested: cached == uncached greedy output).
- Injection gates start at 0, so the injected model is identical to the plain looped one at step 0.
- Removed layers are frozen and excluded from the optimizer; "unique layers"/"layer params" count only layers in use.

Logged per run (`runs/<config>_s<seed>/`): per-step train loss, LR, gradient norm; val loss every 50
steps; test loss before surgery, right after surgery, and after fine-tuning; relative weight change
`‖W₁−W₀‖/‖W₀‖` per pretrained layer; test-time loop sweep r ∈ {1,2,3,4,6}; greedy samples before/after.

## Reproduce

Everything runs on one Apple M4 laptop (MPS); CUDA and CPU also work.

```bash
cd looped-transformer-finetune
uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python -m pytest -q tests          # surgery correctness (tiny random model, no download)

./run_all.sh 0 1 2                           # 300-step runs, all variants (~10–20 min each)
./run_sweep.sh                               # preregistered 1k/3k budget sweep (~15 h)

.venv/bin/python src/analyze.py              # -> results.md, figures/*.png
.venv/bin/python src/paired.py               # paired bootstrap -> ledger/paired_tests.json
.venv/bin/python src/paper_numbers.py        # -> paper/numbers.tex, paper/results_table.tex
.venv/bin/python src/paper_figures.py        # -> figures/paper/*.pdf
cd paper && tectonic main.tex                # -> paper/main.pdf
```

### Optional loop-state diagnostic (exploratory)

`src/probe_loops.py` measures linear-probe retention of token identity and position across
successive loop iterations, plus a test-time loop-depth loss sweep. It is an exploratory
mechanistic diagnostic, not a preregistered v3 outcome. It uses a deterministic randomized
block-level fit/score split and records the split indices, token-block hash, model revision, and
source commit in its JSON output. Use a fresh output path: the command refuses to overwrite an
existing result.

```bash
.venv/bin/python src/probe_loops.py \
  --plan '0-11, (12-17)x2, 24-29' --loops 8 --blocks 64 --split-seed 0 \
  --out probes/surgery_untrained_split0.json
```

### SurgeryBench MVP (comparison planning only)

`surgerybench` is a separate product-facing prototype. It creates a non-overwriting, machine-
readable comparison plan for an unchanged baseline, a layer-removal control, and a looped model.
It deliberately **does not** start fine-tuning or claim that a latency target has been met. The
first MVP supports the repository's public WikiText-2 setup only; arbitrary task adapters and
execution are future work.

```bash
uv pip install --python .venv/bin/python --no-deps --editable .
.venv/bin/surgerybench init my-evaluation-config.yaml
.venv/bin/surgerybench compare \
  --model HuggingFaceTB/SmolLM2-135M \
  --task my-evaluation-config.yaml \
  --goal 'reduce latency by 25%' \
  --variants baseline,drop,loop \
  --seeds 0,1,2
```

The final command writes an immutable plan to `surgerybench-out/`. Review and preregister that
plan before any outcome-producing runs.

To create isolated, frozen per-arm configs without starting training:

```bash
surgerybench execute \
  --plan surgerybench-out/comparison-plan-<timestamp>-<id>.json
```

This prepares a separate execution manifest under `surgerybench-out/executions/` and refuses to
overwrite either a prior SurgeryBench execution or a directory in `runs/`. It starts no training
until you rerun the same command with `--confirm`. Confirmed execution can use substantial local
compute and may download the public model or dataset if it is not already cached.

Single run: `.venv/bin/python src/train.py --config configs/compress_loop2.yaml --seed 0`.
Use `caffeinate -is` on macOS so long runs are not paused by sleep.

## v3 fairness study (published, tag `v3-results-1.0`)

v3 asks whether looping still beats removal when the removed block is chosen well, each arm's
learning rate is tuned, and training compute is matched. Preregistration:
https://doi.org/10.5281/zenodo.24886037. Results report, preregistration PDF and source archive:
https://doi.org/10.5281/zenodo.25460377 (`paper/v3_results.pdf`).

```bash
.venv/bin/python src/layer_importance.py     # stage 0, no training -> ledger/layer_importance.json
caffeinate -is ./run_v3.sh 10.5281/zenodo.24886037   # LR selection, 5 arms x 3 seeds, paired tests
.venv/bin/python src/downstream.py --pretrained --limit 50   # optional pipeline check
```

Run only one `run_v3.sh` at a time: it skips a run only after that run's `summary.json` exists, so a
second copy would write into the same run directory.

## Repository map

| path | contents |
|---|---|
| `src/` | training (`train.py`), layer surgery (`looped.py`), analysis, paired tests, paper numbers and figures |
| `configs/` | one YAML per variant and budget |
| `runs/<config>_s<seed>/` | per-run metrics, summary, per-block test losses, samples |
| `ledger/` | paired-test results, protocol audit (`protocol_audit.json`), per-claim audit (`claims.json`) |
| `paper/` | manuscript, preregistration, generated numbers, arXiv bundle script |
| `publish_hf.py`, `.github/workflows/` | Hugging Face dataset upload |
| `viz/` | ONNX export |
| `runs_superseded/` | original 300-step runs replaced by identical re-runs that also log per-block losses |

## Licence

- Code, configs and scripts: MIT (see [`LICENSE`](LICENSE)).
- Paper, preregistrations, and the author's results, ledger and figures:
  [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
- Third-party material, including model and benchmark data, keeps its original terms.
