# Looped-transformer surgery on a pretrained LM

Experiment: take a small open-source pretrained model from Hugging Face, rewire part of its layer
stack into a **looped (weight-tied, recurrent-depth) block**, fine-tune it on WikiText-2, and
compare loss/perplexity against an ordinary fine-tune and against simply deleting layers.

Research question: **can looping a block of pretrained layers recover the quality lost when other
layers are removed, at equal compute?** And secondarily: does extra depth from re-using weights
(no new parameters) help, and does the trained model tolerate a different loop count at test time?

## Setup

| item | choice | why |
|---|---|---|
| model | `HuggingFaceTB/SmolLM2-135M` (30 layers, Llama arch, Apache-2.0) | small enough to fine-tune on an M4 laptop in minutes |
| data | WikiText-2 raw (`Salesforce/wikitext`), 256-token blocks | standard perplexity benchmark with a fixed test split |
| training | AdamW (β 0.9/0.95), lr 5e-5, 30-step warmup, cosine to 10%, batch 8×256, 300 steps (~0.6M tokens), grad-clip 1.0, fp32 | identical for every variant |
| eval | token-weighted cross-entropy on the **full** test split; val subset (128 blocks) during training | |
| seeds | 0, 1, 2 | report mean ± std |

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

```bash
cd looped-transformer-finetune
uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python -m pytest -q tests          # surgery correctness (tiny random model, no download)
./run_all.sh 0 1 2                           # 15 runs; ~15–20 min each on an Apple M4
.venv/bin/python src/analyze.py              # -> results.md, figures/*.png
```

Single run: `.venv/bin/python src/train.py --config configs/compress_loop2.yaml --seed 0`.

## Results

See [`results.md`](results.md) (generated) and `figures/`. Interpretation and caveats are in
[`NOTES.md`](NOTES.md).
