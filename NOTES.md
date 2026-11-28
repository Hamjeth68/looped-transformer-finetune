# Research notes — looped-transformer surgery on SmolLM2-135M

Status (2026-11-28 10:10): seed 0 complete for all 5 variants. Queued, unattended: gate-LR
follow-up (`compress_loop2_inject_glr`, seeds 0–2, log `runs/run_followup.log`), then seeds 1–2
of the main 5 (`runs/run_all_seeds12.log`); each rewrites `results.md` + `figures/` when done.
Update 10:21: the queued background jobs died around 10:07 (likely killed with the terminal tool
session). Relaunched inside tmux session `loopexp` (`tmux attach -t loopexp`): seeds 1–2 first,
then the gate-LR follow-up. The first seed-1 attempt crashed at import because `src/train.py` briefly contained a line I did
not write (`_BaseModelWithGenerate` import, ~10:00); the file is clean again and was re-queued. **Everything below is from one seed and is
preliminary.**

**Preregistration published 2026-11-28:** doi:10.5281/zenodo.24621749 (record 24621749, `prereg.pdf`
md5 3734d6d8…). Budget sweep (`run_sweep.sh`) is ON HOLD at the author's request (13:10): it was
queued, then stopped before any sweep run started. Restart with
`tmux new-window -t loopexp -n sweep "caffeinate -i ./run_sweep.sh >> runs/run_sweep.log 2>&1"`.

## Seed-0 findings (WikiText-2 test, full split, 300 steps ≈ 0.6M tokens)

| variant | depth | unique layers | test ppl |
|---|---|---|---|
| pretrained, no fine-tune | 30 | 30 | 26.13 |
| `full_ft` | 30 | 30 | **17.17** |
| `loop_r2` (+6 reused layers) | 36 | 30 | 17.91 |
| `compress_drop` (−6 layers) | 24 | 24 | 45.41 |
| `compress_loop2` (−6 layers, reuse 6) | 30 | 24 | 45.31 |
| `compress_loop2_inject` | 30 | 24 | 45.28 |

1. **Looping did not recover deleted layers.** At equal compute, `compress_loop2` (45.31) is
   indistinguishable from simply deleting the layers (45.41). The 0.1-ppl gap is well inside what
   seed noise could plausibly be; seeds 1–2 will say.
2. **Extra loop depth on an intact model hurt slightly** (`loop_r2` 17.91 vs 17.17) after the same
   training budget. Right after surgery it starts worse (31.3 vs 26.1 ppl) and has not caught up
   in 300 steps; it costs ~30% more train time.
3. **Test-time loop sweep peaks at the training loop count** (r=2) and degrades fast beyond it
   (r=6 is ~+1 nat). No depth extrapolation emerges from this short fine-tune — consistent with
   reports that naive block reapplication degrades pretrained models.
4. **The injection experiment was under-powered**: with a shared lr of 5e-5 the scalar gates only
   reached 0.0077, so `compress_loop2_inject` ≈ `compress_loop2` by construction. The follow-up
   config gives gates their own lr (1e-2). Treat the current inject result as a null, not a finding.
5. Deleting layers 18–23 is very damaging before training (26 → 314 ppl) and 300 steps only recover
   to ~45 ppl: the compressed variants are far from converged; loss is still falling at step 300.

## Threats to validity / what a reviewer will ask

- 1 seed so far; need ≥3 and a significance test on per-block test losses (paired bootstrap).
- 300 steps is short; compressed models are clearly under-trained. Conclusions may flip with
  10–100× more tokens. Add a token-budget sweep.
- WikiText-2 perplexity only. Looping is usually motivated by reasoning; add a downstream eval
  (e.g. GSM8K / ARC with `lm-eval-harness`) and a synthetic algorithmic task.
- One choice of looped block (12–17) and dropped block (18–23). Sweep block position/size.
- Learning rate tuned for nobody; looped variants may want a different LR or warmup.
- Single model (135M). Check one larger size (SmolLM2-360M) before generalising.

## Prior work this overlaps with (read before claiming novelty)

The core idea — converting a pretrained LM into a looped/recursive one and briefly fine-tuning —
is already published, so a paper needs a narrower, sharper contribution:

- Bae et al., *Relaxed Recursive Transformers* (ICLR 2025, arXiv:2410.20672): initialise a shared
  looped block from pretrained weights, uptrain; relax tying with per-layer LoRA (SVD-initialised).
- McLeish et al., *Teaching Pretrained Language Models to Think Deeper with Retrofitted Recurrence*
  (arXiv:2511.07384): retrofit depth-recurrence into TinyLlama / OLMo-2 / Llama-3.2-1B.
- Search also surfaced *Training-Free Looped Transformers* (arXiv:2605.23872), *Retrofitting
  Recurrent Depth into a Pretrained Language Model* (arXiv:2608.11233) and *Ouroboros*
  (arXiv:2604.02051). Not yet read — verify details and dates on arXiv before citing.
- Background: Universal Transformers (Dehghani et al. 2019); Geiping et al. 2025 recurrent-depth
  scaling; Saunshi et al. 2025 on looped transformers and reasoning.

Possible angles that are less covered (to check against the papers above):
- *Which* layers to loop vs drop, chosen from a cheap signal (e.g. layer-similarity / weight-change
  profile in `figures/weight_change.png`), at very small scale with careful seeds.
- A clean negative result: at equal compute, looping ≈ dropping under short fine-tunes, and when
  that stops being true as the token budget grows.

## Next steps (proposed, not started)

1. Let seeds 1–2 + gate-LR follow-up finish; re-read `results.md`.
2. Token-budget sweep (300 / 1k / 3k steps) for `compress_drop` vs `compress_loop2`.
3. Block-position sweep and LoRA-relaxed tying as the stronger baseline from Bae et al.
4. Downstream reasoning eval.
