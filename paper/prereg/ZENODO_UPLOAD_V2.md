# Zenodo upload: v2 preregistration (WikiText-103 budget study)

Register **before** any v2 run. `run_v2.sh` refuses to start without the DOI.

## Steps
1. Read `prereg_v2.pdf` end to end. Fill in the registration date on the title page
   (`\rule{3cm}` in the `\date` line of `prereg_v2.tex`) and recompile: `tectonic prereg_v2.tex`.
   The code commit (756e295) is already filled in.
2. https://zenodo.org/uploads/new → attach `prereg_v2.pdf` only → fill in the fields below → Publish.
3. Start the runs: `tmux new -d -s loopv2 'caffeinate -is ./run_v2.sh <DOI> 2>&1 | tee runs/run_v2.log'`

## Fields
| Field | Value |
|---|---|
| Resource type | Publication → Other (or "Preregistration" if listed) |
| Title | Preregistration (v2): Loop or Drop? Does looping keep gaining over layer removal with a larger training budget? |
| Creator | Misree, Hamjeth — Independent researcher — ORCID 0009-0008-2548-6920 |
| Publication date | the day you upload |
| License | CC BY 4.0 |
| Language | English |
| Keywords | looped transformers; recurrent depth; layer pruning; preregistration; WikiText-103; SmolLM2 |
| Related works | *Continues* → DOI 10.5281/zenodo.24621749 (v1 preregistration) · *References* → DOI 10.5281/zenodo.24665636 (paper) · *Is supplemented by* → URL of the commit named in the PDF (Software) |
| Version | 1.0 |

## Description (paste)
Preregistered analysis plan for a larger-budget follow-up to "Loop or Drop?"
(doi:10.5281/zenodo.24665636). In v1, looping layers 12–17 of SmolLM2-135M after removing layers
18–23 beat removal alone by 0.007–0.009 nats on WikiText-2, with the gap still widening, but
WikiText-2 began to overfit after about two epochs. v2 trains on WikiText-103 (same test set) for
10,000 steps (20.5M tokens, three seeds per arm; confirmatory), with an exploratory compute-matched
control (full fine-tuning of all 30 layers, three seeds) and an exploratory 30,000-step comparison
(one seed). Primary outcome: per-block test loss; analysis: two-level paired bootstrap with
direction, equivalence (±0.02 nats) and "worth its compute" decision rules fixed in advance.
Registered before any v2 training run.
