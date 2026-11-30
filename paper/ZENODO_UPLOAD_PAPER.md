# Zenodo upload: Loop or Drop? paper (v1)

A published Zenodo record gets a permanent DOI and **cannot be deleted**; files can only be replaced
by a new version. Read the final PDF end to end before publishing.

## Steps
1. https://zenodo.org/uploads/new → click **"Get a DOI now"** (reserve). Copy the DOI.
2. Send the DOI back to Claude (or paste it into `\paperDOI` at the top of `paper/main.tex`), then
   recompile: `cd paper && tectonic main.tex`.
3. Push the repo and create a GitHub release `v1.0` (so the code link below is permanent).
4. Attach `paper/main.pdf` (rename to `loop-or-drop-v1.pdf`) and `loop-or-drop-v1-source.zip`
   (made by `paper/make_arxiv.sh`). Fill in the fields below → **Publish**.

## Fields
| Field | Value |
|---|---|
| Resource type | Publication → Preprint |
| Title | Loop or Drop? A Parameter-Matched Control and an Evidence Audit for Retrofitting Recurrence into Pretrained Language Models |
| Creator | Misree, Hamjeth — Independent researcher — ORCID 0009-0008-2548-6920 |
| Publication date | date you publish |
| License | Creative Commons Attribution 4.0 International (CC BY 4.0) |
| Language | English |
| Keywords | looped transformers; recurrent depth; layer pruning; preregistration; reproducibility; evidence audit; language models; SmolLM2 |
| Related works | *Is supplemented by* → DOI 10.5281/zenodo.24621749 (Publication / Other: the preregistration) · *Is supplemented by* → URL https://github.com/Hamjeth68/looped-transformer-finetune/tree/35c447620eda9598f9becf1a107d27c033ff3024 (Software) · *References* → DOI 10.5281/zenodo.24048006 (Publication / Preprint: ReproMut) |
| Version | 1.0 |

## Description (paste)
Several recent papers convert a pretrained language model into a looped (weight-tied,
recurrent-depth) model and report gains, but most remove or tie layers and add recurrence at the same
time. We propose a six-item control protocol for such retrofitting claims, audit five recent papers
against it, and run a preregistered laptop-scale test on SmolLM2-135M: removing six layers and
looping six others twice, versus removing the same six layers without looping. In both preregistered
comparisons (1,000 and 3,000 fine-tuning steps, three seeds, paired bootstrap) looping is reliably
better, by 0.007 and 0.009 nats (0.7% and 0.9% perplexity), with the same sign in every seed. Both
intervals also lie inside the preregistered ±0.02-nat margin set as the smallest gain worth looping's
~25% extra layer compute, and both compressed models remain well behind the untouched pretrained
model. Looping helps, but far less than pruning hurts. Code, logs, per-block losses, figures and the
claim ledger are included.
