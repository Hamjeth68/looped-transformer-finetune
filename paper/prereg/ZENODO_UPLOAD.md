# Zenodo upload: preregistration

Upload at https://zenodo.org/uploads/new (logged in as you). A published Zenodo record gets a
permanent DOI and **cannot be deleted**; files can only be replaced by a new version. Check the PDF first.

## Steps
1. Compile: `cd paper/prereg && tectonic prereg.tex` → `prereg.pdf`. Read it once end to end.
2. New upload → attach `prereg.pdf` only.
3. Click **"Get a DOI now"** (reserve DOI) before publishing. Optional: paste the reserved DOI into
   the PDF's date line, recompile, re-attach. Not required.
4. Fill in the fields below → **Publish**.
5. Send the DOI back here; it goes into `paper/main.tex` (Experimental setup) and the sweep starts.

## Fields
| Field | Value |
|---|---|
| Resource type | Publication → Other (pick "Preregistration" if Zenodo lists it) |
| Title | Preregistration: Loop or Drop? Token-budget sweep for retrofitting recurrence into a pretrained language model |
| Creator | Misree, Hamjeth — Independent researcher — ORCID 0009-0008-2548-6920 |
| Publication date | 2026-11-28 |
| License | Creative Commons Attribution 4.0 International (CC BY 4.0) |
| Language | English |
| Keywords | looped transformers; recurrent depth; layer pruning; preregistration; reproducibility; language models; SmolLM2 |
| Related works | *Is supplemented by* → URL `https://github.com/Hamjeth68/looped-transformer-finetune/tree/da252cacc1e839c865900aeeecf9756ef5e63199` (resource type: Software) |
| Version | 1.0 |

## Description (paste)
Preregistered analysis plan for a token-budget sweep testing whether looping (weight-tying and
reapplying) layers 12–17 of a pretrained SmolLM2-135M recovers quality lost when layers 18–23 are
removed, compared with removing them without looping. The two arms have the same 24 unique pretrained
layers; the looped arm uses about 25% more layer compute. Confirmatory comparisons: 1,000 and 3,000
fine-tuning steps on WikiText-2, three seeds each, paired by seed and test block. Primary outcome:
per-block test loss. Analysis: two-level paired bootstrap with a Bonferroni-corrected decision rule and
a ±0.02-nat equivalence margin (TOST). The plan was registered before any sweep run; the 300-step
results already observed are disclosed and treated as exploratory. Code and analysis scripts:
commit da252ca of the linked repository.
