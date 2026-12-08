# Zenodo upload: v3 preregistration (fairness study)

Register **before** any v3 training run. `run_v3.sh` refuses to start without the DOI.

## Before you upload (done 6 Dec 2026)
1. v2 preregistered: doi:10.5281/zenodo.24885822 (md5 of its PDF 462a3d54b9452f28c7f62fe511a59e14).
2. `prereg_v3.tex` has the v2 DOI, the date "Registered 6 December 2026", no `\todo` macro and no
   "DRAFT" in the title; compiled with `tectonic prereg_v3.tex` (md5 of `prereg_v3.pdf`
   b3da91a83cd9dc51670c4ea12040b9f9).
3. The code commit named in the PDF is `bd252d5`. Do not add commits to the code before you upload.

## Upload as a NEW record, not "New version"
Go to https://zenodo.org/uploads/new (not "New version" on an existing record). The paper's record
(10.5281/zenodo.24665636) is a version under the v1 concept DOI, and its title still reads
"Preregistration: ... Token-budget sweep ..."; a new version would inherit that title and put the
v3 plan among the paper's versions. Attach `prereg_v3.pdf` only.

## Fields
| Field | Value |
|---|---|
| Resource type | Publication → Other (or "Preregistration" if listed) |
| Title | Preregistration (v3): Loop or Drop? Does looping still beat layer removal when the removed block is chosen well, each arm's learning rate is tuned, and training compute is matched? |
| Creator | Misree, Hamjeth — Independent researcher — ORCID 0009-0008-2548-6920 |
| Publication date | the day you upload |
| License | CC BY 4.0 |
| Language | English |
| Keywords | looped transformers; recurrent depth; layer pruning; preregistration; SmolLM2; WikiText-103 |
| Related works | *Continues* → 10.5281/zenodo.24621749 (v1 preregistration) · *References* → 10.5281/zenodo.24665636 (paper) · *Continues* → 10.5281/zenodo.24885822 (v2 preregistration) · *Is supplemented by* → https://github.com/Hamjeth68/looped-transformer-finetune/tree/bd252d5c42cb4158645f440089c2c81c50ff8f8d (Software) |
| Version | 1.0 |

## Description (paste)
Preregistered analysis plan for a fairness follow-up to "Loop or Drop?"
(doi:10.5281/zenodo.24665636). v1 found that looping six layers of SmolLM2-135M twice, after
removing six others, beat removal alone by 0.007-0.009 nats on WikiText-2, inside a preregistered
+-0.02-nat margin. v3 asks whether that survives three objections: a weak drop control, untuned
learning rates, and unmatched training compute. The removed block is chosen by a rule fixed in
advance (lowest validation loss after removal, no training; stage 0 selected layers 13-18); each
arm's learning rate is tuned on validation data; and a drop arm trained for 1.25x the steps is
added. Primary outcome: per-block test loss on WikiText-2 after training on WikiText-103, three
seeds per arm, two-level paired bootstrap with direction, equivalence and "worth its compute"
rules fixed in advance. Secondary: paired zero-shot accuracy on ARC-Easy, PIQA, HellaSwag and
LAMBADA. Disclosed at registration: stage 0 (forward passes only) and a 50-item pipeline check of
the untouched pretrained model have been run; no v3 model has been trained. Registered before any
v3 training run.

## After you publish
1. Send me the new DOI.
2. Start the runs: `tmux new -d -s loopv3 'caffeinate -is ./run_v3.sh <DOI> 2>&1 | tee runs/run_v3.log'`
3. Optional but worth doing: edit the paper record's title on Zenodo (Edit on the 24665636 page) to
   the paper's real title, "Loop or Drop? A Parameter-Matched Control and an Evidence Audit for
   Retrofitting Recurrence into Pretrained Language Models". Check first that Zenodo lets you edit
   the title on a published version.
