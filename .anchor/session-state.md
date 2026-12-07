# Session state (auto-saved — last known reality)

_Updated: 2026-12-07 01:36:06_  ·  branch: `v3-fairness`

## Uncommitted changes
```
 M .anchor/session-state.md
?? configs/v3/
?? runs/pretrained_downstream/
?? runs/run_v3.log
?? runs/v3_drop_best_lrsel_lr0.0001_s100/
?? runs/v3_drop_best_lrsel_lr0.0002_s100/
?? runs/v3_drop_best_lrsel_lr2e-05_s100/
?? runs/v3_drop_best_lrsel_lr5e-05_s100/
?? runs/v3_drop_ref_lrsel_lr0.0001_s100/
?? runs/v3_drop_ref_lrsel_lr0.0002_s100/
?? runs/v3_drop_ref_lrsel_lr2e-05_s100/
?? runs/v3_drop_ref_lrsel_lr5e-05_s100/
?? runs/v3_loop_best_lrsel_lr0.0001_s100/
?? runs/v3_loop_best_lrsel_lr0.0002_s100/
?? runs/v3_loop_best_lrsel_lr2e-05_s100/
?? runs/v3_loop_best_lrsel_lr5e-05_s100/
?? runs/v3_loop_ref_lrsel_lr0.0001_s100/
?? runs/v3_loop_ref_lrsel_lr0.0002_s100/
?? runs/v3_loop_ref_lrsel_lr2e-05_s100/
?? runs/v3_loop_ref_lrsel_lr5e-05_s100/
?? runs/v3_prereg_doi.txt
?? viz/
```

Diff stat:
```
 .anchor/session-state.md | 42 ++++++++++++++++++++++--------------------
 1 file changed, 22 insertions(+), 20 deletions(-)
```

## Recent commits
```
7d846b6 Add v2 and v3 preregistrations (Zenodo 10.5281/zenodo.24885822, 10.5281/zenodo.24886037)
bd252d5 v3: stage-0 layer ranking, downstream eval, LR-selection runner
9c0b326 Merge pull request #6 from Hamjeth68/v2-budget
1b02008 Update session state timestamp and refine preregistration date format in LaTeX
2da4550 Zenodo v2 description: mention compute-matched arm
23c9dd5 v2 preregistration: add compute-matched arm (RQ3); pin to code commit 756e295
756e295 v2: add exploratory compute-matched control (full fine-tune, WikiText-103, 10k steps, seeds 0-2)
7a2f246 Paper v1.1: cite McLeish et al. as COLM 2026 (pruned control is Fig. 12), add Hotta et al. (BabyLM 2026)
```

## Resume
Read `memory/HANDOFF.md` for intent/next-step, then reconcile against the diff above. If HANDOFF.md is older than this checkpoint, trust the diff.
