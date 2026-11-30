# Session state (auto-saved — last known reality)

_Updated: 2026-11-30 05:25:29_  ·  branch: `paper-draft`

## Uncommitted changes
```
 M ../.anchor/session-state.md
 M ../figures/loop_sweep.png
 M ../figures/loss_curves.png
 M ../figures/paper/fig1_architecture.pdf
 M ../figures/paper/fig1_architecture.png
 M ../figures/paper/fig2_main_result.pdf
 M ../figures/paper/fig2_main_result.png
 M ../figures/paper/fig3_training_dynamics.pdf
 M ../figures/paper/fig3_training_dynamics.png
 M ../figures/paper/fig4_loop_sweep.pdf
 M ../figures/paper/fig4_loop_sweep.png
 M ../figures/paper/fig5_weight_change.pdf
 M ../figures/paper/fig5_weight_change.png
 M ../figures/paper/fig6_damage_recovery.pdf
 M ../figures/paper/fig6_damage_recovery.png
 M ../figures/paper/fig7_protocol_audit.pdf
 M ../figures/paper/fig7_protocol_audit.png
 M ../figures/paper/fig8_benchmark_noise.pdf
 M ../figures/paper/fig8_benchmark_noise.png
 M ../figures/weight_change.png
 M ../ledger/paired_tests.json
 M ../ledger/protocol_audit.json
 M .anchor/session-state.md
 M main.pdf
 M main.tex
 M numbers.tex
 M references.bib
 M results_table.tex
 M ../results.md
 M ../runs/compress_drop_s0/metrics.jsonl
 M ../runs/compress_drop_s0/summary.json
 M ../runs/compress_drop_s1/metrics.jsonl
 M ../runs/compress_drop_s1/summary.json
 M ../runs/compress_loop2_inject_s0/metrics.jsonl
 M ../runs/compress_loop2_inject_s0/summary.json
 M ../runs/compress_loop2_s0/metrics.jsonl
 M ../runs/compress_loop2_s0/summary.json
 M ../runs/full_ft_s0/metrics.jsonl
 M ../runs/full_ft_s0/summary.json
 M ../runs/full_ft_s1/metrics.jsonl
 M ../runs/full_ft_s1/summary.json
 M ../runs/loop_r2_s0/metrics.jsonl
 M ../runs/loop_r2_s0/summary.json
 M ../src/paper_figures.py
 M ../src/paper_numbers.py
?? ../figures/paper/fig9_budget_sweep.pdf
?? ../figures/paper/fig9_budget_sweep.png
?? ZENODO_UPLOAD_PAPER.md
?? arxiv/
?? loop-or-drop-v1-source.zip
?? make_arxiv.sh
?? ../run_remaining.sh
?? ../runs/compress_drop_1k_s0/
?? ../runs/compress_drop_1k_s1/
?? ../runs/compress_drop_1k_s2/
?? ../runs/compress_drop_3k_s0/
?? ../runs/compress_drop_3k_s1/
?? ../runs/compress_drop_3k_s2/
?? ../runs/compress_drop_s0/test_block_losses.json
?? ../runs/compress_drop_s1/test_block_losses.json
?? ../runs/compress_loop2_1k_s0/
?? ../runs/compress_loop2_1k_s1/
?? ../runs/compress_loop2_1k_s2/
?? ../runs/compress_loop2_3k_s0/
?? ../runs/compress_loop2_3k_s1/
?? ../runs/compress_loop2_3k_s2/
?? ../runs/compress_loop2_inject_glr_s0/
?? ../runs/compress_loop2_inject_glr_s1/
?? ../runs/compress_loop2_inject_glr_s2/
?? ../runs/compress_loop2_inject_s0/test_block_losses.json
?? ../runs/compress_loop2_s0/test_block_losses.json
?? ../runs/full_ft_s0/test_block_losses.json
?? ../runs/full_ft_s1/test_block_losses.json
?? ../runs/loop_r2_s0/test_block_losses.json
?? ../runs/run_remaining.log
?? ../runs_superseded/
```

Diff stat:
```
 paper/references.bib                        |   9 +
 paper/results_table.tex                     |  16 +-
 results.md                                  |  21 +-
 runs/compress_drop_s0/metrics.jsonl         | 540 ++++++++++++++++++------------------
 runs/compress_drop_s0/summary.json          |  36 +--
 runs/compress_drop_s1/metrics.jsonl         | 554 ++++++++++++++++++-------------------
 runs/compress_drop_s1/summary.json          |  42 +--
 runs/compress_loop2_inject_s0/metrics.jsonl | 558 ++++++++++++++++++-------------------
 runs/compress_loop2_inject_s0/summary.json  |  50 ++--
 runs/compress_loop2_s0/metrics.jsonl        | 566 +++++++++++++++++++-------------------
 runs/compress_loop2_s0/summary.json         |  48 ++--
 runs/full_ft_s0/metrics.jsonl               | 570 +++++++++++++++++++-------------------
 runs/full_ft_s0/summary.json                |  52 ++--
 runs/full_ft_s1/metrics.jsonl               | 578 +++++++++++++++++++--------------------
 runs/full_ft_s1/summary.json                |  54 ++--
 runs/loop_r2_s0/metrics.jsonl               | 568 +++++++++++++++++++-------------------
 runs/loop_r2_s0/summary.json                |  58 ++--
 src/paper_figures.py                        |  66 +++++
 src/paper_numbers.py                        |  20 +-
 45 files changed, 3252 insertions(+), 2348 deletions(-)
```

## Recent commits
```
8d845f6 Add test block losses data and initialize log files for backfill and sweep runs
da252ca Add preregistration, paired analysis, budget-sweep configs and paper draft
3fb8377 Add figures and data processing for "Loop or Drop?" study
c57630e Update research notes, remove obsolete config and metrics files, and add new publication idea document
1d48cea first commit
```

## Resume
Read `memory/HANDOFF.md` for intent/next-step, then reconcile against the diff above. If HANDOFF.md is older than this checkpoint, trust the diff.
