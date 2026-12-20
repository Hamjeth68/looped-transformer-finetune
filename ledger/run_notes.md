# Run notes

- **2026-12-12 — `v3_drop_best_x125_s2`:** The original run stopped at step 946 of 3,750; its last recorded metrics line is timestamped 2026-12-09 15:41 UTC. The partial run is preserved in `runs_superseded/v3_drop_best_x125_s2_aborted_step946/`. It was rerun from step 0 with the same config and seed 2, and completed with test loss 3.0373 (ppl 20.85) and downstream evaluation. The subsequent `v3_drop_ref_s2` and `v3_loop_ref_s2` runs also completed, and `run_v3.sh` printed the stage 3 paired analysis results.
