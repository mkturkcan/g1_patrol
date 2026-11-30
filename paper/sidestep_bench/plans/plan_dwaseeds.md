# Planner replication on seeds 4-6 (fixed 2026-11-02 00:43 UTC, before running)

Runs: cvpr_jobs.py dwaseeds -- the start-heading dynamic-window planner (dwa-route_full at 0.5 s, dwa-route-fast_full
at 0.1 s) on test seeds 4-6, both setups, both tracks (384 episodes per planner), in logs/bench_seeds next to the
models' full-interface runs (qwen3.5-27b-vlmnav / gemma-4-31b-vlmnav _stack-road-lidar-360-wide) and the rule's
(vlmnav-rule_full) on the same episodes.

Analysis (same as seeds 1-3): success difference model minus planner pooled over the four cells, scene-cluster
bootstrap 95% CI and scene-level sign-flip permutation p, Holm over the four comparisons (2 models x 2 rates); the same
for pedestrian contact (unadjusted). Seeds 4-6 are reported alone as a replication; the main text keeps the seeds 1-3
numbers. If the replication does not reproduce the direction or significance at 0.5 s, the main-text claim
("succeeds more often than both models") is weakened accordingly.
