# Replication: closed-loop realism with named actions, seeds 4-6 (pre-specified)

Written 2026-11-04 (time below) after the exploratory named-action arm on seeds 1-3 (Qwen3.5-27B, render vs streamed
edge-control transfer, 192 paired goal-track episodes: pedestrian contact +5.7 [-0.0, +11.5] points, McNemar p = 0.09;
success -4.2 [-8.9, +0.5], p = 0.13) and before any run of this replication.

- Same controller, conditions, clock and validity rules as `plan_realism_cl_named.md`, on test seeds 4-6 (goal track,
  sidewalk and crossing, 192 paired episodes); labels `qwen3.5-27b-named04rep_render` and
  `qwen3.5-27b-named04rep_transfer-edge` in logs/bench_realism_cl.
- Primary outcome: pedestrian contact, transfer minus render, exact McNemar test, two-sided alpha 0.05, 95% bootstrap
  interval resampling episodes within setups. Secondary: success (same test).
- Reported separately from seeds 1-3; the pooled seeds 1-6 estimate is descriptive.
