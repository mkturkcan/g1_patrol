# Replication: the learned policies against the models with the onboard camera tracker, seeds 4-6 (pre-specified)

Written 2026-11-05 07:54:12 UTC, before any run of it.

## Question

On test seeds 1-3 (exploratory analysis 3 of plan_students.md), the lidar and depth students succeeded more often than
Qwen3.5-27B and Gemma 4 with the interface and the onboard camera tracker (goal track, both setups). Does this hold on
new episodes?

## Design

- Episodes: goal track, sidewalk and crossing, seeds 4-6, 32 robots per run (96 episodes per cell, 192 per
  controller); none of these controllers has run these seeds before.
- Controllers: the lidar and depth students exactly as in plan_students.md (run_policy.py with the students' tasks and
  release checkpoints; labels rl_lidar_student and rl_camera_student), and Qwen3.5-27B and Gemma 4 with the interface
  and the onboard camera tracker exactly as in logs/bench_e3 (run.py --perception camera, labels
  qwen3.5-27b-vlmnav_full-camera and gemma-4-31b-vlmnav_full-camera), each model on the server available at the time
  (Gemma 4: vLLM 0.32 on GPUs 1-2 with a fixed KV cache, port 8031; Qwen3.5-27B: TP2 on GPUs 1-2, port 8003).
  All runs under logs/bench_rep.
- Check before any analysis: the paired episodes' initial conditions (tile kind, level, start distance) agree across
  the four controllers.

## Outcomes and tests

- Primary: success, student minus model, for the four pairs (lidar, depth) x (Qwen3.5-27B, Gemma 4), pooled over the
  two setups; exact McNemar tests, Holm over the four pairs; 95% bootstrap intervals resampling episodes within setups.
- Secondary: pedestrian contact, same tests.
- The paper states that the students succeed more often than the models with the camera tracker only for the pairs
  whose replication is significant in that direction after Holm; the result is reported whatever it is.
