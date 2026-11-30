# Replication: the planners with the onboard camera tracker on seeds 4-6

Written 2026-11-05 10:01:00 UTC, before any run of it.

## Question

On test seeds 1-3 (plan_planners_camera.md, exploratory), neither Qwen3.5-27B nor Gemma 4 with the interface and the
onboard camera tracker differed significantly in success from the dynamic-window planner or ORCA given the same
tracker. Does this hold on seeds 4-6?

## Design

- Controllers: the dynamic-window planner and ORCA with --perception camera exactly as in plan_planners_camera.md
  (labels dwa-route_full-camera and orca_full-camera), and the models' camera-tracker runs of
  plan_students_camera_rep.md (labels qwen3.5-27b-vlmnav_full-camera and gemma-4-31b-vlmnav_full-camera), all under
  logs/bench_rep.
- Episodes: goal track, sidewalk and crossing, seeds 4-6 (192 per controller).

## Outcomes and tests

- Success, model minus planner, for the four pairs, pooled over setups; exact McNemar tests, Holm over the four
  pairs; 95% bootstrap intervals. Secondary: the planner with the camera tracker against its ideal-track run on the
  same seeds where one exists (logs/bench_seeds/dwa-route_full), paired, exact McNemar test.
- Reported whatever the result.
