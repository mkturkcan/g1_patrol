# Analysis plan: the planners with the onboard camera tracker (exploratory)

Written 2026-11-05 08:07:36 UTC, before any run of it.

## Question

The dynamic-window planner and ORCA receive the interface's ideal 360-degree tracks. The models were also run with the
onboard camera tracker instead (logs/bench_e3, *_full-camera). How do the planners do with the same tracker, and how
do the models compare with them when all use it?

## Design

- Controllers: the dynamic-window planner (arguments of logs/bench_test/dwa-route_full) and ORCA (arguments of
  logs/bench_test/orca_full), each with --perception camera (the head camera's detector and tracker, as for the
  models), labels dwa-route_full-camera and orca_full-camera under logs/bench_camref.
- Episodes: goal track, sidewalk and crossing, test seeds 1-3 (192 per controller).

## Outcomes and tests (exploratory)

- Each planner, camera tracker minus ideal tracks: success and pedestrian contact, paired by episode, 95% bootstrap
  interval, exact McNemar test.
- Each model with the camera tracker (Qwen3.5-27B, Gemma 4; logs/bench_e3) minus each planner with the camera
  tracker: success, paired, exact McNemar tests, Holm over the four pairs.
