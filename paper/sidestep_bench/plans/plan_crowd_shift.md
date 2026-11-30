# Analysis plan: a denser crowd than in training (out-of-distribution check for the learned references)

Written 2026-11-05 00:41:27 UTC, before any run with a scaled crowd.

## Question

The reinforcement-learning references were trained on the benchmark's tile types and crowd model; the foundation
models are evaluated zero-shot. Does the learned policies' advantage hold under a crowd denser than in training?

## Design

- Condition: every tile's pedestrian budget doubled (`--crowd_scale 2`; the budget is capped by the 20 pedestrian
  slots of a tile: sidewalk tiles, at most 12 people in training, reach up to 20, the plazas' 20 at level 10 stay),
  against the benchmark's crowd on the same episodes (same tiles, starts and goals; the pedestrians' random draws are
  unchanged, with more of them taking part).
- Controllers: the privileged policy and the lidar and depth students (`run_policy.py`), the dynamic-window planner,
  and Qwen3.5-27B and Gemma 4 with the \PAI{} (benchmark test configuration, same servers as their benchmark-crowd
  runs where possible, otherwise both crowds rerun on the new server).
- Episodes: goal track, sidewalk and crossing, test seeds 1-3 (192 per controller and crowd).

## Outcomes and tests

- Per controller: success under the denser crowd minus the benchmark crowd, 95% bootstrap interval, exact McNemar test
  (descriptive per controller).
- Primary: for each learned policy (privileged, lidar, depth) against each model with the \PAI, the difference in
  success under the denser crowd (McNemar on paired episodes, Holm over the six pairs); the question is whether any
  model succeeds more often than a learned policy under the shift.
- Secondary: pedestrian contact, same tests.
