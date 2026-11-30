# Analysis plan: closed-loop realism for navigation models that read the raw camera image

Written 2026-11-04 23:22:01 UTC, before any run of this experiment. Smoke runs with two robots on held-out seed 7 validate the
clock after this plan and are not analysed.

## Question

Does photorealistic input, streamed into the decision loop, change the closed-loop outcomes of navigation models that
act on the raw camera image: CityWalker (trained on city walking video) and EgoActor-8B (drives a Unitree G1 from its
head camera)? Both succeed less often than the blind goal seeker on the benchmark's renders.

## Design

- Controllers: CityWalker and EgoActor-8B with their benchmark adapters, goal track.
- Clock: in both conditions every decision falls on a 0.4 s boundary (the transfer's latent ends). CityWalker decides
  every 0.4 s (`--chunk_steps 4`; 0.5 s in the benchmark). EgoActor's replies are executed as in the benchmark and
  followed by standing until the next boundary (`--decision_grid 4`).
- Conditions, on the same episodes: render (`--pose_every_step`) and transfer (`--transfer_stream`, edge control,
  window 51 latent frames, 1 sink), as in `plan_realism_cl.md`.
- Episodes: sidewalk and crossing setups, test seeds 1-3 (32 robots each): 192 per model and condition.
- Labels in logs/bench_realism_cl: `citywalker-grid04_render`, `citywalker-grid04_transfer-edge`,
  `egoactor-8b-grid04_render`, `egoactor-8b-grid04_transfer-edge`.

## Outcomes and tests

- Primary: success. Per model, pooled over the two setups: transfer minus render, with a 95% bootstrap interval
  resampling episodes within setups, and an exact McNemar test; Holm over the two models.
- Secondary: pedestrian contact and structure contact, with the same tests and Holm over the two models within each
  outcome.
- Descriptive: per setup; each render arm against the model's benchmark runs at its own clock.
- Power: at the benchmark's success rates of these models (5-14%), 192 paired episodes detect only large changes
  (about 10 points); we report intervals, not only tests.

## Validity

As in `plan_realism_cl.md`: a transfer run is valid if no transfer session failed, no decision saw a lagged or
missing transfer (metrics.json), and model request errors are below the benchmark's threshold; an invalid run is rerun
unchanged. Renders and transfers must share every episode's initial conditions (checked by realism_cl.py).
