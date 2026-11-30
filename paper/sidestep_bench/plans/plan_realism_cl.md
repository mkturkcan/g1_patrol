# Analysis plan: closed-loop realism (streamed Cosmos3-Nano-Sim-Transfer)

Written 2026-11-04 17:12 UTC. At this time the render arm of Qwen3.5-27B was complete and read (success per run), the
transfer arm of Qwen3.5-27B was running (first run started 16:41 UTC, no transfer outcome written or read), and
Gemma 4's runs had not started.

## Question

Does photorealistic input, streamed into the decision loop by a causal video model, change the closed-loop outcomes of
foundation-model controllers with the predictive affordance interface?

## Design

- Controllers: Qwen3.5-27B (vlm27 server) and Gemma 4 31B (vLLM 0.32 server), VLMnav with the full interface
  (`--prompt_file vlmnav_avoid.txt --evasive --safe_evasive --motion_arrows 2.0 --roadway_arrows --lidar_arrows
  --people360 --half_width 0.40`), decisions every 0.4 s with stops of 0.4 s (`--plan_s 0.4 --full_stops`).
- Conditions, on the same episodes and the same model server: render (`--pose_every_step`) and transfer
  (`--transfer_stream`, edge control, window 51 latent frames, 1 sink; one causal session per robot and episode,
  a control frame per navigation step, decisions on latent ends).
- Episodes: goal track, sidewalk and crossing setups, test seeds 1-3 (32 robots each): 192 per model and condition.
- Edge control was chosen beforehand (facing check, logs/bench_realism_v2/facing).

## Outcomes and tests

- Primary: success. Secondary: pedestrian contact, structure contact.
- Per model, pooled over the two setups: transfer minus render, with a 95% bootstrap interval resampling episodes
  within setups, and an exact McNemar test; Holm over the two models within each outcome.
- Equivalence (success): two one-sided tests with a +-10-point margin (90% interval inside the margin), as for the
  rule comparison.
- Per setup and other outcomes: descriptive.

## Validity

- A transfer run is valid if no transfer session failed and no decision saw a lagged or missing transfer
  (metrics.json: transfer_session_failures, transfer_lagged_views, transfer_missing_views all 0) and model request
  errors are below the benchmark's threshold; an invalid run is rerun unchanged. Runs invalidated by GPU memory before
  this plan (two attempts of the first transfer run) are not analysed.
- Renders and transfers must share every episode's initial conditions (checked by realism_cl.py).
