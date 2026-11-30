# Analysis plan: closed-loop realism with the onboard camera tracker

Written 2026-11-04 23:57:33 UTC, before any run of this arm (it runs after the navigation-model arms, once the Qwen3.5-27B server
is back on its GPUs).

## Question

With the \PAI's pedestrian tracks taken from the simulator, appearance can only change the model's choice among the
offered motions. Does photorealistic input change the outcomes when the tracks come from a person detector on the
head camera's images, so that perception itself depends on the pixels?

## Design

- Controller: Qwen3.5-27B (served as for `plan_realism_cl.md`, two GPUs) with the \PAI{} at the 0.4 s clock as in
  `plan_realism_cl.md`, with `--perception camera` in both conditions: a COCO person detector (torchvision Faster
  R-CNN) on the image the model sees, each detection placed with the simulator's depth, tracks within the camera's
  90 degree view.
- Conditions, on the same episodes: render (`--pose_every_step`) and streamed transfer (edge control, window 51
  latent frames, 1 sink); in the transfer condition the detector runs on the transferred frame.
- Episodes: goal track, sidewalk and crossing, test seeds 1-3 (32 robots each): 192 per condition.
- Labels in logs/bench_realism_cl: `qwen3.5-27b-vlmnav_pai04cam_render`, `qwen3.5-27b-vlmnav_pai04cam_transfer-edge`.

## Outcomes and tests

- Primary: pedestrian contact, transfer minus render, 95% bootstrap interval resampling episodes within setups, exact
  McNemar test. Secondary: success (same tests).
- Perception, descriptive, from perception.jsonl: per condition, the share of true people within the camera's view and
  8 m that the tracker reports within 1 m of their position (recall), and tracked people with no true person within
  1 m per decision (false tracks).
- Per setup: descriptive.

## Validity

As in `plan_realism_cl.md`: a transfer run is valid if no transfer session failed, no decision saw a lagged or
missing transfer, and model request errors are below the benchmark's threshold; an invalid run is rerun unchanged.
