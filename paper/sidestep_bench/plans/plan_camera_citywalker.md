# Analysis plan: CityWalker with a camera at a person's eye height

Written 2026-11-05 00:52:27 UTC, before any analysed run (a two-robot smoke run on held-out seed 7 without pedestrians checked the
view and is not analysed).

## Question

CityWalker was trained on video from people walking in cities; the G1's head camera is 1.2 m above the ground and
pitched 12 degrees down. Does a camera at a person's eye height, looking level, change CityWalker's success on the
benchmark's episodes?

## Design

- CityWalker through its benchmark adapter (0.5 s decisions), the head camera raised by 0.4 m (about 1.6 m above the
  ground) and pitched 0 degrees (`--camera_raise 0.4 --camera_pitch_deg 0`); the walking robot, the episodes and the
  adapter are unchanged.
- Episodes: goal track, sidewalk and crossing, test seeds 1-3 (192), with pedestrians (paired with the benchmark's
  CityWalker runs) and without pedestrians (paired with the sanity runs of `plan_sanity_nopeople.md`).
- Labels in logs/bench_camera: `citywalker-eye` (with pedestrians), `citywalker-eye-nopeople` (without).

## Outcomes and tests

- Primary: success with pedestrians, eye-height camera minus head camera, 95% bootstrap interval, exact McNemar test.
- Secondary: success without pedestrians (same test); structure contact and roadway entry, descriptive.
