# Amendment: closed-loop realism for LightNav-0 and InternVLA-N1 System 2 (exploratory)

Written 2026-11-04 23:28:07 UTC, before any run of these arms (including smoke runs), while the planned arms of
`plan_realism_cl_nav.md` (CityWalker, EgoActor-8B) were running and before any of their outcomes was read.

- Same question, conditions (render with `--pose_every_step`; streamed transfer, edge control, window 51, sink 1),
  episodes (goal track, sidewalk and crossing, test seeds 1-3, 192 per model and condition), validity rules and tests
  as `plan_realism_cl_nav.md`, for the two remaining navigation models of the benchmark, with their benchmark
  adapters.
- Clock: LightNav-0 holds each velocity command for 0.4 s (`--chunk_steps 4`; in the benchmark it alternates 0.2 and
  0.3 s, the checkpoint's 4 Hz). InternVLA-N1 System 2 executes its discrete actions as in the benchmark, followed by
  standing until the next 0.4 s boundary (`--decision_grid 4`).
- Labels in logs/bench_realism_cl: `lightnav-0-grid04_{render,transfer-edge}`,
  `internvla-n1-s2-grid04_{render,transfer-edge}`.
- Reported as exploratory, with unadjusted McNemar p-values; not part of the Holm family of the planned comparison.
