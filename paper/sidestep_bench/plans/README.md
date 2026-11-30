# Analysis plans

Verbatim copies of the working notes that fixed each analysis before its runs (copied 2026-11-02; contents
unchanged). Last-modified times of the originals (UTC) and SHA-256 of the contents:

- `promotion_rule.md`: 2026-10-31 21:27:26, `8a182c7ba5d2a7c7`
- `plan_cvpr.md`: 2026-10-31 23:58:01, `100909acc8f6bdb9`
- `plan_dwaseeds.md`: 2026-11-02 00:43:40, `235e15739cff1507`
- `plan_students.md`: 2026-11-02 12:07:38, `501571ebb62895b4`
- `plan_planners_camera_rep.md`: 2026-11-05 10:01:00, `ec4f1cac945483d2`
- `plan_planners_camera.md`: 2026-11-05 08:07:36, `8b1d4965aab13e44`
- `plan_students_camera_rep.md`: 2026-11-05 07:54:12, `b70d3d1f7f27bf6f`
- `plan_realism_cl_camera_gemma.md`: 2026-11-05 02:44:17, `383859a1bfedfe76`
- `plan_crowd_shift_orca.md`: 2026-11-05 02:44:17, `f4e5869781423dd5`
- `plan_orca.md`: 2026-11-05 01:00:01, `aeffe07fea781fb6`
- `plan_camera_citywalker.md`: 2026-11-05 00:52:27, `657fe8955ef441f0`
- `plan_crowd_shift.md`: 2026-11-05 00:47:30, `9d8f4eb25cc6b19a`
- `plan_realism_cl_camera.md`: 2026-11-04 23:57:33, `460a540a5bc26ee8`
- `plan_sanity_nopeople.md`: 2026-11-04 23:54:06, `ea09771d5a7fc2ef`
- `plan_realism_cl_nav_more.md`: 2026-11-04 23:28:07, `8a610907ccdc4444`
- `plan_realism_cl_nav.md`: 2026-11-04 23:22:01, `e73e7ab928fe64fc`
- `plan_realism_cl_named_rep.md`: 2026-11-04 22:17:14, `e2dc78c6675c5fdd`
- `plan_realism_cl_named.md`: 2026-11-04 17:41:33, `df06de76f1e2c07c`
- `plan_realism_cl.md`: 2026-11-04 17:12:40, `2df0ec1559bdb1b6`

`promotion_rule.md`: the rule that selected the interface's test configuration, fixed 2026-10-31 21:08 UTC; its
last paragraph records the decision, appended at 21:28 UTC. `plan_cvpr.md`: the analysis plan, fixed before the
runs it covers (2026-11-01 00:00 UTC). `plan_dwaseeds.md`: the planner replication on seeds 4-6, fixed before it ran.
`plan_students.md`: the non-privileged policies' runs and comparisons, written at 12:07:31 UTC before any of their
results was read; the smoke run's start time in it was corrected at 12:07:38 UTC.
`plan_realism_cl.md`: the closed-loop realism comparison, written at 2026-11-04 17:12:40 UTC while the first transfer run was running and before any transfer outcome was written.
`plan_realism_cl_named.md`: an exploratory named-action arm of the realism comparison, written at 2026-11-04 17:41:33 UTC before any of its runs.
`plan_realism_cl_named_rep.md`: a pre-specified replication of the named-action arm on seeds 4-6, written at 2026-11-04 22:17:14 UTC after that arm's result and before any run of the replication.
`plan_realism_cl_nav.md`: closed-loop realism for CityWalker and EgoActor-8B, written at 2026-11-04 23:22:01 UTC before any run of it (smoke runs on held-out seed 7 follow it).
`plan_realism_cl_nav_more.md`: exploratory realism arms for LightNav-0 and InternVLA-N1 System 2, written at 2026-11-04 23:28:07 UTC before any of their runs.
`plan_sanity_nopeople.md`: the adapter check without pedestrians, written at 2026-11-04 23:54:06 UTC before any of its runs.
`plan_realism_cl_camera.md`: realism with the onboard camera tracker (Qwen3.5-27B, PAI), written at 2026-11-04 23:57:33 UTC before any of its runs.
`plan_crowd_shift.md`: the out-of-training crowd check (doubled crowd), written at 2026-11-05 00:41:27 UTC before any run of it; the slot cap in its condition was corrected (20, not 40 slots per tile) at 2026-11-05 00:47:30 UTC, after a two-robot smoke run on held-out seed 7 and before any analysed run.
`plan_camera_citywalker.md`: CityWalker with a camera at a person's eye height, written at 2026-11-05 00:52:27 UTC before any analysed run.
`plan_orca.md`: ORCA as a second classical reference (exploratory), written at 2026-11-05 01:00:01 UTC before any analysed run.
`plan_realism_cl_camera_gemma.md`: the camera-tracker arm with Gemma 4 and Holm over both models, written at 2026-11-05 02:44:17 UTC before any of its runs.
`plan_crowd_shift_orca.md`: ORCA under the doubled crowd (exploratory), written at 2026-11-05 02:44:17 UTC before any of its runs.
`plan_students_camera_rep.md`: a pre-specified replication on seeds 4-6 of the students against the models with the onboard camera tracker, written at 2026-11-05 07:54:12 UTC before any of its runs.
`plan_planners_camera.md`: the dynamic-window planner and ORCA with the onboard camera tracker (exploratory), written at 2026-11-05 08:07:36 UTC before any of its runs.
`plan_planners_camera_rep.md`: a replication on seeds 4-6 of the planners with the onboard camera tracker against the models with it, written at 2026-11-05 10:01:00 UTC before any of its runs.
