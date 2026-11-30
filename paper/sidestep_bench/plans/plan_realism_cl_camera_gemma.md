# Amendment: the camera-tracker realism arm with a second model (Gemma 4)

Written 2026-11-05 02:44:17 UTC, before any run of the camera-tracker arm with either model.

- Same design, outcomes, tests and validity as `plan_realism_cl_camera.md`, also for Gemma 4 31B (served as for its
  realism runs: vLLM 0.32 on two GPUs with a fixed KV cache), labels `gemma-4-31b-vlmnav_pai04cam_render` and
  `gemma-4-31b-vlmnav_pai04cam_transfer-edge`.
- The primary (pedestrian contact) and secondary (success) tests are Holm-adjusted over the two models, as in
  `plan_realism_cl.md`. If Gemma 4's arm cannot be completed, Qwen3.5-27B's tests are reported unadjusted, as in the
  original plan.
