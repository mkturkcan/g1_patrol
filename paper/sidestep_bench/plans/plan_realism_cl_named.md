# Amendment: closed-loop realism with named actions (exploratory)

Written 2026-11-04 (time below) before any run of this arm. Same question, conditions, episodes, validity rules and
tests as `plan_realism_cl.md`, for Qwen3.5-27B through its named actions (`--model chat_vlm`, one action per 0.4 s:
`--chunk_steps 4`; the model sees the raw image, without arrows), render (`--pose_every_step`) against streamed
transfer (edge control). Labels `qwen3.5-27b-named04_render` and `qwen3.5-27b-named04_transfer-edge` in
logs/bench_realism_cl. Reported as exploratory (added after the planned comparison); no Holm family with the planned
comparison.
