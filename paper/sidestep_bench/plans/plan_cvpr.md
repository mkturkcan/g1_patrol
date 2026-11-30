# Sidestep -> CVPR 2027 (registration Nov 10, paper Nov 16 AoE; target: complete draft Nov 5)

Thesis: foundation models see pedestrians but do not anticipate them; the FM-teacher gap is anticipation + action
interface; a model-agnostic predictive-affordance interface supplies it for any decision maker (a fixed rule too); FMs
matter only where semantics (social norms) matter.

Planned analyses (fixed 2026-11-01 00:00 UTC, before E1-E5 results):
- E1 factorial 2^(6-2) res IV (E=ABC, F=BCD), test seeds 1-3, goal track, both setups, Qwen3.5-27B + Gemma 4 31B VLMnav;
  logistic mixed model success/ped/struct/road/timeout ~ A..F + model + setup + (1|scenario = seed:env:setup);
  report average marginal effects (pp) with 95% CIs; Holm over the 6 main effects per outcome.
- E2 full interface vs plain per model (all open FMs with VLMnav adapters), paired McNemar per cell, Holm per family;
  pooled mixed model for the lift; Kendall tau of model rankings plain vs interface.
- E3 onboard perception (detector + depth + CV tracker, 90 deg; noisy 360 deg tracker) vs oracle tracks.
- E4 social norms (queues/groups): split_group rate, success, contacts; FM+interface vs rule+interface, norm prompt,
  semantic labels.
- E5 all-aware crowd; sampling replicates of the corners; seeds 4-6 for headline configs; equivalence (TOST, +-10 pp)
  for FM vs rule with the same interface, pooled over cells.
- Power (from test pairs, median discordance 0.29): 10 pp needs 227 (alpha .05) / 370 (Holm, 8) pairs per cell;
  15 pp 100/163; 20 pp 55/91.

Run bookkeeping: queue runner (scratchpad bench/queue_runner.sh, queue_p2.txt) on Qwen27 (GPUs 0-1, port 8003) and
Gemma (GPUs 2-3, port 8031), pid files serve_*_p2.pid. Factorial logs: logs/bench_fact.
