Test promotion rule (fixed 2026-10-31 21:08 UTC, before the wide-corridor dev results)

Candidates (dev evidence so far, goal track, seeds 7-8, 64 episodes per cell):
  A. stack-road       = avoid prompt + 0.5 s + lidar-checked moves + motion arrows + roadway arrows
                        sidewalk SR (as stack-safe) Q 42 / G 44; crossing SR Q 62 / G 70
  B. stack-road-lidar-360-wide = A + lidar arrows + 360 degree people tracker + 0.40 m corridor
                        sidewalk: stack-safe-lidar-360-wide; crossing: stack-safe-road-lidar-360-wide (pending)

Rule: promote B if its mean dev success over the four cells (2 models x 2 setups) exceeds A's by at least 3 points and
no single cell drops by more than 5 points against A; otherwise promote A. One configuration is promoted; the test set
(seeds 1-3, both setups, goal and language tracks) is run once and compared, paired, with the main-grid VLMnav baseline
and with the earlier stack (logs/bench_test/<model>_stack), Holm within each comparison family.

Decision (21:28 UTC): B's dev cells: sidewalk Q 47 / G 52 (run without roadway arrows), crossing Q 81 / G 81; mean 65.3
vs A's 54.5 (+10.8), no cell below A -> promote B (jobs_test_stack-road-lidar-360-wide.jsonl). Note: on the sidewalk
B without roadway arrows entered the roadway in 16% (Qwen); the promoted configuration has them.
