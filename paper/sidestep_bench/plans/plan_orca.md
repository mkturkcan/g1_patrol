# Analysis plan: ORCA as a second classical reference (exploratory)

Written 2026-11-05 01:00:01 UTC, before any analysed run (smoke runs on held-out seed 7 check that it runs and are not analysed).

## Question

How does optimal reciprocal collision avoidance (ORCA), the classical crowd-navigation method, compare with the models
with the \PAI{} and with the dynamic-window planner, given the same inputs?

## Design (fixed here, not tuned on test episodes)

- Controller `run.py --model orca` (controllers.Orca): each tracked person adds ORCA's half-plane for the horizon of
  the people term (2 s) and the required gap between centers (0.6 m), with half of the avoidance assigned to the robot;
  each point of the 360 degree lidar's structures and of the roadway adds a half-plane for 1 s with the corridor's half
  width (0.40 m), assigned to the robot alone. The velocity closest to the preferred one (towards the goal at 0.8 m/s, or
  along the start heading on the language track) among those satisfying every half-plane, else the least violating,
  on a 0.05 m/s grid; decisions every 0.1 s.
- Inputs as the dynamic-window planner's: the lidar's 72 sectors, the roadway map, ideal 360 degree tracks, the goal
  (goal track) or the start heading from odometry (language track). Flags: `--plan_s 0.1 --motion_arrows 2.0
  --lidar_arrows --roadway_arrows --people360 --half_width 0.40`.
- Episodes: test seeds 1-3, both tracks and setups (384 episodes); label `orca_full` in logs/bench_test.

## Analysis (exploratory)

- Success and pedestrian contact per cell and on the goal track (Wilson intervals); the leaderboard row.
- Each model with the \PAI{} against ORCA on the goal track: paired difference, 95% bootstrap interval, exact McNemar
  test, Holm over the ten models (as for the planner).
