# Analysis plan: Route-ORCA, a planner reference with a remembered map

Written 2026-11-19, before any Route-ORCA run in the simulator (a 2D toy of the construction chicane without the
simulator checked that the code runs).

## Motivation (from the published test episodes of ORCA and the dynamic-window planner, goal track)

ORCA fails 63 of 192 episodes: 38 time-outs (23 of the 24 construction-zone episodes, 8 plaza, 7 doorway), 19
pedestrian contacts (16 with pedestrians who do not notice the robot; the pedestrian closed the gap in 13), 5 structure
contacts, 1 fall. Both planners are reactive: they head for the goal and stop in front of a structure that lies across
the straight line.

## Design

`run.py --model route_orca` (g1_patrol.bench.planners.RouteOrca). ORCA's inputs and constraints, with the preferred
velocity taken from a route: the lidar's structure hits and the roadway rays are accumulated on a 0.1 m grid in the
odometry frame, the cost-to-go to the goal is computed over it (Dijkstra, every 0.3 s), and the robot prefers the point
1 m down the route. Flags as ORCA's (`--plan_s 0.1 --motion_arrows 2.0 --lidar_arrows --roadway_arrows --people360
--half_width 0.40`). Goal track only.

## Development (seeds 7-10, both setups, 256 episodes per variant; seeds 9-10 are new)

- V0 ORCA (the reference, rerun on these seeds)
- V1 Route-ORCA, ORCA's people parameters (responsibility 0.5, horizon 2 s): the effect of the route alone
- V2 V1 with responsibility 1.0 (the robot takes all of the avoidance)
- V3 V2 with a people horizon of 3 s

Added 2026-11-19 after V0-V3 (dev success 65.6, 83.2, 84.4, 82.0%), before their runs. V2's failures: 26 pedestrian
contacts (21 with inattentive pedestrians; the robot nearly stood still in 15), 5 falls, of which 4 followed a route
around the back of the tile into unmapped ground.
- V4 V2 with the route kept between the start and the goal (no cells more than 1.5 m behind the start or beyond the goal)
- V5 V4 with the tracked people's forecast paths (4 s, 0.8 m to each side) as a cost of the route (weight 4), so that
  the route leaves an oncoming person's line early

Further variants may be added during development if the failures of V1-V3 suggest them; they are listed here before
their runs. Selection: the variant with the highest success over the 256 episodes; within 1 point, the one with fewer
pedestrian contacts.

## Test (run once, seeds 1-3, both setups, 192 episodes; replication on seeds 4-6)

The selected variant against ORCA (primary), the dynamic-window planner and the privileged policy on the same
episodes: paired difference in success, 95% bootstrap interval, exact McNemar test, Holm over the three comparisons.
Pedestrian contact reported the same way (secondary). The episodes of the test seeds were used to diagnose ORCA's
failures by tile type (above); no Route-ORCA parameter is set on them.

## Selection (2026-11-19, before any test run)

Dev success over 256 episodes: V0 65.6, V1 83.2, V2 84.4, V3 82.0, V4 83.6, V5 80.5%; pedestrian contact 7.4, 9.8,
10.2, 10.5, 10.2, 9.0%. By the rule, V2 (Route-ORCA with responsibility 1.0) is selected: it has the highest success,
and V4, within 1 point, has the same pedestrian contact rate. Neither refinement of the second round helped: the
bounded route (V4) turned three falls into time-outs, and the people-path cost (V5) lowered success by 3.9 points
[-8.2, +0.4] against V2. Test: V2 on seeds 1-3; replication: V2 and ORCA on seeds 4-6.

## Results (2026-11-19; test run once)

Test, seeds 1-3, goal track, 192 episodes: Route-ORCA 79.7% [73, 85] success; ORCA 67.2%, dynamic-window planner 64.1%,
privileged policy 71.4% on the same episodes. Paired differences in success: against ORCA +12.5 [+5.2, +19.8] points
(McNemar p = 0.0012, Holm 0.0024), against the dynamic-window planner +15.6 [+8.3, +22.9] (p = 0.0001, Holm 0.0003),
against the privileged policy +8.3 [+1.0, +15.6] (p = 0.037, Holm 0.037). Pedestrian contact 14.6% against ORCA's 9.9%
(+4.7 [-0.5, +10.4], p = 0.14) and the privileged policy's 7.3% (+7.3 [+1.0, +13.5], p = 0.034). By tile type
(Route-ORCA / ORCA): sidewalk 18/17 of 24, shed 19/22, construction 12/0, doorway 22/12, crosswalk 44/45 of 48, plaza
38/33.

Replication, seeds 4-6, 192 episodes: Route-ORCA 77.1% [71, 82], ORCA 67.2%; +9.9 [+2.6, +17.2] points (p = 0.013);
pedestrian contact 16.7% against 8.3% (+8.3 [+3.1, +14.1], p = 0.005).

Reading: the route removes ORCA's time-outs (19.8% to 2.1% on the test seeds); part of the episodes it opens end in a
contact with a pedestrian, mostly one who does not notice the robot. Logs: logs/bench_planner/{dev,test,rep}.
