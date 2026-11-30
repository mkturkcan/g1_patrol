"""Route-ORCA against ORCA in a 2D model of the construction chicane (no simulator): boxes, a 72-sector lidar with two
rays per sector, roadway rays and a kinematic robot."""
import math

import numpy as np
import pytest

pytest.importorskip("scipy")
from g1_patrol.bench.controllers import Observation, Orca  # noqa: E402
from g1_patrol.bench.planners import RouteOrca  # noqa: E402

KW = dict(plan_s=0.1, motion_arrows=2.0, roadway_arrows=True, lidar_arrows=True, people360=True, anticipation_gap=0.6,
          half_width=0.40)


def ray_boxes(p, ang, boxes, max_range):
    d, dx, dy = max_range, math.cos(ang), math.sin(ang)
    for x0, x1, y0, y1 in boxes:
        tmin, tmax = 0.0, max_range
        for o, dd, lo, hi in ((p[0], dx, x0, x1), (p[1], dy, y0, y1)):
            if abs(dd) < 1e-9:
                if o < lo or o > hi:
                    tmin = 1e9
            else:
                a, b = (lo - o) / dd, (hi - o) / dd
                tmin, tmax = max(tmin, min(a, b)), min(tmax, max(a, b))
        if tmin <= tmax:
            d = min(d, tmin)
    return d


def play(ctrl, clear, seconds=40.0):
    """A fence from the facade and barriers from the curb leave a chicane `clear` m wide; the goal is straight ahead."""
    curb, facade = -1.6, 2.4
    fence_y, bx, by = curb + clear, -0.5 + clear + 0.3, facade - clear - 0.3
    boxes = [(-3.55, -3.45, fence_y, facade), (-3.5, -0.5, fence_y - 0.05, fence_y + 0.05),
             (bx - 0.3, bx + 0.3, curb + 0.1, by), (bx, 3.5, by - 0.3, by + 0.3), (-9, 9, facade, facade + 0.5)]
    street = [(-9, 9, curb - 6, curb)]
    pos, yaw, goal, t = np.array([-7.0, 0.3]), 0.0, np.array([7.0, 0.3]), 0.0
    rays = list(ctrl.angles) + [math.pi / 2, -math.pi / 2, math.pi]
    ctrl.reset(0)
    while t < seconds:
        lidar = [min(ray_boxes(pos, yaw - math.pi + (s + o) * math.radians(5), boxes, 5.0) for o in (0.25, 0.75))
                 for s in range(72)]
        road = [ray_boxes(pos, yaw + a, street, 10.0) for a in rays]
        rel = goal - pos
        goal_b = (math.cos(yaw) * rel[0] + math.sin(yaw) * rel[1], -math.sin(yaw) * rel[0] + math.cos(yaw) * rel[1])
        obs = Observation(None, None, goal_b, t, (float(pos[0]), float(pos[1]), yaw), None, [], None, road, lidar, None)
        vx, vy, w = ctrl.act(0, obs).command
        pos = pos + 0.1 * np.array([math.cos(yaw) * vx - math.sin(yaw) * vy, math.sin(yaw) * vx + math.cos(yaw) * vy])
        yaw, t = yaw + 0.1 * w, t + 0.1
        if any(x0 - 0.25 < pos[0] < x1 + 0.25 and y0 - 0.25 < pos[1] < y1 + 0.25 for x0, x1, y0, y1 in boxes):
            return "collision"
        if pos[1] < curb:
            return "roadway"
        if np.linalg.norm(goal - pos) < 0.5:
            return "goal"
    return "time_out"


def test_orca_stops_at_the_fence():
    assert play(Orca(1, "sidewalk", "goal", **KW), 1.4) == "time_out"


@pytest.mark.parametrize("clear", [1.8, 1.4, 1.0])
def test_route_orca_threads_the_chicane(clear):
    assert play(RouteOrca(1, "sidewalk", "goal", **KW), clear) == "goal"
