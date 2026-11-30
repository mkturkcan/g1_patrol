"""Route-ORCA: ORCA with a remembered map and a route (a planner reference with the interface's inputs; no model).

ORCA (controllers.Orca) heads straight for the goal and resolves conflicts in velocity space. With the goal behind a
structure it stops in front of it: on the test episodes it timed out in 23 of 24 construction-zone episodes, whose
walkway is a chicane, and in 7 of 24 doorway episodes. Route-ORCA keeps ORCA's constraints and changes where it wants
to go:

* a map: the 360 degree lidar's structure hits and the roadway's border (from the map's rays) are accumulated in the
  odometry frame on a 0.1 m grid; cells seen through are cleared again;
* a route: the cost-to-go to the goal over the grid (Dijkstra; structures and roadway grown by the robot's corridor,
  with a penalty that keeps the route off walls) gives the preferred velocity, towards the point 1 m down the route;
* people: ORCA's half-planes, with the share of the avoidance the robot takes and the horizon as parameters
  (pedestrians who do not notice the robot do not reciprocate).

Inputs as ORCA's (lidar sectors, roadway rays, ideal 360 degree tracks, the goal's position, odometry). Goal track only.
"""

from __future__ import annotations

import math
import time

import numpy as np
from scipy import ndimage
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

from .controllers import STEP_S, Decision, Orca

CELL = 0.1
X0, X1, Y0, Y1 = -11.0, 11.0, -7.5, 7.5
NX, NY = int(round((X1 - X0) / CELL)), int(round((Y1 - Y0) / CELL))
LIDAR_RANGE = 5.0
BLOCKED = 200.0  # cost per meter through a blocked cell (finite, so that a robot inside one finds its way out)


def _grid_graph():
    """The 8-connected grid as a CSR matrix whose data can be rewritten in place: (matrix, order, u, v, length)."""
    idx = np.arange(NX * NY).reshape(NX, NY)
    us, vs, ls = [], [], []
    for dx, dy in ((1, 0), (0, 1), (1, 1), (1, -1)):
        a = idx[max(0, -dx):NX - max(0, dx), max(0, -dy):NY - max(0, dy)]
        b = idx[max(0, dx):NX - max(0, -dx), max(0, dy):NY - max(0, -dy)]
        for u, v in ((a, b), (b, a)):
            us.append(u.ravel())
            vs.append(v.ravel())
            ls.append(np.full(u.size, CELL * math.hypot(dx, dy)))
    u, v, length = np.concatenate(us), np.concatenate(vs), np.concatenate(ls)
    m = csr_matrix((np.arange(1, len(u) + 1, dtype=float), (u, v)), shape=(NX * NY, NX * NY))
    order = m.data.astype(int) - 1  # (m.data[k] is the edge order[k])
    return m, order, u, v, length


class RouteMap:
    """One robot's map and route (grid indices [ix, iy]; world = the tile frame of the odometry)."""

    def __init__(self, graph, rays, hard: float, soft: float, wall_cost: float):
        self.graph, self.rays = graph, rays
        self.hard, self.soft, self.wall_cost = hard, soft, wall_cost
        self.occ = np.zeros((NX, NY), bool)
        self.road = np.zeros((NX, NY), bool)
        self.virtual = np.zeros((NX, NY), bool)
        self.field = None
        self.goal = None

    @staticmethod
    def cell(x, y):
        return (np.clip(((np.asarray(x) - X0) / CELL).astype(int), 0, NX - 1),
                np.clip(((np.asarray(y) - Y0) / CELL).astype(int), 0, NY - 1))

    def update(self, pose, lidar, roadway):
        px, py, yaw = pose
        if lidar:
            d = np.asarray(lidar, dtype=float)
            # clear what the lidar sees through (the wedge of each sector up to its return)
            ix0, iy0 = self.cell(px - LIDAR_RANGE, py - LIDAR_RANGE)
            ix1, iy1 = self.cell(px + LIDAR_RANGE, py + LIDAR_RANGE)
            xs = X0 + (np.arange(ix0, ix1 + 1) + 0.5) * CELL
            ys = Y0 + (np.arange(iy0, iy1 + 1) + 0.5) * CELL
            dx, dy = xs[:, None] - px, ys[None, :] - py
            r = np.hypot(dx, dy)
            sector = (((np.arctan2(dy, dx) - yaw + math.pi) % (2 * math.pi)) / (2 * math.pi) * len(d)).astype(int)
            seen = r < np.minimum(d[np.clip(sector, 0, len(d) - 1)], LIDAR_RANGE) - 0.15
            self.occ[ix0:ix1 + 1, iy0:iy1 + 1] &= ~seen
            # returns: at the two rays of each sector
            hit = np.flatnonzero(d < LIDAR_RANGE - 0.05)
            if len(hit):
                width = 2 * math.pi / len(d)
                for off in (0.25, 0.75):
                    a = yaw - math.pi + (hit + off) * width
                    ix, iy = self.cell(px + d[hit] * np.cos(a), py + d[hit] * np.sin(a))
                    self.occ[ix, iy] = True
        if roadway:
            pts = {}
            for k, (a, dist) in enumerate(zip(self.rays, roadway)):
                if dist < 9.5:
                    pts[k] = (px + dist * math.cos(yaw + a), py + dist * math.sin(yaw + a), dist * math.sin(a))
            for k, (x, y, lat) in pts.items():
                self.road[self.cell(x, y)] = True
                nxt = pts.get(k + 1)  # (the border between two neighbouring rays that end on the same side)
                if nxt is not None and k + 1 < len(self.rays) - 1 and lat * nxt[2] > 0 and math.hypot(nxt[0] - x, nxt[1] - y) < 4.0:
                    n = int(math.hypot(nxt[0] - x, nxt[1] - y) / (CELL / 2)) + 1
                    self.road[self.cell(np.linspace(x, nxt[0], n), np.linspace(y, nxt[1], n))] = True

    def plan(self, goal_xy, people=(), people_cost: float = 0.0, people_s: float = 4.0, people_m: float = 0.8):
        m, order, u, v, length = self.graph
        blocked = self.occ | self.road | self.virtual
        dist = ndimage.distance_transform_edt(~blocked) * CELL if blocked.any() else np.full((NX, NY), 9.0)
        cost = 1.0 + self.wall_cost * np.clip((self.soft - dist) / max(self.soft - self.hard, 1e-6), 0.0, 1.0)
        if people_cost > 0.0 and len(people):  # (where the tracked people will walk: the route keeps off their paths)
            paths = np.zeros((NX, NY), bool)
            for x, y, vx, vy in people:
                n = int(math.hypot(vx, vy) * people_s / (CELL / 2)) + 1
                ts = np.linspace(0.0, people_s, n)
                paths[self.cell(x + vx * ts, y + vy * ts)] = True
            near = ndimage.distance_transform_edt(~paths) * CELL
            cost = cost + people_cost * np.clip((people_m - near) / people_m, 0.0, 1.0)
        cost = np.where(dist < self.hard, BLOCKED, cost).ravel()
        m.data[:] = (length * 0.5 * (cost[u] + cost[v]))[order]
        gi, gj = self.cell(*goal_xy)
        self.field = dijkstra(m, directed=True, indices=int(gi) * NY + int(gj)).reshape(NX, NY)
        self.clearance = dist
        self.goal = goal_xy

    def lookahead(self, x, y, meters: float):
        """The point `meters` down the route from (x, y), and the route's remaining cost there."""
        i, j = (int(c) for c in self.cell(x, y))
        for _ in range(int(round(meters / CELL))):
            best, bi, bj = self.field[i, j], i, j
            for di in (-1, 0, 1):
                for dj in (-1, 0, 1):
                    a, b = i + di, j + dj
                    if 0 <= a < NX and 0 <= b < NY and self.field[a, b] < best:
                        best, bi, bj = self.field[a, b], a, b
            if (bi, bj) == (i, j):
                break
            i, j = bi, bj
        return X0 + (i + 0.5) * CELL, Y0 + (j + 0.5) * CELL, float(self.field[i, j])


class RouteOrca(Orca):
    name = "route-orca"
    tracks = ("goal",)

    def __init__(self, n: int, setup: str, track: str, responsibility: float = 0.5, people_horizon: float | None = None,
                 replan_s: float = 0.3, lookahead_m: float = 1.0, hard_m: float = 0.3, soft_m: float = 0.8,
                 wall_cost: float = 3.0, stuck_s: float = 6.0, guide: bool = True, behind_m: float | None = None,
                 people_cost: float = 0.0, people_s: float = 4.0, people_m: float = 0.8, **kwargs):
        super().__init__(n, setup, track, **kwargs)
        self.RESPONSIBILITY = responsibility
        self.people_horizon, self.replan_s, self.lookahead_m = people_horizon, replan_s, lookahead_m
        self.hard_m, self.soft_m, self.wall_cost, self.stuck_s, self.guide = hard_m, soft_m, wall_cost, stuck_s, guide
        self.behind_m, self.people_cost, self.people_s, self.people_m = behind_m, people_cost, people_s, people_m
        self.graphs = [_grid_graph() for _ in range(n)]  # (one per robot: act() runs in threads)
        self.rays = list(self.angles) + [math.pi / 2, -math.pi / 2, math.pi]
        # the roadway's rays sorted by angle, so that neighbours in the list are neighbours in angle (back ray last)
        self.ray_order = sorted(range(len(self.rays) - 1), key=lambda k: self.rays[k]) + [len(self.rays) - 1]
        self.maps: list[RouteMap | None] = [None] * n
        self.state = [dict() for _ in range(n)]

    def reset(self, i):
        super().reset(i)
        self.maps[i] = None
        self.state[i] = {}

    def preferred(self, i, obs):
        """The preferred velocity in the robot's frame: along the route over the remembered map."""
        goal = np.asarray(obs.goal, dtype=float)
        dist = float(np.linalg.norm(goal))
        direct = goal / max(dist, 1e-6) * min(self.TOP_SPEED, dist)
        if not self.guide or obs.pose is None:
            return direct, {}
        px, py, yaw = obs.pose
        c, s = math.cos(yaw), math.sin(yaw)
        m = self.maps[i]
        if m is None:
            m = self.maps[i] = RouteMap(self.graphs[i], [self.rays[k] for k in self.ray_order], self.hard_m, self.soft_m,
                                        self.wall_cost)
        m.update(obs.pose, obs.lidar, [obs.roadway[k] for k in self.ray_order] if obs.roadway else None)
        st = self.state[i]
        goal_w = (px + c * goal[0] - s * goal[1], py + s * goal[0] + c * goal[1])
        if self.behind_m is not None and "bounded" not in st:
            # the route stays between the start and the goal: no detours behind the start or beyond the goal
            ax, ay = (goal_w[0] - px) / max(dist, 1e-6), (goal_w[1] - py) / max(dist, 1e-6)
            gx = X0 + (np.arange(NX)[:, None] + 0.5) * CELL
            gy = Y0 + (np.arange(NY)[None, :] + 0.5) * CELL
            along = (gx - px) * ax + (gy - py) * ay
            m.virtual |= (along < -self.behind_m) | (along > dist + self.behind_m)
            st["bounded"] = True
        if m.field is None or obs.t - st.get("planned", -9.0) >= self.replan_s - 1e-6:
            # stuck: no progress along the route for a while with nobody near -> close the spot ahead and replan
            if m.field is not None:
                here = float(m.field[m.cell(px, py)])
                best = st.get("best", (math.inf, obs.t))
                if here < best[0] - 0.3:
                    st["best"] = (here, obs.t)
                elif obs.t - best[1] > self.stuck_s:
                    near = min((math.hypot(f, l) for f, l, _, _ in (obs.people or [])), default=9.0)
                    if near > 1.5 and "target" in st:
                        ix, iy = m.cell(*st["target"])
                        m.virtual[max(0, ix - 3):ix + 4, max(0, iy - 3):iy + 4] = True
                        st["closed"] = st.get("closed", 0) + 1
                    st["best"] = (math.inf, obs.t)
            walkers = [(px + c * f - s * l, py + s * f + c * l, c * vf - s * vl, s * vf + c * vl)
                       for f, l, vf, vl in (obs.people or [])] if self.people_cost > 0.0 else ()
            m.plan(goal_w, walkers, self.people_cost, self.people_s, self.people_m)
            st["planned"] = obs.t
            if "best" not in st or not math.isfinite(st["best"][0]):
                st["best"] = (float(m.field[m.cell(px, py)]), obs.t)
        if dist < self.lookahead_m:
            return direct, {"route": "goal"}
        tx, ty, _ = m.lookahead(px, py, self.lookahead_m)
        st["target"] = (tx, ty)
        dx, dy = tx - px, ty - py
        local = np.array([c * dx + s * dy, -s * dx + c * dy])
        norm = float(np.linalg.norm(local))
        if norm < 0.2:
            return direct, {"route": "short"}
        return local / norm * min(self.TOP_SPEED, dist), {"route": f"{math.degrees(math.atan2(local[1], local[0])):+.0f}"}

    def act(self, i, obs):
        t0 = time.perf_counter()
        pts, people = self.obstacle_points(obs), obs.people or []
        horizon = self.people_horizon or self.motion_arrows or 2.0
        v_robot = self.last[i]
        lines = []
        for f, l, vf, vl in people:
            lines.append(self.orca_line(np.array([f, l]), v_robot - np.array([vf, vl]), self.anticipation_gap, horizon,
                                        self.RESPONSIBILITY, v_robot, self.plan_s))
        for p in pts:
            if float(p @ p) < (LIDAR_RANGE - 0.05) ** 2:  # (the lidar's range limit is not a structure)
                lines.append(self.orca_line(np.asarray(p, dtype=float), v_robot.copy(), self.half_width,
                                            self.OBSTACLE_HORIZON_S, 1.0, v_robot, self.plan_s))
        pref, info = self.preferred(i, obs)
        cand = self.candidates
        if lines:
            points = np.stack([p for p, _ in lines])
            dirs = np.stack([d for _, d in lines])
            rel = points[None] - cand[:, None]
            viol = dirs[None, :, 0] * rel[..., 1] - dirs[None, :, 1] * rel[..., 0]
            worst = viol.max(axis=1)
        else:
            worst = np.zeros(len(cand))
        ok = worst <= 0.0
        cost = np.linalg.norm(cand - pref, axis=1)
        k = int(np.argmin(np.where(ok, cost, np.inf))) if ok.any() else int(np.argmin(worst))
        vx, vy = (float(x) for x in cand[k])
        self.last[i] = cand[k].copy()
        yaw = max(-1.0, min(1.0, math.atan2(vy, abs(vx) + 0.2) / max(self.plan_s, 0.5)))
        cmd = (max(-0.4, min(self.TOP_SPEED, vx)), max(-0.15, min(0.15, vy)), yaw)
        plan = [cmd] * max(1, round(self.plan_s / STEP_S))
        info.update({"action": f"v {vx:+.2f} {vy:+.2f}", "admissible": bool(ok.any()), "constraints": len(lines)})
        return Decision(plan[0], "", time.perf_counter() - t0, True, None, info, plan)

    def describe(self):
        d = super().describe()
        d.update({"people_horizon_s": self.people_horizon or self.motion_arrows or 2.0, "guide": self.guide,
                  "replan_s": self.replan_s, "lookahead_m": self.lookahead_m, "hard_m": self.hard_m, "soft_m": self.soft_m,
                  "wall_cost": self.wall_cost, "stuck_s": self.stuck_s, "cell_m": CELL, "behind_m": self.behind_m,
                  "people_cost": self.people_cost, "people_s": self.people_s, "people_m": self.people_m})
        return d
