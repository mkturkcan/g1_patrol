"""Bookkeeping of the benchmark's episodes: each robot's first episode after the warm-up (no simulator imports; works
on the scenario command term and the termination manager of a running environment)."""

from __future__ import annotations

from collections import deque

import numpy as np

from .protocol import OUTCOMES

CONTACT_HISTORY_S = 3.0
"""How far back (s) the track of the pedestrian a robot touched is recorded."""


class EpisodeTracker:
    """Records, for every robot, the tile kind and difficulty level, the start distance to the goal, and when its first
    episode ends: the outcome (:data:`.protocol.OUTCOMES` order), the time, the remaining distance (to the goal line
    when the scenario scores success there), the path length,
    the time spent within 0.5 m of a pedestrian and the smallest pedestrian clearance. Call :meth:`step` after every
    navigation step with the environment's done flags; robots whose episode ended are inactive.

    A pedestrian contact also records who was involved (``contact``): whether the pedestrian had noticed the robot, the
    speeds (m/s) at which the robot and the pedestrian closed the gap, the robot's speed, and the pedestrian's track
    before the contact as ``[seconds before, bearing (deg, left of the robot's heading), distance (m)]``.

    With the scenario's social pedestrians (``social``), an episode also records how often the robot passed between
    people walking together or cut through a line of people waiting (``splits``) and how close it came to such a pair
    (``link_near``, m from the segment between them; the exposure to the norm)."""

    def __init__(self, scenario, terms, seed: int, t0: float, kinds: list[str]):
        self.scenario, self.terms, self.seed = scenario, terms, seed
        self.outcomes = [o for o in OUTCOMES if o in terms.active_terms]
        n = scenario.num_envs
        self.kind = [kinds[k] for k in scenario.layout.kind[scenario.tile_row, scenario.tile_col].tolist()]
        self.level = (scenario.tile_row + 1).tolist()
        self.start_dist = scenario.success_distance().cpu().numpy()  # (to the goal line with success_line)
        self.dist = self.start_dist.copy()
        self.active = np.ones(n, dtype=bool)
        self.t = np.full(n, t0)
        self.path_len, self.near_time, self.min_gap = np.zeros(n), np.zeros(n), np.full(n, np.inf)
        self.prev_pos = scenario.robot_pos().cpu().numpy()
        self.speed = np.zeros(n)
        self.episodes: list[dict | None] = [None] * n
        self.peds = deque()  # (bearing, distance, visible) of every pedestrian after each recent step, newest last
        self.social = bool(getattr(scenario, "social", False))
        self.splits, self.link_near = np.zeros(n), np.full(n, np.inf)

    def _pedestrians(self):
        """Bearing (deg, left of the heading), distance (m) and visibility of every pedestrian (n, p)."""
        s = self.scenario
        rel = s.ped_pos.cpu().numpy() - s.robot_pos().cpu().numpy()[:, None]
        bearing = np.degrees(np.arctan2(rel[..., 1], rel[..., 0]) - s.robot_yaw().cpu().numpy()[:, None])
        return (bearing + 180.0) % 360.0 - 180.0, np.linalg.norm(rel, axis=-1), s.visible_peds().cpu().numpy()

    def _contact(self, i: int, step_s: float) -> dict:
        s = self.scenario
        k = int(s.contact_ped_index[i])
        track = []
        for lag, (bearing, dist, visible) in enumerate(reversed(self.peds), start=1):
            if visible[i, k]:
                track.append([round(lag * step_s, 2), round(float(bearing[i, k]), 1), round(float(dist[i, k]), 2)])
        return {"aware": bool(s.contact_ped_aware[i]), "robot_approach": round(float(s.contact_robot_approach_speed[i]), 2),
                "ped_approach": round(float(s.contact_ped_approach_speed[i]), 2),
                "robot_speed": round(float(self.speed[i]), 2), "track": track}

    def _record(self, i: int, outcome: str, step_s: float = 0.1):
        final = 0.0 if outcome == "goal_reached" else float(self.dist[i])  # (before the reset moved the robot)
        self.episodes[i] = {"env": int(i), "seed": self.seed, "kind": self.kind[i], "level": int(self.level[i]),
                            "outcome": outcome, "time": round(float(self.t[i]), 2),
                            "start_dist": round(float(self.start_dist[i]), 3), "final_dist": round(final, 3),
                            "path_len": round(float(self.path_len[i]), 3), "near_time": round(float(self.near_time[i]), 2),
                            "min_ped_gap": round(float(self.min_gap[i]), 3)}
        if outcome == "pedestrian_collision":
            self.episodes[i]["contact"] = self._contact(i, step_s)
        if self.social:
            self.episodes[i]["splits"] = int(self.splits[i])
            self.episodes[i]["link_near"] = round(float(min(self.link_near[i], 99.0)), 2)
        self.active[i] = False

    def _link_distance(self) -> np.ndarray:
        """Distance (m) from each robot to the nearest segment between people walking together or waiting in line."""
        s = self.scenario
        link, kind, mode = (x.cpu().numpy() for x in (s.ped_link, s.ped_link_kind, s.ped_mode))
        pos, robot = s.ped_pos.cpu().numpy(), s.robot_pos().cpu().numpy()
        out = np.full(len(robot), np.inf)
        for i in np.flatnonzero(self.active):
            for k in np.flatnonzero((link[i] >= 0) & (kind[i] >= 2) & (mode[i] != 0)):  # (groups and lines, placed)
                j = link[i, k]
                a, b = pos[i, k], pos[i, j]
                if mode[i, j] == 0 or np.linalg.norm(b - a) > 3.0:
                    continue
                ab = b - a
                t = np.clip(((robot[i] - a) @ ab) / max(float(ab @ ab), 1e-6), 0.0, 1.0)
                out[i] = min(out[i], float(np.linalg.norm(robot[i] - (a + t * ab))))
        return out

    def step(self, done, step_s: float) -> list[int]:
        """Account for one navigation step; returns the robots whose first episode just ended."""
        pos = self.scenario.robot_pos().cpu().numpy()
        gap = self.scenario.pedestrian_clearance().cpu().numpy()
        done = np.asarray(done, dtype=bool)
        hit = {o: self.terms.get_term(o).cpu().numpy() for o in self.outcomes}
        if self.social:
            split, near = self.scenario.split_event.cpu().numpy(), self._link_distance()
            self.splits[self.active] += split[self.active]
            self.link_near = np.minimum(self.link_near, near)
        ended = []
        for i in np.flatnonzero(self.active):
            self.t[i] += step_s
            if done[i]:
                self._record(i, next((o for o in self.outcomes if hit[o][i]), "time_out"), step_s)
                ended.append(int(i))
                continue
            self.path_len[i] += float(np.linalg.norm(pos[i] - self.prev_pos[i]))
            self.near_time[i] += step_s * (gap[i] < 0.5)
            self.min_gap[i] = min(self.min_gap[i], float(gap[i]))
        self.speed = np.linalg.norm(pos - self.prev_pos, axis=-1) / step_s  # (the robot's speed over the last step)
        self.prev_pos = pos
        self.dist = self.scenario.success_distance().cpu().numpy()
        self.peds.append(self._pedestrians())
        while len(self.peds) > round(CONTACT_HISTORY_S / step_s):
            self.peds.popleft()
        return ended

    def finish(self) -> list[dict]:
        for i in np.flatnonzero(self.active):  # (the time-out ends every episode first)
            self._record(i, "time_out")
        return self.episodes
