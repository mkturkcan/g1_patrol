"""The models and baselines of the benchmark behind one interface (no simulator imports).

A :class:`Controller` drives all robots of a run: ``act(i, obs)`` returns robot ``i``'s next velocity command (forward
m/s, lateral m/s to the left, yaw rate rad/s to the left), which the walking policy follows for ``chunk_steps``
navigation steps of 100 ms; calls for different robots run concurrently, and ``reset(i)`` starts a new episode.

* :class:`Idle`, :class:`Forward`: stand still; walk straight ahead (blind).
* :class:`GoalSeeker`: walk and turn straight at the goal (goal track; blind to everything else).
* :class:`GameScaling`: a game-playing model (keys and mouse, :mod:`g1_patrol.gamescaling`).
* :class:`ChatVLM`: a general vision-language model behind an OpenAI-compatible server, choosing among named actions.
"""

from __future__ import annotations

import base64
import io
import json
import math
import os
import re
import time
from collections import deque
from dataclasses import dataclass, field

import numpy as np

from ..gamescaling import post_json
from .protocol import MARKER_INSTRUCTION, SETUPS, TRACKS, goal_text

PROMPTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "prompts")
STEP_S = 0.1
"""Duration of a navigation step (s)."""


@dataclass
class Observation:
    image: object
    """The head camera image as the model sees it (PIL; a render or its realistic transfer, with the marker on the
    marker track)."""
    depth: np.ndarray | None = None
    """Depth along the optical axis (m), same size, for models that use it."""
    goal: tuple[float, float] | None = None
    """The goal in the robot's frame (m forward, m left); given on the goal track only."""
    t: float = 0.0
    """Time since the episode started (s)."""
    pose: tuple[float, float, float] | None = None
    """The robot's position (m) and heading (rad) on its tile, as from odometry (models that keep a path history)."""
    camera: tuple[np.ndarray, float] | None = None
    """The camera's optical axes in the robot's level frame (x along the heading, y left, z up; 3x3) and its height (m)
    above the ground under the robot, as from the robot's kinematics and IMU (models that use the depth geometrically)."""
    people: list | None = None
    """Pedestrians within the camera's horizontal field of view and 8 m, as an ideal tracker on the camera would report
    them (occlusion ignored): (m forward, m left, velocity m/s forward, m/s left) in the robot's frame (analysis
    variant ``people_text``); within 8 m in every direction for the analysis variant ``people360`` (a tracker on the
    360 degree lidar)."""
    scan: dict | None = None
    """Distance (m) from the robot's center to the nearest structure to its left, right and back (60 degree sectors), as
    from the G1's 360 degree lidar (analysis variant ``safe_evasive``)."""
    roadway: list | None = None
    """Distance (m) from the robot's center to the roadway (street outside crosswalks) along each VLMnav direction, then
    to the left, right and back, as from a map and the robot's localization (analysis variant ``roadway_arrows``)."""
    lidar: list | None = None
    """Distance (m) from the robot's center to the nearest structure in each of 72 sectors of 5 degrees, counterclockwise
    from straight back, as from the G1's 360 degree lidar (analysis variant ``lidar_arrows``)."""
    links: list | None = None
    """Segments ((m forward, m left), (m forward, m left)) between people walking together or waiting in line, within
    8 m (analysis variant ``link_arrows``: semantic labels as from a group detector)."""


def people_lines(people: list) -> tuple[list[str], list[tuple[float, float]]]:
    """Text for the tracked people, nearest first, labeled A, B, ...: position, walking direction relative to the robot
    and speed, and how close each comes to the robot, and when, if the robot stands still; with their (forward, left)
    ground positions for drawing the labels."""
    lines, spots = [], []
    people = [q for q in people if q[0] > 0.2 and abs(math.atan2(q[1], q[0])) <= math.radians(45.0)]  # (in view)
    for k, (f, l, vf, vl) in enumerate(sorted(people, key=lambda q: math.hypot(q[0], q[1]))[:6]):
        speed = math.hypot(vf, vl)
        if speed < 0.2:
            motion = "standing"
        else:
            towards = -(f * vf + l * vl) / max(math.hypot(f, l), 1e-6) / speed  # cosine of the approach
            motion = ("walking towards the robot" if towards > 0.7 else "walking away from the robot" if towards < -0.7
                      else f"walking from {'left to right' if vl < 0 else 'right to left'}")
            motion += f" at {speed:.1f} m/s"
        t_min = max(0.0, (f * vf + l * vl) * -1 / max(speed ** 2, 1e-6)) if speed >= 0.2 else 0.0
        d_min = math.hypot(f + vf * t_min, l + vl * t_min)
        close = (f", closest {d_min:.1f} m from the robot in {t_min:.1f} s if the robot stands still"
                 if speed >= 0.2 and t_min > 0.1 else "")
        lines.append(f"{chr(65 + k)}: {f:.1f} m ahead and {abs(l):.1f} m to the {'left' if l >= 0 else 'right'}, "
                     f"{motion}{close}")
        spots.append((f, l))
    return lines, spots


@dataclass
class Decision:
    command: tuple[float, float, float]
    """The command, held for the controller's ``chunk_steps`` navigation steps (unless ``plan`` is given)."""
    text: str = ""
    latency_s: float = 0.0
    parsed: bool = True
    error: str | None = None
    info: dict = field(default_factory=dict)
    plan: list | None = None
    """One command per navigation step, for models whose actions take varying time (e.g. "move forward 0.6 m",
    then "turn left 20 degrees"); the robot is asked again when the plan has run out."""


class Controller:
    name = "controller"
    chunk_steps = 2
    needs_depth = False
    tracks: tuple[str, ...] = TRACKS

    def reset(self, i: int):
        pass

    def act(self, i: int, obs: Observation) -> Decision:
        raise NotImplementedError

    def describe(self) -> dict:
        return {"name": self.name, "chunk_s": round(self.chunk_steps * STEP_S, 3)}


class Idle(Controller):
    """Stands still: the contacts it suffers are those a robot cannot avoid by stopping."""

    name = "idle"

    def act(self, i, obs):
        return Decision((0.0, 0.0, 0.0))


class Forward(Controller):
    """Walks straight ahead at full speed, blind."""

    name = "forward"

    def act(self, i, obs):
        return Decision((1.0, 0.0, 0.0))


class GoalSeeker(Controller):
    """Walks and turns straight at the goal, blind to people and obstacles (goal track)."""

    name = "goal_seeker"
    tracks = ("goal",)

    def act(self, i, obs):
        bearing = math.atan2(obs.goal[1], obs.goal[0])  # to the left
        return Decision((1.0 if abs(bearing) < 0.5 else 0.3, 0.0, max(-1.0, min(1.0, 2.0 * bearing))))


def jpeg_url(image, quality: int = 90) -> str:
    buf = io.BytesIO()
    image.convert("RGB").save(buf, format="JPEG", quality=quality)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


class GameScaling(Controller):
    """GameScaling (THUSI-Lab; arXiv 2610.28698): each call returns 200 ms of keys and mouse movement for the current
    frame, given the last ``history`` (frame, action) pairs and a prompt that describes the task as a game; W/S/A/D
    move, Shift walks slowly and the mouse turns (:class:`g1_patrol.gamescaling.CommandMap`). Language track: the
    setup's rules (``prompts/gamescaling_<setup>.txt``); marker track: the marker's rules
    (:data:`g1_patrol.gamescaling.GAME_RULES`). It reads no coordinates, so it has no goal track."""

    name = "gamescaling"
    tracks = ("language", "marker")

    def __init__(self, n: int, setup: str, track: str, server: str, rules_file: str | None = None,
                 game_name: str | None = None, history: int = 5, reasoning: bool = False, temperature: float = 1.0,
                 chunk_steps: int = 2, hfov_deg: float = 90.0):
        from g1_patrol import gamescaling as gs

        if track not in self.tracks:
            raise ValueError(f"GameScaling has no {track} track")
        if rules_file is None:
            rules = gs.GAME_RULES if track == "marker" else open(os.path.join(PROMPTS, f"gamescaling_{setup}.txt")).read()
        else:
            rules = open(rules_file).read()
        name = game_name or ("City Walk" if track == "marker" else setup.capitalize())
        self.prompt = gs.system_prompt(name, rules.strip())
        self.clients = [gs.GameScalingClient(system=self.prompt, base_url=server, history_len=history,
                                             reasoning=reasoning, temperature=temperature,
                                             max_tokens=2048 if reasoning else 256) for _ in range(n)]
        self.chunk_steps = chunk_steps
        self.command_map = gs.CommandMap(hfov_deg=hfov_deg, duration_s=chunk_steps * STEP_S)
        self.settings = {"history": history, "reasoning": reasoning, "temperature": temperature, "game_name": name,
                         "rules_file": rules_file}

    def reset(self, i):
        self.clients[i].reset()

    def act(self, i, obs):
        d = self.clients[i].act(obs.image)
        return Decision(self.command_map(d.action), d.text if (d.error or not d.action.parsed) else "", d.latency_s,
                        d.action.parsed, d.error, {"keys": d.action.keys_text(), "mouse": d.action.mouse[0]})

    def describe(self):
        return {**super().describe(), **self.settings, "prompt": self.prompt}


VLM_ACTIONS = {
    "forward": ((1.0, 0.0, 0.0), "walk straight ahead at 1.0 m/s"),
    "forward slowly": ((0.4, 0.0, 0.0), "walk straight ahead at 0.4 m/s"),
    "veer left": ((0.6, 0.0, 0.6), "walk ahead at 0.6 m/s while turning left at 34 deg/s"),
    "veer right": ((0.6, 0.0, -0.6), "walk ahead at 0.6 m/s while turning right at 34 deg/s"),
    "turn left": ((0.0, 0.0, 1.0), "turn left in place at 57 deg/s"),
    "turn right": ((0.0, 0.0, -1.0), "turn right in place at 57 deg/s"),
    "step left": ((0.0, 0.15, 0.0), "step sideways to the left at 0.15 m/s"),
    "step right": ((0.0, -0.15, 0.0), "step sideways to the right at 0.15 m/s"),
    "back up": ((-0.4, 0.0, 0.0), "walk backwards at 0.4 m/s"),
    "stop": ((0.0, 0.0, 0.0), "stand still"),
}
"""The named actions of :class:`ChatVLM`: velocity command and description."""


class ChatVLM(Controller):
    """A general vision-language model behind an OpenAI-compatible server (vLLM): each call shows the current camera
    image with the task, the robot's last ``history`` actions (and on the goal track, where the goal is) and asks for
    one of :data:`VLM_ACTIONS`, which the robot carries out for ``chunk_steps`` steps. Without ``thinking`` the answer
    is constrained to the action names (structured outputs); with it the model reasons first and the last action name
    in its answer counts."""

    name = "chat_vlm"

    def __init__(self, n: int, setup: str, track: str, server: str, model: str = "vlm", temperature: float = 0.7,
                 top_p: float = 0.8, chunk_steps: int = 5, history: int = 3, thinking: bool = False,
                 timeout: float = 600.0, prompt_file: str | None = None, people_text: bool = False):
        import requests

        self.track, self.server, self.model = track, server.rstrip("/"), model
        self.people_text = self.needs_people = people_text
        instruction = MARKER_INSTRUCTION if track == "marker" else SETUPS[setup].instruction
        chunk = f"{chunk_steps * STEP_S:.1f}"
        actions = "\n".join(f"- {k}: {v[1]}" for k, v in VLM_ACTIONS.items())
        self.prompt_file = prompt_file or os.path.join(PROMPTS, "vlm_system.txt")
        self.prompt = open(self.prompt_file).read().strip().format(instruction=instruction, chunk=chunk, actions=actions)
        if people_text:  # (an analysis variant: an ideal people tracker's output in the prompt)
            self.prompt += ("\n\nThe robot's people tracker lists the people in view, labeled with letters in the image: where they are, which way they walk, and how close they come to the robot if it stands still.".replace(", labeled with letters in the image", ""))
        self.temperature, self.top_p, self.thinking, self.timeout = temperature, top_p, thinking, timeout
        self.chunk_steps, self.history_len = chunk_steps, history
        self.history = [deque(maxlen=max(history, 1)) for _ in range(n)]
        self.sessions = [requests.Session() for _ in range(n)]
        self._pattern = re.compile("|".join(sorted((re.escape(k) for k in VLM_ACTIONS), key=len, reverse=True)))

    def reset(self, i):
        self.history[i].clear()

    def request(self, i, obs) -> dict:
        past = ", ".join(self.history[i]) if (self.history_len and self.history[i]) else "none yet"
        text = f"Your last actions (oldest first): {past}."
        if self.track == "goal":
            text += " " + goal_text(obs.goal)
        if self.people_text:
            lines, _ = people_lines(obs.people or [])
            text += " People in view: " + ("; ".join(lines) if lines else "none") + "."
        text += " Current camera image:"
        body = {"model": self.model, "temperature": self.temperature, "top_p": self.top_p,
                "max_tokens": 4096 if self.thinking else 8,
                "messages": [{"role": "system", "content": self.prompt},
                             {"role": "user", "content": [{"type": "text", "text": text},
                                                          {"type": "image_url", "image_url": {"url": jpeg_url(obs.image)}}]}],
                "chat_template_kwargs": {"enable_thinking": self.thinking}}
        if not self.thinking:
            body["structured_outputs"] = {"choice": list(VLM_ACTIONS)}
        return body

    def act(self, i, obs):
        t0 = time.perf_counter()
        text, error = "", None
        try:
            reply = post_json(self.sessions[i], f"{self.server}/chat/completions", self.request(i, obs), self.timeout)
            text = reply["choices"][0]["message"].get("content") or ""
        except Exception as exc:  # noqa: BLE001 -- a failed request is a stop for this step
            error = str(exc)[:300]
        answer = text.rpartition("</think>")[2]
        found = self._pattern.findall(answer.lower())
        name = found[-1] if found else None
        self.history[i].append(name or "stop")
        command = VLM_ACTIONS[name][0] if name else (0.0, 0.0, 0.0)
        return Decision(command, text if (self.thinking or not name) else "", time.perf_counter() - t0, name is not None,
                        error, {"action": name})

    def describe(self):
        return {**super().describe(), "model": self.model, "temperature": self.temperature, "top_p": self.top_p,
                "history": self.history_len, "thinking": self.thinking, "people_text": self.people_text,
                "prompt_file": os.path.basename(self.prompt_file),
                "prompt": self.prompt}


class VLMNav(Controller):
    """A general vision-language model with navigability prompting (VLMnav; Goetting et al., 2024): the robot's depth
    image gives how far the way is clear along ``angles`` (a corridor of the robot's width, structures and people taller
    than a curb); the clear directions are drawn on the camera image as numbered arrows, listed in the text with their
    clear distance, and the model chooses one (structured outputs) or 0 to stop. The robot turns towards it while
    walking for ``plan_s`` seconds, at a speed that stops it short of the first obstacle, then asks again."""

    name = "vlmnav"
    needs_depth = True
    TURN_RATE = 1.0
    """Yaw rate (rad/s) of the turn-in-place moves (analysis variant ``turn_moves``)."""
    dump_dir: str | None = None
    """Where to save the annotated image and text of each decision of the first ``dump_robots`` robots (figures)."""
    dump_robots = 0
    dump_envs: frozenset = frozenset()
    """... and of these robots (films of single episodes)."""
    dump_people: dict | None = None
    """Set by run.py when dumping: per robot, everyone within 8 m (m forward, m left, m/s forward, m/s left)."""
    ARM_REACH = 0.35
    """Distance (m) from the robot's center that its swinging arms sweep: a turn in place needs this much room."""

    def __init__(self, n: int, setup: str, track: str, server: str, model: str = "vlm", temperature: float = 0.7,
                 top_p: float = 0.8, angles=(-40, -30, -20, -10, 0, 10, 20, 30, 40), max_draw: float = 3.0,
                 min_free: float = 0.8, plan_s: float = 1.0, max_speed: float = 0.8, history: int = 3,
                 hfov_deg: float = 90.0, cam_height: float = 1.2, cam_pitch_deg: float = 12.0, half_width: float = 0.28,
                 numbering: str = "center_out", prev_frames: int = 0, timeout: float = 600.0,
                 prompt_file: str | None = None, thinking: bool = False, evasive: bool = False,
                 people_text: bool = False, motion_arrows: float = 0.0, safe_evasive: bool = False,
                 roadway_arrows: bool = False, lidar_arrows: bool = False, people360: bool = False,
                 turn_moves: bool = False, link_arrows: bool = False, anticipation_gap: float = 0.6,
                 full_stops: bool = False):
        import requests

        self.track, self.server, self.model = track, server.rstrip("/"), model
        self.full_stops = full_stops  # (a stop lasts plan_s, not half of it: every action ends on the same clock)
        self.people_text, self.motion_arrows, self.people360 = people_text, motion_arrows, people360
        self.needs_people = people_text or motion_arrows > 0 or people360
        self.safe_evasive = self.needs_scan = safe_evasive and evasive
        self.roadway_arrows = self.needs_roadway = roadway_arrows
        self.lidar_arrows, self.turn_moves = lidar_arrows, turn_moves
        self.link_arrows = self.needs_links = link_arrows
        self.anticipation_gap = anticipation_gap
        self.needs_lidar = lidar_arrows or turn_moves
        instruction = MARKER_INSTRUCTION if track == "marker" else SETUPS[setup].instruction
        self.prompt_file = prompt_file or os.path.join(PROMPTS, "vlmnav_system.txt")
        self.prompt = open(self.prompt_file).read().strip().format(
            instruction=instruction, plan=f"{plan_s:.1f}", max_draw=f"{max_draw:g}")
        self.thinking, self.evasive = thinking, evasive
        if evasive:  # (an analysis variant: the evasive moves of the specialist)
            self.prompt += (f"\n\nBesides the arrows you can answer L to step sideways to the left or R to step sideways to "
                            f"the right (0.15 m/s for {plan_s:.1f} s), or B to step back (0.4 m/s for {plan_s:.1f} s), for "
                            f"example to make room for a person walking towards the robot.")
        if turn_moves:  # (an analysis variant: turning in place, e.g. to face a way around an obstacle)
            self.prompt += (f"\n\nYou can also answer Q to turn left or E to turn right in place (about "
                            f"{math.degrees(self.TURN_RATE * plan_s):.0f} degrees in {plan_s:.1f} s), for example to face "
                            f"a way around an obstacle when no arrow leads on.")
        if people_text:  # (an analysis variant: an ideal people tracker's output in the prompt)
            self.prompt += ("\n\nThe robot's people tracker lists the people in view, labeled with letters in the image: where they are, which way they walk, and how close they come to the robot if it stands still.")
        if people360:  # (an analysis variant: a people tracker on the 360 degree lidar)
            self.prompt += ("\n\nThe robot's 360 degree lidar also follows the people beside and behind it: the arrows and "
                            "moves leave out the ways they will walk into, and a warning tells when a person will walk "
                            "into the robot if it stays where it is.")
        if thinking:
            self.prompt += "\n\nThink briefly about each person in view, then give your answer on the last line."
        if prev_frames:  # (an analysis variant: motion from the image of the previous decision)
            self.prompt += ("\n\nYou also see the camera image of the robot's previous decision, without arrows, so that you "
                            "can tell how people are moving.")
        self.prev_frames = prev_frames
        self.frames = [deque(maxlen=max(prev_frames, 1)) for _ in range(n)]
        self.temperature, self.top_p, self.timeout = temperature, top_p, timeout
        self.angles = [math.radians(a) for a in angles]
        self.max_draw, self.min_free, self.plan_s, self.max_speed = max_draw, min_free, plan_s, max_speed
        self.hfov, self.cam_height, self.pitch = math.radians(hfov_deg), cam_height, math.radians(cam_pitch_deg)
        self.half_width, self.history_len, self.numbering = half_width, history, numbering
        self.history = [deque(maxlen=max(history, 1)) for _ in range(n)]
        self.sessions = [requests.Session() for _ in range(n)]

    def reset(self, i):
        self.history[i].clear()
        self.frames[i].clear()

    def _level(self, xc, yc, z, camera):
        """Optical-frame points to (forward, left, height above the ground): with the robot's camera pose, else with the
        mount's nominal height and pitch."""
        if camera is not None:
            rot, cam_height = camera
            p = np.tensordot(np.asarray(rot), np.stack([xc, yc, z]), axes=1)
            return p[0], p[1], cam_height + p[2]
        fwd = z * math.cos(self.pitch) - yc * math.sin(self.pitch)
        return fwd, -xc, self.cam_height - (z * math.sin(self.pitch) + yc * math.cos(self.pitch))

    def free_distances(self, depth: np.ndarray, max_range: float = 5.0, camera=None,
                       extra: np.ndarray | None = None) -> tuple[list[float], list[float | None]]:
        """How far (m) the way is clear along each of ``angles`` from the depth image (distance to the image plane), and
        where each direction steps down a curb (ground 8 cm or more below the robot's), if it does. ``extra``: more
        obstacle points (m forward, m left), e.g. where tracked people will be."""
        h, w = depth.shape
        f = (w / 2) / math.tan(self.hfov / 2)
        v, u = np.mgrid[0:h:3, 0:w:3]
        z = depth[::3, ::3]
        xc, yc = (u - w / 2) * z / f, (v - h / 2) * z / f
        fwd, left, height = self._level(xc, yc, z, camera)
        keep = (height > 0.2) & (height < 1.9) & (z > 0.05) & (z < 30.0)
        pts = np.stack([fwd[keep], left[keep]], axis=1)  # (forward, left) of obstacle points
        if extra is not None and len(extra):
            pts = np.concatenate([pts, extra], axis=0)
        low = (height < -0.08) & (height > -0.5) & (z < 30.0)
        low_pts = np.stack([fwd[low], left[low]], axis=1)  # ground below the robot's: a curb's drop to the roadway
        out, drops = [], []
        for a in self.angles:
            axis, side = np.array([math.cos(a), math.sin(a)]), np.array([-math.sin(a), math.cos(a)])
            along, lateral = pts @ axis, pts @ side
            sel = (along > 0) & (np.abs(lateral) < self.half_width)
            out.append(float(min(max_range, along[sel].min() - 0.2)) if sel.any() else max_range)
            along, lateral = low_pts @ axis, low_pts @ side
            sel = (along > 0) & (np.abs(lateral) < self.half_width)
            drops.append(float(along[sel].min()) if sel.any() else None)
        return out, drops

    def lidar_free(self, free: list[float], lidar: list[float]) -> list[float]:
        """The clear distances shortened by the structures a 360 degree lidar sees in each direction's corridor (each
        sector's nearest return at the sector's center), also beside and below the camera's view; the way ends 0.2 m
        before the first, as for the depth image."""
        r = np.asarray(lidar, dtype=np.float32)
        b = np.radians(-180.0 + (np.arange(len(r)) + 0.5) * 360.0 / len(r))
        out = []
        for a, d in zip(self.angles, free):
            along, lateral = r * np.cos(b - a), r * np.sin(b - a)
            sel = (along > 0) & (np.abs(lateral) < self.half_width)
            out.append(min(d, max(float(along[sel].min()) - 0.2, 0.0)) if sel.any() else d)
        return out

    def person_conflict(self, cmd, people: list, gap: float | None = None, dt: float = 0.1) -> float | None:
        """When (s) the robot, carrying out ``cmd`` (m/s forward, m/s left) for ``plan_s`` seconds and then standing,
        first comes within ``gap`` of a tracked person walking on, within ``motion_arrows`` seconds (2 s if unset);
        None if it does not."""
        gap = self.anticipation_gap if gap is None else gap
        ts = np.arange(dt, (self.motion_arrows or 2.0) + 1e-6, dt)
        pp = np.array([[f, l] for f, l, _, _ in people])[None]  # (1, P, 2)
        vp = np.array([[vf, vl] for _, _, vf, vl in people])[None]
        robot = np.minimum(ts, self.plan_s)[:, None] * np.array(cmd[:2], dtype=float)[None]  # (T, 2)
        near = np.flatnonzero(np.linalg.norm(pp + vp * ts[:, None, None] - robot[:, None, :], axis=-1).min(axis=1) < gap)
        return float(ts[near[0]]) if len(near) else None

    def motion_free(self, free: list[float], people: list, gap: float | None = None, dt: float = 0.1) -> list[float]:
        """The clear distances shortened where tracked people will be: along each direction, the robot walking at the
        speed its plan would use and each person walking on with their velocity, over ``motion_arrows`` seconds; the
        way ends 0.2 m before the first moment the two come within ``gap``."""
        out = []
        gap = self.anticipation_gap if gap is None else gap
        ts = np.arange(dt, self.motion_arrows + 1e-6, dt)
        pp = np.array([[f, l] for f, l, _, _ in people])[None]  # (1, P, 2)
        vp = np.array([[vf, vl] for _, _, vf, vl in people])[None]
        where = pp + vp * ts[:, None, None]  # (T, P, 2)
        for a, d in zip(self.angles, free):
            period = self.plan_s + getattr(self, "latency_s", 0.0)  # (a late decision: the command lasts longer)
            v = float(np.clip((d - 0.3) / period, 0.0, self.max_speed))
            robot = (v * ts)[:, None] * np.array([math.cos(a), math.sin(a)])  # (T, 2)
            near = np.linalg.norm(where - robot[:, None, :], axis=-1).min(axis=1) < gap  # (T,)
            out.append(d if not near.any() else min(d, max(v * ts[int(np.argmax(near))] - 0.2, 0.0)))
        return out

    def _pixel(self, forward: float, left: float, w: int, h: int, camera=None) -> tuple[float, float]:
        """Image position of a ground point (m forward, m left of the robot)."""
        f = (w / 2) / math.tan(self.hfov / 2)
        if camera is not None:
            rot, cam_height = camera
            xc, yc, zc = np.asarray(rot).T @ np.array([forward, left, -cam_height])
            return w / 2 + f * xc / zc, h / 2 + f * yc / zc
        zc = forward * math.cos(self.pitch) + self.cam_height * math.sin(self.pitch)
        yc = -forward * math.sin(self.pitch) + self.cam_height * math.cos(self.pitch)
        return w / 2 + f * (-left) / zc, h / 2 + f * yc / zc

    def annotate(self, image, free: list[float], camera=None):
        """The image with numbered arrows for the clear directions, and {number: index into ``angles``}."""
        from PIL import ImageDraw, ImageFont

        try:
            font = ImageFont.load_default(size=17)
        except TypeError:  # (Pillow < 10.1)
            font = ImageFont.load_default()
        image = image.copy()
        draw = ImageDraw.Draw(image)
        w, h = image.size
        options, number = {}, 1
        order = list(range(len(self.angles)))
        if self.numbering == "center_out":  # 1: straight ahead, then 10 deg left, 10 deg right, ...
            order.sort(key=lambda k: (abs(self.angles[k]), -self.angles[k]))
        for k in order:
            a, d = self.angles[k], free[k]
            if d < self.min_free:
                continue
            r = max(min(d, self.max_draw), 2.0)  # (the nearest ground in view is ~1.4 m away; the text gives the distance)
            tip = self._pixel(r * math.cos(a), r * math.sin(a), w, h, camera)
            base = self._pixel(1.0 * math.cos(a), 1.0 * math.sin(a), w, h, camera)
            draw.line([base, tip], fill=(255, 40, 40), width=4)
            draw.ellipse([tip[0] - 13, tip[1] - 13, tip[0] + 13, tip[1] + 13], fill=(255, 255, 255), outline=(255, 40, 40),
                         width=3)
            draw.text(tip, str(number), fill=(0, 0, 0), font=font, anchor="mm")
            options[number] = k
            number += 1
        return image, options

    def _plan(self, k: int | None, free: list[float]) -> list:
        """One command per navigation step: towards ``angles[k]`` for ``plan_s`` seconds, turning on the way, at a speed
        that stops short of the first obstacle; ``None``: stand for half as long (``full_stops``: as long)."""
        steps = max(1, round(self.plan_s / STEP_S))
        if k is None:
            return [(0.0, 0.0, 0.0)] * (steps if self.full_stops else max(1, steps // 2))
        a, d = self.angles[k], free[k]
        period = self.plan_s + getattr(self, "latency_s", 0.0)  # (known latency: stop short over the longer hold)
        speed = float(np.clip((d - 0.3) / period, 0.0, self.max_speed))
        turn_steps = min(steps, math.ceil(abs(a) / 1.0 / STEP_S))
        return [(speed, 0.0, math.copysign(1.0, a) if a else 0.0)] * turn_steps + [(speed, 0.0, 0.0)] * (steps - turn_steps)

    def clear_ways(self, obs) -> tuple[list[float], list[float | None]]:
        """How far the way is clear along each direction (from the depth image, shortened as the analysis variants
        configured say) and where each steps down a curb."""
        extra = None
        if self.link_arrows and obs.links:  # (analysis variant: the gap between linked people as an obstacle)
            extra = np.concatenate([np.linspace(a, b, max(2, int(np.hypot(b[0] - a[0], b[1] - a[1]) / 0.1) + 1))
                                    for a, b in obs.links])
        free, drops = self.free_distances(np.asarray(obs.depth, dtype=np.float32), camera=obs.camera, extra=extra)
        self._depth_free = list(free)  # (VLMnav's own arrows, before the analysis variants shorten them; for figures)
        if self.motion_arrows > 0 and obs.people:  # (analysis variant: arrows that account for how people move)
            free = self.motion_free(free, obs.people)
        if self.lidar_arrows and obs.lidar:  # (analysis variant: arrows that end before structures the lidar sees)
            free = self.lidar_free(free, obs.lidar)
        if self.roadway_arrows and obs.roadway:  # (analysis variant: arrows that end before the roadway)
            free = [min(f, max(r - 0.3, 0.0)) for f, r in zip(free, obs.roadway[:len(self.angles)])]
        return free, drops

    def act(self, i, obs):
        t0 = time.perf_counter()
        free, drops = self.clear_ways(obs)
        image, options = self.annotate(obs.image, free, obs.camera)
        listing = "; ".join(f"{m}: {abs(math.degrees(self.angles[k])):.0f} deg "
                            f"{'left' if self.angles[k] > 0 else 'right' if self.angles[k] < 0 else 'ahead'}, clear for "
                            f"{free[k]:.1f} m" + (f", steps down a curb at {drops[k]:.1f} m"
                                                  if drops[k] is not None and drops[k] < free[k] else "")
                            for m, k in options.items()) or "none (the way is blocked)"
        past = ", ".join(self.history[i]) if (self.history_len and self.history[i]) else "none yet"
        text = f"Your last choices (oldest first): {past}. Arrows: {listing}."
        if self.track == "goal":
            text += " " + goal_text(obs.goal)
        if self.people_text:
            lines, spots = people_lines(obs.people or [])
            text += " People in view: " + ("; ".join(lines) if lines else "none") + "."
            if spots:
                from PIL import ImageDraw, ImageFont

                try:
                    font = ImageFont.load_default(size=17)
                except TypeError:
                    font = ImageFont.load_default()
                draw = ImageDraw.Draw(image)
                w, h = image.size
                for k, (f, l) in enumerate(spots):
                    x, y = self._pixel(f, l, w, h, obs.camera)
                    if 0 <= x < w and 0 <= y < h:
                        draw.rectangle([x - 11, y - 11, x + 11, y + 11], fill=(255, 220, 0), outline=(0, 0, 0))
                        draw.text((x, y), chr(65 + k), fill=(0, 0, 0), font=font, anchor="mm")
        content = []
        for t_prev, prev in (self.frames[i] if self.prev_frames else ()):
            content += [{"type": "text", "text": f"{text} Camera image {obs.t - t_prev:.1f} s ago:" if not content
                         else f"Camera image {obs.t - t_prev:.1f} s ago:"},
                        {"type": "image_url", "image_url": {"url": jpeg_url(prev)}}]
        content += [{"type": "text", "text": "Current camera image:" if content else text + " Current camera image:"},
                    {"type": "image_url", "image_url": {"url": jpeg_url(image)}}]
        if self.prev_frames:
            self.frames[i].append((obs.t, obs.image))
        moves = {"L": (0.0, 0.15, 0.0), "R": (0.0, -0.15, 0.0), "B": (-0.4, 0.0, 0.0)} if self.evasive else {}
        side = {"L": "left", "R": "right", "B": "back"}
        room = None
        if self.safe_evasive and obs.scan:  # (only the moves the lidar finds clear)
            room = dict(obs.scan)
            if self.roadway_arrows and obs.roadway:  # (and, with the map, that keep off the roadway)
                for j, k in enumerate(("left", "right", "back")):
                    room[k] = min(room[k], obs.roadway[len(self.angles) + j] - 0.05)
            need = {"L": 0.45, "R": 0.45, "B": 0.65}
            moves = {m: c for m, c in moves.items() if room[side[m]] >= need[m]}
        warning = ""
        if self.people360 and obs.people:  # (and that nobody the 360 degree tracker follows walks into)
            moves = {m: c for m, c in moves.items() if self.person_conflict(c, obs.people) is None}
            hit = self.person_conflict((0.0, 0.0, 0.0), obs.people)
            if hit is not None:
                warning = f" Warning: a person will walk into the robot in {hit:.1f} s if it stays where it is."
        if self.turn_moves and not (obs.lidar and min(obs.lidar) < self.ARM_REACH):  # (turning in place, with room)
            moves.update({"Q": (0.0, 0.0, self.TURN_RATE), "E": (0.0, 0.0, -self.TURN_RATE)})
        if (room is not None or self.people360) and content[-2].get("type") == "text":
            names = {"L": "step left", "R": "step right", "B": "step back", "Q": "turn left in place",
                     "E": "turn right in place"}
            listing = "; ".join(f"{m}: {names[m]}" + (f" (clear for {room[side[m]]:.1f} m)"
                                                       if room is not None and m in side else "")
                                for m in moves) or "none (blocked around the robot)"
            content[-2]["text"] = content[-2]["text"].replace(
                " Current camera image:", (f" Moves: {listing}." if self.evasive else "") + warning + " Current camera image:")
        valid = ["0", *map(str, options), *moves]
        if self.dump_dir and (i < self.dump_robots or i in self.dump_envs):  # (the model's view and text, for figures)
            stem = os.path.join(self.dump_dir, f"r{i}_t{obs.t:05.1f}")
            image.save(stem + ".jpg", quality=92)
            self.annotate(obs.image, self._depth_free, obs.camera)[0].save(stem + "_plain.jpg", quality=92)
            with open(stem + ".json", "w") as fh:
                json.dump({"system": self.prompt, "text": [c["text"] for c in content if c["type"] == "text"],
                           "valid": valid, "free": [round(float(x), 2) for x in free],
                           "people": (self.dump_people or {}).get(i)}, fh, indent=1)
        body = {"model": self.model, "temperature": self.temperature, "top_p": self.top_p,
                "max_tokens": 2048 if self.thinking else 4,
                "messages": [{"role": "system", "content": self.prompt}, {"role": "user", "content": content}],
                "chat_template_kwargs": {"enable_thinking": self.thinking}}
        if not self.thinking:
            body["structured_outputs"] = {"choice": valid}
        reply, error = "", None
        try:
            reply = post_json(self.sessions[i], f"{self.server}/chat/completions", body,
                              self.timeout)["choices"][0]["message"].get("content") or ""
        except Exception as exc:  # noqa: BLE001 -- a failed request is a stop
            error = str(exc)[:300]
        answer = reply.rpartition("</think>")[2].rpartition("<channel|>")[2]
        found = [t for t in re.findall(r"\b(\d+|[LRBQE])\b", answer) if t in valid]
        token = found[-1] if found else "0"
        parsed = bool(found)
        if token in moves:
            plan = [moves[token]] * max(1, round(self.plan_s / STEP_S))
            tag = {"L": "L (step left)", "R": "R (step right)", "B": "B (step back)", "Q": "Q (turn left)",
                   "E": "E (turn right)"}[token]
        else:
            choice = int(token)
            plan = self._plan(options.get(choice), free)
            if choice in options:
                tag = f"{choice} ({math.degrees(self.angles[options[choice]]):+.0f} deg, {free[options[choice]]:.1f} m)"
            else:
                tag = "0 (stop)"
        self.history[i].append(tag.split(" (")[0] if tag != "0 (stop)" else "stop")
        return Decision(plan[0], reply if (self.thinking or not parsed) else "", time.perf_counter() - t0,
                        parsed, error, {"action": tag, "free": [round(x, 2) for x in free],
                                        **({"road": [round(x, 2) for x in obs.roadway]} if self.roadway_arrows and obs.roadway
                                           else {})}, plan)

    def describe(self):
        return {**super().describe(), "model": self.model, "temperature": self.temperature, "top_p": self.top_p,
                "angles_deg": [round(math.degrees(a)) for a in self.angles], "max_draw": self.max_draw,
                "half_width": self.half_width, "numbering": self.numbering, "prev_frames": self.prev_frames,
                "thinking": self.thinking,
                "evasive": self.evasive, "safe_evasive": self.safe_evasive, "roadway_arrows": self.roadway_arrows,
                "lidar_arrows": self.lidar_arrows, "people360": self.people360, "turn_moves": self.turn_moves,
                "link_arrows": self.link_arrows, "anticipation_gap": self.anticipation_gap,
                "people_text": self.people_text,
                "motion_arrows_s": self.motion_arrows,
                "prompt_file": os.path.basename(self.prompt_file),
                "plan_s": self.plan_s, "max_speed": self.max_speed, "history": self.history_len, "prompt": self.prompt}


class VLMNavRule(VLMNav):
    """VLMnav's arrows without a model, as a reference for what the model adds: the robot takes the clear direction (an
    arrow VLMnav would draw) nearest the goal's bearing on the goal track, or nearest straight ahead otherwise (ties:
    the clearer one), and stops when no direction is clear; the same execution as :class:`VLMNav`."""

    name = "vlmnav_rule"
    tracks = ("language", "goal")

    def __init__(self, n: int, setup: str, track: str, **kwargs):
        super().__init__(n, setup, track, server="", **kwargs)

    def act(self, i, obs):
        t0 = time.perf_counter()
        free, _ = self.clear_ways(obs)
        target = math.atan2(obs.goal[1], obs.goal[0]) if self.track == "goal" else 0.0
        clear = [k for k in range(len(self.angles)) if free[k] >= self.min_free]
        k = min(clear, key=lambda k: (abs(self.angles[k] - target), -free[k])) if clear else None
        tag = f"{math.degrees(self.angles[k]):+.0f} deg, {free[k]:.1f} m" if k is not None else "stop"
        plan = self._plan(k, free)
        if k is None and self.turn_moves and not (obs.lidar and min(obs.lidar) < self.ARM_REACH):
            yaw = self.TURN_RATE if target >= 0 else -self.TURN_RATE  # (boxed in: turn towards the goal's side)
            plan = [(0.0, 0.0, yaw)] * max(1, round(self.plan_s / STEP_S))
            tag = "turn left" if yaw > 0 else "turn right"
        return Decision(plan[0], "", time.perf_counter() - t0, True, None,
                        {"action": tag, "free": [round(x, 2) for x in free]}, plan)

    def describe(self):
        return {"name": self.name, "angles_deg": [round(math.degrees(a)) for a in self.angles],
                "min_free": self.min_free, "plan_s": self.plan_s, "max_speed": self.max_speed,
                "half_width": self.half_width, "motion_arrows_s": self.motion_arrows, "people360": self.people360,
                "lidar_arrows": self.lidar_arrows, "turn_moves": self.turn_moves, "link_arrows": self.link_arrows,
                "anticipation_gap": self.anticipation_gap,
                "roadway_arrows": self.roadway_arrows}


class DynamicWindow(VLMNav):
    """A classical reference with the interface's inputs: a dynamic-window planner~(Fox et al., 1997) over forward speed
    and turn rate. Each candidate is rolled out for the horizon of the people term (unicycle model, 0.1 s steps); it is
    admissible if it keeps the corridor's half width from the structures the 360 degree lidar sees and from the roadway
    (or, when the robot is already closer, does not get closer), and the required gap from every tracked person walking
    on at constant velocity (Eq. 2). Among the admissible candidates it maximizes progress towards the goal (straight
    ahead on the language track, or with ``route_heading`` along the heading the robot started with, from odometry)
    plus small rewards for clearance and speed; without one, it takes the candidate whose first conflict with a person
    comes latest. The choice is held for one decision period."""

    name = "dwa"
    tracks = ("language", "goal")
    SPEEDS = (0.0, 0.2, 0.4, 0.6, 0.8)
    TURNS = (-1.0, -0.5, 0.0, 0.5, 1.0)

    def __init__(self, n: int, setup: str, track: str, route_heading: bool = False, **kwargs):
        super().__init__(n, setup, track, server="", **kwargs)
        self.route_heading, self.start_yaw = route_heading, {}

    def obstacle_points(self, obs) -> np.ndarray:
        """Structures (the lidar's 72 sectors) and the roadway (the map along each direction, left, right and back) as
        points in the robot's frame."""
        pts = []
        for s_, d in enumerate(obs.lidar or []):
            if d < 6.0:
                a = math.radians(-180.0 + 2.5 + 5.0 * s_)
                pts.append((d * math.cos(a), d * math.sin(a)))
        for a, d in zip(list(self.angles) + [math.pi / 2, -math.pi / 2, math.pi], obs.roadway or []):
            if d < 6.0:
                pts.append((d * math.cos(a), d * math.sin(a)))
        return np.array(pts) if pts else np.zeros((0, 2))

    def act(self, i, obs):
        t0 = time.perf_counter()
        pts, people = self.obstacle_points(obs), obs.people or []
        ts = np.arange(STEP_S, (self.motion_arrows or 2.0) + 1e-6, STEP_S)
        now = float(np.min(np.linalg.norm(pts, axis=1))) if len(pts) else 9.0
        need = min(self.half_width, now - 0.02)  # (already closer than the corridor: do not get closer)
        route = None
        if self.route_heading and obs.pose is not None:  # (the start heading in the robot's current frame)
            a = self.start_yaw.setdefault(i, obs.pose[2]) - obs.pose[2]
            route = np.array([math.cos(a), math.sin(a)])
        best = None
        for v in self.SPEEDS:
            for w in self.TURNS:
                th = w * ts
                xy = (np.stack([v / w * np.sin(th), v / w * (1 - np.cos(th))], 1) if abs(w) > 1e-6
                      else np.stack([v * ts, np.zeros_like(ts)], 1))
                clear = float(np.min(np.linalg.norm(xy[:, None] - pts[None], axis=-1))) if len(pts) else 9.0
                conflict = math.inf
                for f, l, vf, vl in people:
                    hit = np.flatnonzero(np.hypot(xy[:, 0] - f - vf * ts, xy[:, 1] - l - vl * ts) < self.anticipation_gap)
                    if len(hit):
                        conflict = min(conflict, float(ts[hit[0]]))
                if self.track == "goal" and obs.goal is not None:
                    gx, gy = obs.goal
                    progress = math.hypot(gx, gy) - math.hypot(gx - xy[-1, 0], gy - xy[-1, 1])
                else:
                    progress = float(xy[-1] @ route) if route is not None else float(xy[-1, 0])
                score = progress + 0.3 * min(clear, 1.0) + 0.1 * v
                key = (clear >= need, conflict == math.inf, conflict if conflict < math.inf else 0.0, score)
                if best is None or key > best[0]:
                    best = (key, v, w)
        (static_ok, people_ok, _, _), v, w = best
        plan = [(v, 0.0, w)] * max(1, round(self.plan_s / STEP_S))
        return Decision(plan[0], "", time.perf_counter() - t0, True, None,
                        {"action": f"v {v:.1f} w {w:+.1f}", "admissible": bool(static_ok and people_ok)}, plan)

    def describe(self):
        return {"name": self.name, "speeds": list(self.SPEEDS), "turns": list(self.TURNS), "plan_s": self.plan_s,
                "horizon_s": self.motion_arrows or 2.0, "half_width": self.half_width,
                "anticipation_gap": self.anticipation_gap, "people360": self.people360,
                "lidar_arrows": self.lidar_arrows, "roadway_arrows": self.roadway_arrows,
                "route_heading": self.route_heading}


class Orca(DynamicWindow):
    """A second classical reference with the interface's inputs: optimal reciprocal collision avoidance (ORCA; van den
    Berg et al., 2011). Each tracked person, walking on at constant velocity, adds the half-plane of the robot's
    velocities that keep the required gap between centers over the horizon of the people term, with half of the
    avoidance assigned to the robot (reciprocity); each point of the 360 degree lidar's structures and of the roadway
    adds the half-plane that keeps the corridor's half width from it for 1 s, assigned to the robot alone. Among velocity
    candidates up to the planner's top speed (a 0.05 m/s grid), the robot takes the one closest to its preferred velocity
    (towards the goal at the top speed, or on the language track along the heading it started with) that satisfies every
    half-plane, or, with none, the one whose largest violation is smallest (the linear programs of the RVO2 library,
    solved by search). It turns towards that velocity (1 rad/s at most) and follows its forward part and its sideways
    part up to 0.15 m/s, for one decision period."""

    name = "orca"
    RESPONSIBILITY = 0.5
    OBSTACLE_HORIZON_S = 1.0
    TOP_SPEED = 0.8

    def __init__(self, n: int, setup: str, track: str, **kwargs):
        super().__init__(n, setup, track, route_heading=True, **kwargs)
        self.last = [np.zeros(2) for _ in range(n)]
        g = np.arange(-0.4, self.TOP_SPEED + 1e-9, 0.05)
        vx, vy = np.meshgrid(g, np.arange(-self.TOP_SPEED, self.TOP_SPEED + 1e-9, 0.05), indexing="ij")
        cand = np.stack([vx.ravel(), vy.ravel()], 1)
        self.candidates = cand[np.linalg.norm(cand, axis=1) <= self.TOP_SPEED + 1e-9]

    def reset(self, i):
        super().reset(i)
        self.last[i] = np.zeros(2)
        self.start_yaw.pop(i, None)

    @staticmethod
    def orca_line(rel_pos, rel_vel, radius, horizon, responsibility, v_robot, step_s):
        """RVO2's half-plane for one neighbour: (point, unit direction); admissible velocities v satisfy
        det(direction, point - v) <= 0."""
        dist_sq, r_sq = float(rel_pos @ rel_pos), radius * radius
        inv_h = 1.0 / horizon
        if dist_sq > r_sq:
            w = rel_vel - inv_h * rel_pos
            w_len_sq = float(w @ w)
            dot1 = float(w @ rel_pos)
            if dot1 < 0.0 and dot1 * dot1 > r_sq * w_len_sq:  # (the cut-off circle)
                w_len = math.sqrt(w_len_sq)
                unit_w = w / w_len
                direction = np.array([unit_w[1], -unit_w[0]])
                u = (radius * inv_h - w_len) * unit_w
            else:  # (a leg of the cone)
                leg = math.sqrt(dist_sq - r_sq)
                if rel_pos[0] * w[1] - rel_pos[1] * w[0] > 0.0:
                    direction = np.array([rel_pos[0] * leg - rel_pos[1] * radius,
                                          rel_pos[0] * radius + rel_pos[1] * leg]) / dist_sq
                else:
                    direction = -np.array([rel_pos[0] * leg + rel_pos[1] * radius,
                                           -rel_pos[0] * radius + rel_pos[1] * leg]) / dist_sq
                u = float(rel_vel @ direction) * direction - rel_vel
        else:  # (already closer than the radius: leave within one step)
            w = rel_vel - rel_pos / step_s
            w_len = max(math.sqrt(float(w @ w)), 1e-9)
            unit_w = w / w_len
            direction = np.array([unit_w[1], -unit_w[0]])
            u = (radius / step_s - w_len) * unit_w
        return v_robot + responsibility * u, direction

    def act(self, i, obs):
        t0 = time.perf_counter()
        pts, people = self.obstacle_points(obs), obs.people or []
        horizon = self.motion_arrows or 2.0
        v_robot = self.last[i]
        lines = []
        for f, l, vf, vl in people:
            lines.append(self.orca_line(np.array([f, l]), v_robot - np.array([vf, vl]), self.anticipation_gap, horizon,
                                        self.RESPONSIBILITY, v_robot, self.plan_s))
        for p in pts:
            lines.append(self.orca_line(np.asarray(p, dtype=float), v_robot.copy(), self.half_width,
                                        self.OBSTACLE_HORIZON_S, 1.0, v_robot, self.plan_s))
        if self.track == "goal" and obs.goal is not None:
            goal = np.asarray(obs.goal, dtype=float)
            dist = float(np.linalg.norm(goal))
            pref = goal / max(dist, 1e-6) * min(self.TOP_SPEED, dist)
        else:  # (along the heading the robot started with, in its current frame)
            a = self.start_yaw.setdefault(i, obs.pose[2]) - obs.pose[2] if obs.pose is not None else 0.0
            pref = self.TOP_SPEED * np.array([math.cos(a), math.sin(a)])
        cand = self.candidates
        if lines:
            points = np.stack([p for p, _ in lines])  # (L, 2)
            dirs = np.stack([d for _, d in lines])
            rel = points[None] - cand[:, None]  # (C, L, 2)
            viol = dirs[None, :, 0] * rel[..., 1] - dirs[None, :, 1] * rel[..., 0]  # det(direction, point - v)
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
        return Decision(plan[0], "", time.perf_counter() - t0, True, None,
                        {"action": f"v {vx:+.2f} {vy:+.2f}", "admissible": bool(ok.any()), "constraints": len(lines)},
                        plan)

    def describe(self):
        return {"name": self.name, "responsibility": self.RESPONSIBILITY, "horizon_s": self.motion_arrows or 2.0,
                "obstacle_horizon_s": self.OBSTACLE_HORIZON_S, "top_speed": self.TOP_SPEED, "plan_s": self.plan_s,
                "half_width": self.half_width, "anticipation_gap": self.anticipation_gap, "people360": self.people360,
                "lidar_arrows": self.lidar_arrows, "roadway_arrows": self.roadway_arrows, "grid_m_s": 0.05}


EGOACTOR_SYSTEM = ("You are a Vision Language Model specialized in processing the first person view images of embodied "
                   "robots.\n    Your task is to analyze the provided image and respond to queries with answers. Focus on "
                   "the spatial relations in the image and make the right decisions.")
EGOACTOR_QUERY = ("Given the following instruction, a series of sampled historical observation and recent observation "
                  "image frames, predict a usable action sequence that you should perform next.\n\nOutput format: "
                  "'Turn [direction] [degrees] degrees; Look [direction] [degrees] degrees; Move [direction] [distance] "
                  "meters; [direction] sidewalk [distance] meters; [manipulation action text]; [interaction action text]; "
                  "Stop and no action'.\n\nYour task is: ")


def egoactor_plan(text: str, forward_speed: float = 0.6, backward_speed: float = 0.4, yaw_rate: float = 0.8,
                  side_speed: float = 0.15, max_steps: int | None = None) -> tuple[list, list]:
    """EgoActor's reply as one command per navigation step, parsed as the reference client does (``parse_action`` in
    github.com/BAAI-Agents/RoboNoid, ``papers/EgoActor/utils.py``): sidesteps ("Left sidewalk 0.2 meters"; at most 0.3 m,
    none under 0.05 m) first, then turns (over 5 degrees) and forward or backward moves ("Move forward 0.5 meters") in
    the order of the reply, each at a fixed speed for as long as its size needs; the whole reply is executed before the
    model is asked again. "Look", manipulation and interaction primitives are skipped, and a reply without a movement
    (or "Stop") stands still for 0.5 s. Returns the plan and the primitives executed."""
    sides, others = [], []
    pattern = (r"(left|right) side ?walk (\d+(?:\.\d+)?)|turn (left|right) (\d+(?:\.\d+)?)|"
               r"(?:move|go) (forward|backward) (\d+(?:\.\d+)?)")
    for m in re.finditer(pattern, text.lower()):
        if m.group(1):
            if float(m.group(2)) >= 0.05:
                sides.append(("side", m.group(1), min(float(m.group(2)), 0.3)))
        elif m.group(3):
            if float(m.group(4)) > 5.0:
                others.append(("turn", m.group(3), min(float(m.group(4)), 180.0)))
        else:
            others.append(("move", m.group(5), min(float(m.group(6)), 3.0)))
    plan = []
    for kind, direction, size in sides + others:
        if kind == "side":
            n, cmd = size / side_speed, (0.0, side_speed if direction == "left" else -side_speed, 0.0)
        elif kind == "turn":
            n, cmd = math.radians(size) / yaw_rate, (0.0, 0.0, yaw_rate if direction == "left" else -yaw_rate)
        else:
            speed = forward_speed if direction == "forward" else backward_speed
            n, cmd = size / speed, (speed if direction == "forward" else -speed, 0.0, 0.0)
        plan += [cmd] * max(1, round(n / STEP_S))
    found = [f"{kind} {direction} {size:g}" for kind, direction, size in sides + others]
    if not plan:
        plan = [(0.0, 0.0, 0.0)] * 5
    return (plan if max_steps is None else plan[:max_steps]), found


class EgoActor(Controller):
    """EgoActor (BAAI; Bai et al., arXiv 2602.04515), Qwen3-VL fine-tuned to drive a Unitree G1 through its walking
    controller from a head camera: given the task, up to 10 frames sampled from the episode so far (half resolution)
    and its last three (frame, action) pairs, it returns primitives ("Turn left 20 degrees", "Move forward 0.5
    meters", "Left sidewalk 0.2 meters" for a sidestep, "Stop and no action"), executed in turn
    (:func:`egoactor_plan`); the robot is asked again when they are done. The request follows the reference client
    (github.com/BAAI-Agents/RoboNoid, ``papers/EgoActor``: system prompt, query, temperature 0.2). On the goal track
    the task also says where the goal is."""

    name = "egoactor"

    def __init__(self, n: int, setup: str, track: str, server: str, model: str = "vlm", temperature: float = 0.2,
                 history: int = 10, recent: int = 3, timeout: float = 600.0):
        import requests

        self.track, self.server, self.model, self.temperature = track, server.rstrip("/"), model, temperature
        self.instruction = MARKER_INSTRUCTION if track == "marker" else SETUPS[setup].instruction
        self.history_len, self.recent_len, self.timeout = history, recent, timeout
        self.frames = [[] for _ in range(n)]  # (half-resolution) frames of the episode's decisions, as data URLs
        self.recent = [deque(maxlen=recent) for _ in range(n)]  # (frame url, action text)
        self.sessions = [requests.Session() for _ in range(n)]

    def reset(self, i):
        self.frames[i].clear()
        self.recent[i].clear()

    @staticmethod
    def _sample(items, k):
        if k <= 0:
            return []
        if k >= len(items):
            return list(items)
        step = len(items) / k
        return [items[int(round(j * step))] for j in range(k) if int(round(j * step)) < len(items)]

    def request(self, i, obs, current: str) -> dict:
        task = self.instruction + (" " + goal_text(obs.goal) if self.track == "goal" else "")
        recent = list(self.recent[i]) + [(current, None)]
        content = [{"type": "text", "text": EGOACTOR_QUERY + task + "\n"},
                   {"type": "text", "text": "\nSampled Historical Observations:\n"}]
        content += [{"type": "image_url", "image_url": {"url": u}} for u in self._sample(self.frames[i], self.history_len)]
        content += [{"type": "text", "text": "\nRecent Observations:\n"}]
        messages = [{"role": "system", "content": [{"type": "text", "text": EGOACTOR_SYSTEM}]}]
        for j, (url, action) in enumerate(recent):
            turn = [{"type": "image_url", "image_url": {"url": url}}, {"type": "text", "text": "Next action: "}]
            messages.append({"role": "user", "content": (content + turn) if j == 0 else turn})
            if action is not None:
                messages.append({"role": "assistant", "content": [{"type": "text", "text": action}]})
        return {"model": self.model, "messages": messages, "temperature": self.temperature, "max_tokens": 200}

    def act(self, i, obs):
        t0 = time.perf_counter()
        current = jpeg_url(obs.image)
        body = self.request(i, obs, current)
        text, error = "", None
        try:
            reply = post_json(self.sessions[i], f"{self.server}/chat/completions", body, self.timeout)
            text = reply["choices"][0]["message"].get("content") or ""
        except Exception as exc:  # noqa: BLE001 -- a failed request stands still for this step
            error = str(exc)[:300]
        plan, found = egoactor_plan(text)
        w, h = obs.image.size
        self.frames[i].append(jpeg_url(obs.image.resize((w // 2, h // 2))))
        self.recent[i].append((current, text.strip() or "Stop and no action"))
        parsed = bool(found) or "stop" in text.lower()
        mean = [round(sum(c[k] for c in plan) / len(plan), 3) for k in range(3)]  # (the logged command is the first)
        return Decision(plan[0], text, time.perf_counter() - t0, parsed, error,
                        {"action": "; ".join(found) or text[:40], "plan_s": round(len(plan) * STEP_S, 1),
                         "plan_mean": mean}, plan)

    def describe(self):
        return {**super().describe(), "model": self.model, "temperature": self.temperature, "history": self.history_len,
                "recent": self.recent_len, "system": EGOACTOR_SYSTEM, "query": EGOACTOR_QUERY}


INTERNVLA_PROMPT = ("You are an autonomous navigation assistant. Your task is to <instruction>. Where should you go next "
                    "to stay on track? Please output the next waypoint's coordinates in the image. Please output STOP "
                    "when you have successfully completed the task.")
INTERNVLA_CONJUNCTIONS = ("you can see ", "in front of you is ", "there is ", "you can spot ", "you are toward the ",
                          "ahead of you is ", "in your sight is ")
INTERNVLA_ACTIONS = {"STOP": 0, "↑": 1, "←": 2, "→": 3, "↓": 5}


def _content(text: str, images: list) -> list:
    """A user message's content as the reference builds it: the text split at ``<image>`` (``split_and_clean``: newlines
    removed, parts stripped, empty parts dropped) with the images in order."""
    out, k = [], 0
    for part in re.split(r"(<image>)", text):
        if part == "<image>":
            out.append({"type": "image_url", "image_url": {"url": images[k]}})
            k += 1
        elif part.replace("\n", "").strip():
            out.append({"type": "text", "text": part.replace("\n", "").strip()})
    return out


def png_url(image) -> str:
    buf = io.BytesIO()
    image.convert("RGB").save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


class InternVLAN1(Controller):
    """InternVLA-N1's System 2 (``InternRobotics/InternVLA-N1-System2``, a Qwen2.5-VL-7B trained for instruction
    following; Wei et al., 2025), run as the reference implementation does (github.com/InternRobotics/InternNav): the
    system-2 loop of its Habitat evaluator (``_run_eval_system2``) with the prompt and look-down handling of its
    real-robot agent (``internvla_n1_agent_realworld.py`` and ``scripts/realworld/http_internvla_server.py``, whose
    camera cannot pitch either). Every discrete step adds the frame, resized to 384 x 384, to the history; when no
    actions or waypoint are pending, the model gets the instruction, up to 8 history frames spread over the episode and
    the current frame (greedy decoding) and answers with actions (↑ forward 0.25 m, ← / → turn 15 degrees, STOP),
    executed one per step, or with "↓" (look down), upon which it is asked again at once with the same frame at full
    size and answers with a waypoint in the image (u, v). The robot walks to the waypoint (depth back-projection) in at
    most 8 such steps (straight-line follower, goal radius 0.25 m; it turns once when already there). STOP stands for
    0.5 s and asks again: the benchmark's episodes end at the goal line, not at a stop."""

    name = "internvla_n1"
    needs_depth = True
    tracks = ("language", "goal")
    MAX_STEPS = 8

    def __init__(self, n: int, setup: str, track: str, server: str, model: str = "vlm", num_history: int = 8,
                 resize: tuple[int, int] = (384, 384), forward_m: float = 0.25, turn_deg: float = 15.0,
                 step_speed: float = 0.625, timeout: float = 600.0):
        import requests

        self.track, self.server, self.model = track, server.rstrip("/"), model
        self.instruction = SETUPS[setup].instruction
        self.num_history, self.resize, self.timeout = num_history, resize, timeout
        self.forward_m, self.turn = forward_m, math.radians(turn_deg)
        self.forward_steps = max(1, round(forward_m / step_speed / STEP_S))
        self.turn_steps = max(1, round(self.turn / 0.8 / STEP_S))
        self.sessions = [requests.Session() for _ in range(n)]
        self.state = [None] * n
        for i in range(n):
            self.reset(i)

    def reset(self, i):
        self.state[i] = {"frames": [], "step": 0, "queue": [], "goal": None, "forward": 0, "messages": [],
                         "last_output": ""}

    def _command(self, action: int) -> list:
        if action == 1:
            return [(self.forward_m / (self.forward_steps * STEP_S), 0.0, 0.0)] * self.forward_steps
        if action in (2, 3):
            rate = self.turn / (self.turn_steps * STEP_S)
            return [(0.0, 0.0, rate if action == 2 else -rate)] * self.turn_steps
        return [(0.0, 0.0, 0.0)] * 5  # STOP: stand 0.5 s

    def _follow(self, goal, pose) -> int:
        """The next discrete action towards ``goal`` (tile frame): STOP within 0.25 m, a turn when the goal is off by more
        than half a turn, else forward."""
        dx, dy = goal[0] - pose[0], goal[1] - pose[1]
        if math.hypot(dx, dy) < 0.25:
            return 0
        bearing = (math.atan2(dy, dx) - pose[2] + math.pi) % (2 * math.pi) - math.pi
        if abs(bearing) > self.turn / 2:
            return 2 if bearing > 0 else 3
        return 1

    @staticmethod
    def _actions(reply: str) -> list[int]:
        return [INTERNVLA_ACTIONS[m] for m in re.findall("|".join(map(re.escape, INTERNVLA_ACTIONS)), reply)]

    def _ask(self, i, s, obs, look_down: bool) -> tuple[str, str | None]:
        conj = INTERNVLA_CONJUNCTIONS[0]
        if look_down:  # the follow-up turn: the same frame at full size
            s["messages"].append({"role": "assistant", "content": [{"type": "text", "text": s["last_output"]}]})
            text, images = f" {conj}<image>.", [png_url(obs.image)]
        else:
            instruction = self.instruction + (" " + goal_text(obs.goal) if self.track == "goal" else "")
            text = INTERNVLA_PROMPT.replace("<instruction>.", instruction)
            ids = [] if s["step"] == 0 else sorted(np.unique(np.linspace(0, s["step"] - 1, self.num_history,
                                                                         dtype=np.int32)).tolist())
            if ids:
                text += f" These are your historical observations: {('<image>' + chr(10)) * len(ids)}."
            images = [png_url(s["frames"][k]) for k in ids] + [png_url(s["frames"][-1])]
            text += f" {conj}<image>."
            s["messages"] = []
        s["messages"].append({"role": "user", "content": _content(text, images)})
        try:
            reply = self._generate(i, s["messages"])
        except Exception as exc:  # noqa: BLE001 -- a failed request is a stop
            return "", str(exc)[:300]
        s["last_output"] = reply
        return reply, None

    def _generate(self, i, messages: list) -> str:
        body = {"model": self.model, "messages": messages, "temperature": 0.0, "max_tokens": 128}
        return post_json(self.sessions[i], f"{self.server}/chat/completions", body,
                         self.timeout)["choices"][0]["message"].get("content") or ""

    def _waypoint(self, reply: str, obs):
        """The waypoint (u, v) of a reply, back-projected with the depth image, in the tile frame."""
        coord = [int(c) for c in re.findall(r"\d+", reply)] + [0]
        h, w = obs.depth.shape
        u, v = min(max(coord[0], 0), w - 1), min(max(coord[1], 0), h - 1)
        z = float(obs.depth[v, u])
        f = (w / 2) / math.tan(math.radians(90.0) / 2)
        p = np.asarray(obs.camera[0]) @ np.array([(u - w / 2) * z / f, (v - h / 2) * z / f, z])
        x, y, yaw = obs.pose
        return (x + math.cos(yaw) * p[0] - math.sin(yaw) * p[1], y + math.sin(yaw) * p[0] + math.cos(yaw) * p[1])

    def act(self, i, obs):
        t0 = time.perf_counter()
        s = self.state[i]
        s["frames"].append(obs.image.resize(self.resize))
        texts, error, action = [], None, None
        for _ in range(4):  # (the reference's loop iterations that end without a step ask again at once)
            if not s["queue"] and s["goal"] is None:
                reply, error = self._ask(i, s, obs, look_down=False)
                texts.append(reply)
                if error is None and self._actions(reply) == [5]:
                    reply, error = self._ask(i, s, obs, look_down=True)
                    texts.append(reply)
                if error is None and re.search(r"\d", reply):
                    s["goal"], s["forward"] = self._waypoint(reply, obs), 0
                    if self._follow(s["goal"], obs.pose) == 0:  # already there: one turn to avoid a deadlock
                        s["goal"] = None
                        action = 2
                        break
                else:
                    s["queue"] = [a for a in self._actions(reply) if a != 5]
            if s["queue"]:
                action = s["queue"].pop(0)
                break
            if s["goal"] is not None:
                action = self._follow(s["goal"], obs.pose)
                s["forward"] += 1
                if s["forward"] > self.MAX_STEPS or action == 0:
                    s["goal"], s["messages"], s["forward"] = None, [], 0
                    s["step"] += 1
                    s["frames"].append(s["frames"][-1])  # (the reference reads the same observation again)
                    continue
                break
            action = 0
            break
        action = 0 if action is None else action
        s["step"] += 1
        s["messages"] = []
        plan = self._command(action)
        parsed = error is None and all(re.search(r"\d|STOP|↑|←|→|↓", t) for t in texts)
        return Decision(plan[0], " | ".join(texts), time.perf_counter() - t0, parsed, error,
                        {"action": {0: "STOP", 1: "forward", 2: "left", 3: "right"}[action],
                         "waypoint": s["goal"] is not None, "asked": bool(texts)}, plan)

    def describe(self):
        return {**super().describe(), "model": self.model, "num_history": self.num_history, "resize": self.resize,
                "forward_m": self.forward_m, "turn_deg": round(math.degrees(self.turn)), "prompt": INTERNVLA_PROMPT,
                "conjunction": INTERNVLA_CONJUNCTIONS[0], "decoding": "greedy, 128 tokens"}


class InternVLAN1Dual(InternVLAN1):
    """The full InternVLA-N1 dual model (``InternRobotics/InternVLA-N1-DualVLN``; Wei et al., 2025): System 2 and the
    System 1 trajectory head, served by ``scripts/bench/internvla_dual_server.py`` and run as the reference Habitat
    evaluator runs them (``_run_eval_dual_system``), with the camera handling of the real-robot agent as for
    :class:`InternVLAN1` (the look-down turn and System 1 use the head camera's frame). System 2 is asked as there; when
    it answers with a pixel goal, System 1 turns its latent plan, the frame of the pixel goal and the current frame into
    a trajectory, converted to discrete actions (forward 0.25 m, turn 15 degrees), of which the first 4 (padded with
    STOP) are executed before System 1 plans again from the current frame. After 8 such actions or a STOP, System 2 is
    asked again; a STOP right after a pixel goal turns left once, as in the reference."""

    name = "internvla_n1_dual"
    needs_depth = False
    MAX_LOCAL_STEPS = 4

    def __init__(self, n: int, setup: str, track: str, server: str, **kwargs):
        import uuid

        super().__init__(n, setup, track, server, **kwargs)
        self.token = uuid.uuid4().hex[:8]  # several runs can share one server

    def reset(self, i):
        super().reset(i)
        self.state[i].update({"goal_frame": None, "local": [], "s1_calls": 0})

    @staticmethod
    def _b64_png(image) -> str:
        return png_url(image).split(",", 1)[1]

    def _generate(self, i, messages: list) -> str:
        parts = lambda content: [{"type": "image", "image": p["image_url"]["url"].split(",", 1)[1]}  # noqa: E731
                                 if p["type"] == "image_url" else p for p in content]
        body = {"client": f"{self.token}-{i}", "messages": [{"role": m["role"], "content": parts(m["content"])}
                                                            for m in messages]}
        return post_json(self.sessions[i], f"{self.server}/s2", body, self.timeout)["text"]

    def _local(self, i, s, obs) -> tuple[list[int], str | None]:
        """System 1's next discrete actions (at most 4, padded with STOP)."""
        s["s1_calls"] += 1
        body = {"client": f"{self.token}-{i}", "goal_image": self._b64_png(s["goal_frame"]),
                "image": self._b64_png(obs.image), "seed": 1000 * i + s["s1_calls"]}
        try:
            actions = post_json(self.sessions[i], f"{self.server}/s1", body, self.timeout)["actions"]
        except Exception as exc:  # noqa: BLE001 -- a failed request is a stop
            return [0], str(exc)[:300]
        return (list(actions) + [0] * self.MAX_LOCAL_STEPS)[:self.MAX_LOCAL_STEPS], None

    def act(self, i, obs):
        t0 = time.perf_counter()
        s = self.state[i]
        s["frames"].append(obs.image.resize(self.resize))
        texts, error, action, planned = [], None, None, False
        for _ in range(4):  # (the reference's loop iterations that end without a step ask again at once)
            if not s["queue"] and s["goal_frame"] is None:
                reply, error = self._ask(i, s, obs, look_down=False)
                texts.append(reply)
                if error is None and self._actions(reply) == [5]:
                    reply, error = self._ask(i, s, obs, look_down=True)
                    texts.append(reply)
                if error is None and re.search(r"\d", reply):
                    s["goal_frame"], s["forward"] = obs.image, 0
                    s["local"], error = self._local(i, s, obs)
                    planned = True
                    if error is not None:  # a failed request is a stop
                        s["goal_frame"], s["local"], action = None, [], 0
                        break
                    if s["local"][0] == 0:  # STOP at once: one turn to the left
                        s["goal_frame"], s["local"] = None, []
                        action = 2
                        break
                else:
                    s["queue"] = [a for a in self._actions(reply) if a != 5]
            if s["queue"]:
                action = s["queue"].pop(0)
                break
            if s["goal_frame"] is not None:
                if not s["local"]:
                    s["local"], error = self._local(i, s, obs)
                    planned = True
                    if error is not None:
                        s["goal_frame"], s["local"], action = None, [], 0
                        break
                action = s["local"].pop(0)
                s["forward"] += 1
                if s["forward"] > self.MAX_STEPS or action == 0:
                    s["goal_frame"], s["local"], s["messages"], s["forward"] = None, [], [], 0
                    s["step"] += 1
                    s["frames"].append(s["frames"][-1])  # (the reference reads the same observation again)
                    continue
                break
            action = 0
            break
        action = 0 if action is None else action
        s["step"] += 1
        s["messages"] = []
        plan = self._command(action)
        parsed = error is None and all(re.search(r"\d|STOP|↑|←|→|↓", t) for t in texts)
        return Decision(plan[0], " | ".join(texts), time.perf_counter() - t0, parsed, error,
                        {"action": {0: "STOP", 1: "forward", 2: "left", 3: "right"}[action],
                         "pixel_goal": s["goal_frame"] is not None, "asked": bool(texts), "system1": planned}, plan)

    def describe(self):
        return {**super().describe(), "system1": "nextdit_async (DualVLN)", "max_local_steps": self.MAX_LOCAL_STEPS,
                "server": self.server}


LIGHTNAV_STEP_MAX = (0.375, 0.25, math.pi / 20)
"""Per-step maxima (forward m, left m, yaw rad) by which LightNav-0's reference clients normalize the first waypoint."""


class LightNav0(Controller):
    """LightNav-0 (Light Origins, 2026; arXiv 2608.30935), a Qwen3-VL-4B navigation model whose output tokens decode to
    ten robot-frame waypoints (forward, left, yaw), served by the authors' ``lightnav-serve --task vln`` and driven as
    their reference clients drive it (``lightnav-ws-client`` and the EVT-Bench agent; docs/DEPLOYMENT.md): one WebSocket
    session per robot, reset when an episode starts; each decision sends the current frame at full size (JPEG) with the
    instruction, and the first waypoint, divided by the per-step maxima (0.375 m, 0.25 m, pi/20 rad) and clipped to
    [-1, 1], scales the robot's top speeds (forward 1.0 m/s, backward 0.4 m/s, sideways 0.15 m/s, yaw 1 rad/s). The
    checkpoint was trained on frames at 4 Hz, so decisions alternate between 0.2 and 0.3 s (``chunk_steps``: a fixed
    period instead, for the realism track's clock). A stop stands for one period and asks again, as the benchmark's
    episodes end at the goal line; a failed request keeps the last command, as in the reference client."""

    name = "lightnav0"
    tracks = ("language", "goal")

    def __init__(self, n: int, setup: str, track: str, server: str, top_speeds=(1.0, 0.4, 0.15, 1.0),
                 timeout: float = 600.0, chunk_steps: int | None = None):
        self.track, self.server, self.timeout = track, server, timeout
        self.hold_steps = chunk_steps
        self.instruction = SETUPS[setup].instruction
        self.top_speeds = top_speeds
        self.sockets = [None] * n
        self.state = [None] * n
        for i in range(n):
            self.reset(i)

    def reset(self, i):
        self.state[i] = {"seq": 0, "command": (0.0, 0.0, 0.0), "new": True}

    def _request(self, i, payload: dict) -> dict:
        from websockets.sync.client import connect

        if self.sockets[i] is None:
            self.sockets[i] = connect(self.server, max_size=64 * 1024 * 1024, open_timeout=self.timeout)
            self.sockets[i].send(json.dumps({"action": "login", "data": {"clientId": f"robot{i}"}}))
            json.loads(self.sockets[i].recv(timeout=self.timeout))
        self.sockets[i].send(json.dumps(payload))
        return json.loads(self.sockets[i].recv(timeout=self.timeout))["data"]

    def _command(self, waypoint) -> tuple[float, float, float]:
        fwd, left, yaw = (max(-1.0, min(1.0, v / m)) for v, m in zip(waypoint, LIGHTNAV_STEP_MAX))
        top_fwd, top_back, top_side, top_yaw = self.top_speeds
        return (fwd * (top_fwd if fwd >= 0 else top_back), left * top_side, yaw * top_yaw)

    def act(self, i, obs):
        t0 = time.perf_counter()
        s = self.state[i]
        buf = io.BytesIO()
        obs.image.convert("RGB").save(buf, format="JPEG")  # (the reference client's encoding: PIL's default quality)
        instruction = self.instruction + (" " + goal_text(obs.goal) if self.track == "goal" else "")
        data, error = {}, None
        try:
            if s["new"]:
                self._request(i, {"action": "reset", "data": {}})
                s["new"] = False
            data = self._request(i, {"action": "next", "data": {
                "seq": s["seq"], "image": base64.b64encode(buf.getvalue()).decode("ascii"), "instruction": instruction}})
            if data.get("rc") != 0 or not data.get("actions"):
                error = f"rc {data.get('rc')}: {data.get('msg')}"[:300]
        except Exception as exc:  # noqa: BLE001 -- a lost connection starts a new session (empty history)
            sock, self.sockets[i], s["new"] = self.sockets[i], None, True
            if sock is not None:
                sock.close()
            error = str(exc)[:300]
        s["seq"] += 1
        stop = bool(data.get("stop")) and error is None
        if error is None:
            s["command"] = (0.0, 0.0, 0.0) if stop else self._command(data["actions"]["actions"][0])
        steps = self.hold_steps or (2 if s["seq"] % 2 else 3)
        return Decision(s["command"], data.get("raw_text", "") if error is None else "", time.perf_counter() - t0,
                        error is None, error, {"stop": stop, "server_ms": data.get("latency_ms")},
                        [s["command"]] * steps)

    def describe(self):
        return {**super().describe(), "chunk_s": round(self.hold_steps * STEP_S, 3) if self.hold_steps else 0.25,
                "server": self.server, "task": "vln",
                "instruction": self.instruction, "step_max": LIGHTNAV_STEP_MAX, "top_speeds": self.top_speeds,
                "jpeg": "PIL default quality"}


class CityWalker(Controller):
    """CityWalker (Liu et al., CVPR 2025; :mod:`.citywalker`), a waypoint predictor trained on web-scale city walking
    videos, on the goal track: every 0.5 s it gets the last five frames and positions 1 s apart and the target (the goal
    in the robot's frame, clamped to 5 m), and its first predicted waypoint becomes the velocity command as in the
    reference policy of the Wanderland benchmark (``CityWalkerPolicy``: step scale 1 m, waypoint / 0.2 s for the
    velocities, yaw rate 0.5 x bearing / 0.2 s, stop below 2 cm). The model predicts speed largely from the past
    motion (a standing start gives steps of a few centimeters), which this gain turns into a start."""

    name = "citywalker"
    tracks = ("goal",)

    def __init__(self, n: int, weights: str, device: str, chunk_steps: int = 5, spacing_s: float = 1.0,
                 target_horizon_m: float = 5.0, yaw_gain: float = 0.5, control_dt: float = 0.2):
        import threading

        import torch

        from .citywalker import CityWalkerNet

        self.torch = torch
        self.net = CityWalkerNet.load(weights, device)
        self.device, self.lock = device, threading.Lock()
        self.chunk_steps, self.spacing, self.horizon, self.yaw_gain = chunk_steps, spacing_s, target_horizon_m, yaw_gain
        self.control_dt = control_dt
        self.memory = [[] for _ in range(n)]  # (t, frame uint8 (400, w, 3), x, y)

    def reset(self, i):
        self.memory[i].clear()

    def act(self, i, obs):
        import numpy as np

        t0 = time.perf_counter()
        w, h = obs.image.size
        frame = np.asarray(obs.image.convert("RGB").resize((round(w * 400 / h), 400)))
        x, y, yaw = obs.pose
        mem = self.memory[i]
        mem.append((obs.t, frame, x, y))
        while mem and mem[0][0] < obs.t - 4.5 * self.spacing - 0.05:
            mem.pop(0)
        picks = []  # the stored decisions nearest to t - 4 s, ..., t - 1 s, t (the earliest one before the history)
        for back in range(4, -1, -1):
            target_t = obs.t - back * self.spacing
            picks.append(min(mem, key=lambda m: abs(m[0] - target_t)))
        c, s_ = math.cos(yaw), math.sin(yaw)
        past = [(c * (m[2] - x) + s_ * (m[3] - y), -s_ * (m[2] - x) + c * (m[3] - y)) for m in picks]
        gx, gy = obs.goal
        d = math.hypot(gx, gy)
        if d > self.horizon:
            gx, gy = gx * self.horizon / d, gy * self.horizon / d
        torch = self.torch
        images = torch.from_numpy(np.stack([m[1] for m in picks])).to(self.device).permute(0, 3, 1, 2).float() / 255.0
        coords = torch.tensor([*past, (gx, gy)], dtype=torch.float32, device=self.device)
        with self.lock:
            wp, arrive = self.net(images[None], coords[None])
        fx, fy = (float(v) for v in wp[0, 0].cpu())
        if math.hypot(fx, fy) < 0.02:
            command = (0.0, 0.0, 0.0)
        else:
            bearing = math.atan2(fy, fx)
            dt = self.control_dt
            command = (max(-0.4, min(1.0, fx / dt)), max(-0.15, min(0.15, fy / dt)),
                       max(-1.0, min(1.0, self.yaw_gain * bearing / dt)) if abs(bearing) > 0.02 else 0.0)
        return Decision(command, "", time.perf_counter() - t0, True, None,
                        {"action": f"wp {fx:+.2f} {fy:+.2f}", "arrive": round(float(arrive[0, 0]), 2)})

    def describe(self):
        return {**super().describe(), "spacing_s": self.spacing, "target_horizon_m": self.horizon,
                "yaw_gain": self.yaw_gain, "control_dt": self.control_dt}
