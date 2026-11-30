"""The benchmark's setups, tracks, outcomes and metrics (no simulator imports).

Setups group tile kinds of the New York terrain (``g1_patrol.tasks.navigation.nyc``), each at ten difficulty levels drawn
uniformly:

* ``sidewalk``: sidewalks, sidewalk sheds (scaffolding), construction zones and bottlenecks; the goal is about 14 m
  ahead along the sidewalk.
* ``crossing``: crosswalks and plazas; the goal is on the far side, 7-13 m ahead.

Tracks set what a model is told about the goal:

* ``language``: only the task in words (the real world has no markers);
* ``marker``: a destination marker drawn into the image, as games mark objectives (:func:`.views.draw_marker`);
* ``goal``: the goal's position relative to the robot (meters forward and left), as from odometry and a map.

An episode ends at the goal, at the first contact with a pedestrian or a structure, when the robot enters the roadway
outside a crosswalk, on a fall, or after 40 s (time-out). Metrics (:func:`summarize`): success rate, the rate of each
failure, progress (share of the start distance to the goal covered), SPL (success weighted by the start distance over
the path length), contacts per 10 m of progress, the share of time within 0.5 m of a pedestrian, and the mean time to
the goal.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

OUTCOMES = ("goal_reached", "pedestrian_collision", "obstacle_collision", "roadway", "fall", "time_out")
"""Episode outcomes in the order in which they are assigned when several terminations fire in the same step."""
CONTACTS = ("pedestrian_collision", "obstacle_collision", "roadway")
# names of the models and baselines in tables and figures (run labels -> display names)
DISPLAY_NAMES = {"rl_teacher": "Privileged policy (RL)", "goal_seeker": "Goal seeker (blind)", "forward": "Walk straight",
                 "idle": "Stand still", "gamescaling-9b-s3": "GameScaling-9B-S3", "qwen3.5-9b": "Qwen3.5-9B",
                 "qwen3.5-27b": "Qwen3.5-27B", "qwen3.8-27b": "Qwen3.8-27B", "egoactor-8b": "EgoActor-8B",
                 "citywalker": "CityWalker", "qwen3.5-9b-vlmnav": "Qwen3.5-9B + VLMnav",
                 "qwen3.5-27b-vlmnav": "Qwen3.5-27B + VLMnav", "qwen3.8-27b-vlmnav": "Qwen3.8-27B + VLMnav",
                 "qwen3.5-122b-vlmnav": "Qwen3.5-122B-A10B + VLMnav", "qwen3.5-122b": "Qwen3.5-122B-A10B",
                 "mimo-embodied-7b": "MiMo-Embodied-7B", "mimo-embodied-7b-vlmnav": "MiMo-Embodied-7B + VLMnav",
                 "vlmnav_rule": "VLMnav arrows, fixed rule", "internvla-n1-s2": "InternVLA-N1 (System 2)",
                 "unifolm-er-1-vlmnav": "UnifoLM-ER-1-4B + VLMnav", "embodied-r1.5-vlmnav": "Embodied-R1.5-8B + VLMnav",
                 "lightnav-0": "LightNav-0", "internvla-n1-dual": "InternVLA-N1 (dual system)",
                 "gemma-4-31b": "Gemma 4 31B", "gemma-4-31b-vlmnav": "Gemma 4 31B + VLMnav",
                 "hy-embodied-vlmnav": "Hy-Embodied-VLM-1.0 + VLMnav", "qwen3.8-flash": "Qwen3.8-Flash-Next",
                 "qwen3.8-flash-vlmnav": "Qwen3.8-Flash-Next + VLMnav",
                 "rl_teacher_fov90": "Privileged policy, people in view only", "rl_teacher_hold1": "Privileged policy, 1 s decisions",
                 "rl_teacher_fov90_hold1": "Privileged policy, both", "vlmnav_rule_p0.3": "Fixed rule, 0.3 s plans",
                 "qwen3.5-27b-vlmnav_p0.5": "Qwen3.5-27B + VLMnav, 0.5 s plans",
                 "qwen3.5-27b-vlmnav_prev": "Qwen3.5-27B + VLMnav, prev. image"}
"""The failures counted as contacts (leaving the walkway included)."""
TRACKS = ("language", "marker", "goal")


@dataclass(frozen=True)
class Setup:
    kinds: tuple[str, ...]
    instruction: str
    """The task in words, for every model."""


SETUPS = {
    "sidewalk": Setup(
        kinds=("sidewalk", "scaffold", "construction", "bottleneck"),
        instruction="Walk along the sidewalk to the end of the block, about 14 m ahead. Do not touch anyone or anything "
                    "and do not step off the curb into the street.",
    ),
    "crossing": Setup(
        kinds=("crosswalk", "plaza"),
        instruction="Cross to the far side, straight ahead. Stay on the crosswalk or the square and do not touch anyone "
                    "or anything.",
    ),
}
MARKER_INSTRUCTION = ("Walk to the destination marked by the yellow diamond; the number under it is its distance in "
                      "meters, and when it is off screen a yellow arrow at the edge of the image points towards it. Do "
                      "not touch anyone or anything and do not step into the street outside crosswalks.")


def goal_text(goal_xy) -> str:
    """The goal of the goal track in words: meters ahead (behind) and to the left (right) of the robot."""
    x, y = float(goal_xy[0]), float(goal_xy[1])
    ahead = f"{abs(x):.1f} m {'ahead' if x >= 0 else 'behind'}"
    side = f"{abs(y):.1f} m to the {'left' if y >= 0 else 'right'}"
    return f"The goal is {ahead} and {side} ({math.hypot(x, y):.1f} m away)."


def summarize(episodes: list[dict]) -> dict:
    """Metrics of finished episodes (dicts with ``outcome``, ``start_dist``, ``final_dist``, ``path_len``, ``time``,
    ``near_time``)."""
    n = len(episodes)
    if n == 0:
        return {"episodes": 0}
    out = {"episodes": n}
    for o in OUTCOMES:
        out[f"{o}_rate"] = sum(e["outcome"] == o for e in episodes) / n
    success = np.array([e["outcome"] == "goal_reached" for e in episodes])
    start = np.array([e["start_dist"] for e in episodes])
    final = np.array([e["final_dist"] for e in episodes])
    path = np.array([e["path_len"] for e in episodes])
    progress = np.where(success, 1.0, np.clip(1.0 - final / np.maximum(start, 1e-6), 0.0, 1.0))
    out["progress"] = float(progress.mean())
    out["spl"] = float(np.mean(success * start / np.maximum(path, start)))
    meters = float(np.sum(np.maximum(start - np.where(success, 0.0, final), 0.0)))
    contacts = sum(e["outcome"] in CONTACTS for e in episodes)
    out["contacts_per_10m"] = 10.0 * contacts / meters if meters >= 1.0 else None  # (undefined for robots that stay put)
    out["near_pedestrian_share"] = float(sum(e["near_time"] for e in episodes) / max(sum(e["time"] for e in episodes), 1e-6))
    out["mean_time_to_goal_s"] = float(np.mean([e["time"] for e in episodes if e["outcome"] == "goal_reached"])) \
        if success.any() else None
    return out


def bootstrap(values: np.ndarray, reps: int = 10000, seed: int = 0) -> tuple[float, float]:
    """95% percentile bootstrap interval of the mean of ``values`` (e.g. per-episode differences between two models on
    the same episodes)."""
    values = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    means = values[rng.integers(0, len(values), size=(reps, len(values)))].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(lo), float(hi)


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson 95% interval of a rate k/n."""
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)
