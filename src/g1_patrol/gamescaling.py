"""Drive a robot with GameScaling (THUSI-Lab; Zhang et al., "Scaling in Games", arXiv 2610.28698), a family of Qwen3.5
vision-language models trained on keyboard-and-mouse gameplay: given the current frame, a few past frames and actions
and a text prompt that describes the "game", the model returns the next 200 ms of keys and mouse movement.

What does not need the simulator lives here:

* :func:`system_prompt`: the model's fixed prompt template (verbatim: the checkpoints key their output off its exact
  section headers) with this task's name, rules and key bindings;
* :class:`GameScalingClient`: multi-turn requests to an OpenAI-compatible server (vLLM) and the parsing of the replies,
  adapted from the reference client (github.com/THUSI-Lab/GameScaling, Apache-2.0);
* :class:`CommandMap`: a 200 ms chunk of keys and mouse movement as a velocity command (forward, lateral, yaw rate) for
  the robot's walking controller: W/S/A/D move, Shift walks slowly, a horizontal mouse movement turns the body by the
  angle at which that point of the image lies (so a reply that centers a target on the screen faces the robot to it).

The benchmark controller built on these is :class:`g1_patrol.bench.controllers.GameScaling`.

Requires ``requests`` and ``Pillow`` (no simulator imports).
"""

from __future__ import annotations

import base64
import io
import math
import re
import time
from collections import deque
from dataclasses import dataclass, field

import numpy as np

# -- the model's prompt template (verbatim from the reference client) --------------------------------------------------

OPENING = (
    "You are a gaming expert, and you are currently playing {name}. You are "
    "proficient in keyboard and mouse operations. You understand game mechanics "
    "and combat pacing, can quickly extract key information from the current "
    "screen, and can think and make precise decisions at critical moments. Based "
    "on the current screen, plan the next 200ms of actions, consisting of 6 steps "
    "spaced 33ms apart. Each step lasts 33ms, until the next step begins. If the "
    "current situation continues the previous strategy, output the action "
    "directly. Think only when the situation changes significantly, the previous "
    "analysis is no longer valid, or a new objective appears."
)
OUTPUT_FORMAT = (
    "**Action only (usual)**\n"
    "<think></think><|action_start|>X Y Z ; k1 k2 k3 ; k4 k5 ; k6 ; k7 ; k8 ; k9 k10"
    "<|action_end|>\n"
    "**Thinking + action (when necessary)**\n"
    "<think>reasoning</think><|action_start|>X Y Z ; k1 k2 k3 ; k4 k5 ; k6 ; k7 ; k8 ; k9 k10"
    "<|action_end|>"
)
TAIL = (
    "**Explanation**\n"
    "1. **Mouse Movement**: First, specify the relative displacement X, Y (X>0 means "
    "move right, Y>0 means move down) and scroll amount Z (Z>0 means scroll up).\n"
    "2. **Key Sequence**: Then list 6 groups of keys; within each group, keys are "
    "separated by spaces, and groups are separated by semicolons.\n"
    "- Each group can contain up to 4 keys.\n"
    "- If a group has no keys, leave it empty but keep the `;`.\n"
    "3. Only output a plain string that conforms to the above format — no line breaks "
    "and no quotation marks.\n"
    "**Key Naming Rules**\n"
    "- Number keys `0-9`: use lowercase English words, e.g., `zero` for `0`, `one` for `1`, "
    "... `nine` for `9`.\n"
    "- Function keys `F1-F12`: use capitalized English words, e.g., `One` represents `F1`, "
    "`Two` represents `F2`, and so on.\n"
    "- Mouse buttons: use `LB`, `RB`, `MB` for the left, right, and middle mouse button.\n"
    "- Letters: use the uppercase letter, e.g., `A`, `D`, `W`, `S`.\n"
    "- Arrow keys: use `Up`, `Down`, `Left`, `Right`.\n"
    "- Modifier/special keys: `Shift`, `Ctrl`, `Alt`, `Tab`, `Caps`, `Esc`, `Space`, "
    "`Enter`, `Back` (backspace), `Delete`, `Insert`, `Home`, `End`, `Pause`."
)
MOUSE_AIM_LINE = "- Mouse X Y -> aim / rotate the camera (X>0 right, Y>0 down)"
USER_TURN_TEXT = "current game screen"

ACTION_START, ACTION_END = "<|action_start|>", "<|action_end|>"
THINK_OPEN, THINK_CLOSE = "<think>", "</think>"
CHUNK_S, CHUNK_STEPS = 0.2, 6
NOOP_ACTION_TEXT = f"{ACTION_START}0 0 0 ; ; ; ; ; ; {ACTION_END}"
KEY_VOCAB = frozenset(
    list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
    + ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"]
    + ["One", "Two", "Three", "Four", "Five", "Six", "Seven", "Eight", "Nine", "Ten", "Eleven", "Twelve"]
    + ["LB", "RB", "MB", "Up", "Down", "Left", "Right"]
    + ["Shift", "Ctrl", "Alt", "Tab", "Caps", "Esc", "Space", "Enter", "Back", "Delete", "Insert", "Home", "End", "Pause"]
    + ["Equal", "Minus", "Period", "Slash", "Quote"]
)
"""The 74 keys the model was trained to emit."""

# -- this task -------------------------------------------------------------------------------------------------------

GAME_NAME = "City Walk"
GAME_RULES = """You walk through a busy city in first person as a small humanoid robot. Reach the destination on foot without bumping into anyone or anything.

## What you see on screen
- First-person view from the robot's head, 1.2 m above the ground.
- A yellow diamond marks the destination; the number under it is the distance in meters. When the destination is off screen, a yellow arrow at the edge of the screen points towards it.
- People walk on the sidewalks and plazas. Some of them look at their phones and do not get out of your way.

## Rules
- You win when you reach the destination marker.
- You lose at once if you touch a person, walk into a wall, pole, fence, bench, barrier or any other obstacle, or step into the roadway where cars drive. Cross streets only on crosswalks.
- You walk slowly and turn slowly compared with a game character: start turns early and keep the destination in front of you.
- When someone is in your way, slow down, wait, or walk around them, keeping about one meter away."""
KEY_BINDINGS = (("W", "Walk forward"), ("S", "Walk backward"), ("A", "Step left"), ("D", "Step right"),
                ("Shift", "Walk slowly (hold together with W)"))


def system_prompt(name: str = GAME_NAME, rules: str = GAME_RULES, key_bindings=KEY_BINDINGS, mouse_aim: bool = True) -> str:
    """The model's standard system prompt for a game (``gamescaling.prompt.build_system_prompt``)."""
    keys = [f"- {k} -> {v}" for k, v in key_bindings] + ([MOUSE_AIM_LINE] if mouse_aim else [])
    return "\n".join([OPENING.format(name=name), "**Game Rules**\n" + rules.strip(),
                      f"**Common Keys in {name}**\n" + "\n".join(keys), "**Output Format**\n" + OUTPUT_FORMAT, TAIL])


# -- replies ---------------------------------------------------------------------------------------------------------

_TAG_RE = re.compile(r"<\|action_start\|[>}](.*?)<\|action_end\|[>}]", re.DOTALL)


@dataclass
class Action:
    """One 200 ms chunk: mouse (X, Y in per-mille of the screen over the chunk, scroll Z) and the keys held in each of
    its six 33 ms steps. A reply that does not parse is a no-op with ``parsed=False``."""

    mouse: tuple[float, float, float] = (0.0, 0.0, 0.0)
    steps: list[list[str]] = field(default_factory=lambda: [[] for _ in range(CHUNK_STEPS)])
    parsed: bool = False
    body: str = ""

    @property
    def history_text(self) -> str:
        """The turn as an assistant message in the next request (a failed reply is replaced by a no-op)."""
        return f"{ACTION_START}{self.body}{ACTION_END}" if self.parsed else NOOP_ACTION_TEXT

    def keys_text(self) -> str:
        return " ; ".join(" ".join(g) for g in self.steps)


def parse_action(text: str) -> Action:
    """The chunk after the last ``</think>`` (``gamescaling.action.parse_action``, strict mode)."""
    text = text or ""
    if THINK_CLOSE in text:
        tail = text.rpartition(THINK_CLOSE)[2]
    elif THINK_OPEN in text:
        return Action()  # reasoning never closed: no action
    else:
        tail = text
    m = _TAG_RE.search(tail)
    if m:
        body = m.group(1)
    elif re.match(r"^\s*-?\d", tail) and ";" in tail:
        body = tail.strip()
    else:
        return Action()
    parts = [p.strip() for p in body.split(";")]
    try:
        nums = [float(t) for t in parts[0].split()[:3]]
    except ValueError:
        return Action()
    if len(nums) < 3:
        return Action()
    x, y = (max(-1000.0, min(1000.0, v)) for v in nums[:2])
    z = max(-5.0, min(5.0, nums[2]))
    steps = [[k for k in g.split() if k in KEY_VOCAB][:4] for g in parts[1 : 1 + CHUNK_STEPS]]
    steps += [[] for _ in range(CHUNK_STEPS - len(steps))]
    return Action(mouse=(x, y, z), steps=steps, parsed=True, body=body)


# -- client ----------------------------------------------------------------------------------------------------------


def post_json(session, url: str, body: dict, timeout: float, tries: int = 3) -> dict:
    """POST ``body`` and return the JSON reply, retrying failures up to ``tries`` times: a busy server can drop a
    request, and vLLM's API server occasionally rejects one of many simultaneous requests (tokenizer race, "Already
    borrowed"). The last failure is raised."""
    for attempt in range(tries):
        try:
            r = session.post(url, json=body, timeout=timeout)
            r.raise_for_status()
            return r.json()
        except Exception:  # noqa: BLE001 -- retried, then raised
            if attempt == tries - 1:
                raise
            time.sleep(1.0 + attempt)


def encode_image(image, jpeg_quality: int = 90) -> str:
    """A PIL image as the JPEG data URL a request carries."""
    buf = io.BytesIO()
    image.convert("RGB").save(buf, format="JPEG", quality=jpeg_quality)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


@dataclass
class Decision:
    action: Action
    text: str
    latency_s: float
    tokens: int | None = None
    error: str | None = None


@dataclass
class GameScalingClient:
    """One robot's multi-turn session with a GameScaling server (``gamescaling.policy.GameScalingPolicy``): the system
    prompt, then one (frame, action) pair per past decision (``history_len``), then the current frame; the assistant
    turn is prefilled with an empty think block (``reasoning=False``: act directly) or ``<think>``."""

    system: str = field(default_factory=system_prompt)
    base_url: str = "http://127.0.0.1:8000/v1"
    model: str = "gamescaling"
    history_len: int = 5
    reasoning: bool = False
    temperature: float = 1.0
    max_tokens: int = 2048
    jpeg_quality: int = 90
    timeout: float = 300.0

    def __post_init__(self):
        import requests

        self._session = requests.Session()
        self._history: deque = deque()

    def reset(self):
        self._history.clear()

    def request(self, image_url: str) -> dict:
        messages = [{"role": "system", "content": self.system}]
        for url, action_text in self._history:
            messages += [_user(url), {"role": "assistant", "content": action_text}]
        messages += [_user(image_url), {"role": "assistant", "content": THINK_OPEN if self.reasoning else "<think>\n\n</think>"}]
        return {"model": self.model, "messages": messages, "temperature": self.temperature,
                "max_tokens": self.max_tokens, "skip_special_tokens": False, "stop": [ACTION_END],
                "continue_final_message": True, "add_generation_prompt": False}

    def act(self, image) -> Decision:
        url = encode_image(image, self.jpeg_quality)
        t0 = time.perf_counter()
        text, tokens, error, finish = "", None, None, None
        try:
            payload = post_json(self._session, f"{self.base_url.rstrip('/')}/chat/completions", self.request(url),
                                self.timeout)
            choice = payload["choices"][0]
            text, finish = choice["message"].get("content") or "", choice.get("finish_reason")
            tokens = (payload.get("usage") or {}).get("completion_tokens")
        except Exception as exc:  # noqa: BLE001 -- a failed request is a no-op for this step
            error = str(exc)[:300]
        prefill = THINK_OPEN if self.reasoning else "<think>\n\n</think>"
        if not text.lstrip().startswith(THINK_OPEN):
            text = prefill + text
        if finish == "stop" and ACTION_START in text and ACTION_END not in text[text.rfind(ACTION_START) :]:
            text += ACTION_END  # (the stop string is removed from the reply)
        action = parse_action(text)
        self._history.append((url, action.history_text))
        while len(self._history) > self.history_len:
            self._history.popleft()
        return Decision(action, text, time.perf_counter() - t0, tokens, error)


def _user(image_url: str) -> dict:
    return {"role": "user", "content": [{"type": "text", "text": USER_TURN_TEXT},
                                         {"type": "image_url", "image_url": {"url": image_url}}]}


# -- keys and mouse to a velocity command ------------------------------------------------------------------------------


@dataclass
class CommandMap:
    """A 200 ms chunk as a velocity command (forward m/s, lateral m/s, yaw rate rad/s), averaged over its six steps.

    The mouse turns the body by the angle at which the point ``X`` per-mille right of the image center lies in a camera
    with ``hfov_deg`` (times ``turn_gain``), spread over the chunk and limited to ``max_yaw_rate``. ``duration_s`` is
    the simulated time over which the chunk is executed: the model's 200 ms, or longer to let the robot cover about the
    distance of a game character, which walks four times as fast, in one chunk."""

    walk_speed: float = 1.0
    slow_speed: float = 0.4
    back_speed: float = 0.4
    side_speed: float = 0.15
    hfov_deg: float = 90.0
    turn_gain: float = 1.0
    max_yaw_rate: float = 1.0
    duration_s: float = CHUNK_S

    def __call__(self, action: Action) -> tuple[float, float, float]:
        vx = vy = 0.0
        for keys in action.steps:
            if "W" in keys or "Up" in keys:
                vx += self.slow_speed if "Shift" in keys else self.walk_speed
            if "S" in keys or "Down" in keys:
                vx -= self.back_speed
            vy += self.side_speed * (("A" in keys) - ("D" in keys))
        n = len(action.steps) or 1
        x = action.mouse[0] / 1000.0
        angle = -math.atan(2.0 * x * math.tan(math.radians(self.hfov_deg) / 2)) * self.turn_gain
        yaw_rate = max(-self.max_yaw_rate, min(self.max_yaw_rate, angle / self.duration_s))
        return vx / n, vy / n, yaw_rate
