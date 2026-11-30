"""Motion libraries: the gait cycles, style layers and idles of one character skeleton, retargeted from motion-capture
sources and saved as arrays for the animator (offline; numpy and ``pxr`` only).

* **Cycles**: in-place gait cycles (left heel strike to left heel strike, resampled to ``N`` phases) at walking speeds
  from about 0.45 to 1.65 m/s, from one performer, so that the animator can blend neighbouring speeds phase by phase.
* **Layers**: the upper body of styled walks (on the phone, hands in pockets, arms folded, ...) at the same phases,
  laid over the cycles' lower body.
* **Idles**: standing loops (weight shifts, looking around, on the phone, ...).
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field

import numpy as np

from . import cycles as C
from . import quat as Q
from .io import Clip
from .retarget import Retargeter
from .skeleton import FINGERS, SIDES, Skeleton

N_PHASES = 64
SPEED_BINS = (0.45, 0.6, 0.75, 0.9, 1.05, 1.2, 1.35, 1.5, 1.65)
"""Walking speeds (m/s, of the source performer) at which a cycle is picked."""


@dataclass
class Source:
    """A motion-capture clip and what it contributes."""

    clip: Clip
    kind: str
    """"walk" (cycles), "layer" (a style's upper body), "idle" or "stand" (the standing pose, first frame)."""
    style: str = ""
    weight: float = 1.0


@dataclass
class Library:
    joints: list[str]
    parents: np.ndarray
    legs: np.ndarray
    """(2, 3) thigh, calf and foot joints of the left and right leg."""
    hands: np.ndarray
    """(2, 4) hand, middle-finger, index-finger and little-finger base joints of the left and right hand (-1: none)."""
    hips: int
    rest_rot: np.ndarray
    rest_trans: np.ndarray
    frame: np.ndarray
    unit: float
    cycle_rot: np.ndarray
    """(K, N, J, 4) local rotations (w, x, y, z) of the cycles, slowest first."""
    cycle_hips: np.ndarray
    """(K, N, 3) local translation of the hips joint."""
    cycle_speed: np.ndarray
    """(K,) speed (m/s) of each cycle on this skeleton."""
    cycle_duration: np.ndarray
    layer_rot: np.ndarray
    """(Ly, N, J, 4)."""
    layer_names: list[str]
    upper: np.ndarray
    """(J,) joints a layer replaces."""
    idle_rot: np.ndarray
    """(sum of idle frames, J, 4) every idle's frames, one after the other."""
    idle_hips: np.ndarray
    idle_start: np.ndarray
    idle_length: np.ndarray
    idle_names: list[str]
    idle_fps: float
    stand_rot: np.ndarray
    stand_hips: np.ndarray
    meta: dict = field(default_factory=dict)

    def save(self, path: str):
        arrays = {k: v for k, v in self.__dict__.items() if isinstance(v, np.ndarray)}
        np.savez_compressed(path, joints=np.array(self.joints), layer_names=np.array(self.layer_names, dtype=object),
                            idle_names=np.array(self.idle_names, dtype=object), scalars=np.array(
                                [self.hips, self.unit, self.idle_fps]), meta=np.array([json.dumps(self.meta)]), **arrays)

    @classmethod
    def load(cls, path: str) -> "Library":
        d = np.load(path, allow_pickle=True)
        hips, unit, idle_fps = d["scalars"]
        skip = {"joints", "layer_names", "idle_names", "scalars", "meta"}
        return cls(joints=list(d["joints"]), hips=int(hips), unit=float(unit), idle_fps=float(idle_fps),
                   layer_names=list(d["layer_names"]), idle_names=list(d["idle_names"]),
                   meta=json.loads(str(d["meta"][0])), **{k: d[k] for k in d.files if k not in skip})

    @property
    def forward_yaw(self) -> float:
        """Yaw (rad) of the character's facing in its own (native) frame, which must be +z up."""
        f = Q.rotate(Q.conj(self.frame), np.array([1.0, 0.0, 0.0]))
        return math.atan2(f[1], f[0])


def upper_mask(skel: Skeleton) -> np.ndarray:
    """Joints above the lower spine: the second spine joint and everything below it (arms, neck, head)."""
    spine = skel.roles["spine"]
    top = spine[min(1, len(spine) - 1)]
    mask = np.zeros(skel.num_joints, dtype=bool)
    for j in range(skel.num_joints):
        k = j
        while k >= 0 and k != top:
            k = skel.parents[k]
        mask[j] = k == top
    return mask


def hand_joints(skel: Skeleton) -> np.ndarray:
    """Finger joints (everything below the hands)."""
    mask = np.zeros(skel.num_joints, dtype=bool)
    hands = {skel.roles[f"hand_{s}"] for s in SIDES}
    for j in range(skel.num_joints):
        k = skel.parents[j]
        while k >= 0 and k not in hands:
            k = skel.parents[k]
        mask[j] = k in hands
    return mask


def closure_error(clip: Clip, tr: C.Track, a: int, b: int) -> float:
    """Mean distance (m) between the joints at frames ``a`` and ``b``, relative to the hips and walking frame."""
    out = []
    for i in (a, b):
        rel = tr.pos[i] - tr.hips[i]
        out.append(Q.rotate(Q.from_yaw(-tr.heading[i])[None].repeat(len(rel), 0), rel))
    return float(np.linalg.norm(out[0] - out[1], axis=-1).mean())


def pick_cycles(clips: list[Clip], bins=SPEED_BINS, max_turn_deg: float = 10.0, max_asym: float = 0.05,
                max_closure: float = 0.08, max_uneven: float = 0.06, preferred: set | None = None):
    """For each speed bin, the straightest, best-closing, most even gait cycle near that speed: (clip, track, cycle).
    A cycle's speed is that of its stance feet in place (:func:`cycles.stance_speeds`); cycles whose left and right
    stance speeds differ by more than ``max_uneven`` (relative) were walked unevenly and are skipped."""
    cands = []
    for clip in clips:
        tr = C.track(clip)
        for c in C.find_cycles(clip, tr):
            if abs(c.turn) < math.radians(max_turn_deg) and abs(c.right - 0.5) < max_asym:
                c.closure = closure_error(clip, tr, c.a, c.b)
                if c.closure >= max_closure:
                    continue
                left, right = C.stance_speeds(C.in_place(clip, tr, c.a, c.b, steady=True), c.duration)
                if abs(left - right) / max(left + right, 1e-6) * 2 > max_uneven:
                    continue
                c.speed = (left + right) / 2
                cands.append((clip, tr, c))
    picked = []
    for v in bins:
        near = [x for x in cands if abs(x[2].speed - v) < 0.075]
        if not near:
            continue
        bonus = lambda x: -3.0 if preferred and id(x[0]) in preferred else 0.0  # noqa: E731
        best = min(near, key=lambda x: abs(x[2].speed - v) / 0.05 + x[2].closure / 0.02 + abs(x[2].turn) / 0.1 + bonus(x))
        if not any(best[2] is p[2] for p in picked):
            picked.append(best)
    return picked


def stationary_segment(clip: Clip, min_s: float = 4.0, max_s: float = 12.0) -> tuple[int, int] | None:
    """The longest stretch where the hips stay still and the arms are not held out sideways (T-poses), capped."""
    tr = C.track(clip, smooth_s=0.3)
    still = tr.speed < 0.08
    r = clip.skel.roles
    side = np.abs(tr.pos[:, r["hand_l"], 1] - tr.pos[:, r["hips"], 1])  # hands far out to the sides: a T-pose
    sides = np.minimum(side, np.abs(tr.pos[:, r["hand_r"], 1] - tr.pos[:, r["hips"], 1]))
    ok = still & (sides < 0.45)
    best, start = None, None
    for i, v in enumerate(np.append(ok, False)):
        if v and start is None:
            start = i
        elif not v and start is not None:
            if best is None or i - start > best[1] - best[0]:
                best = (start, i)
            start = None
    if best is None or (best[1] - best[0]) < min_s * clip.fps:
        return None
    a, b = best
    margin = int(0.5 * clip.fps)
    a, b = a + margin, b - margin
    b = min(b, a + int(max_s * clip.fps))
    return a, b


def build(target: Skeleton, sources: list[Source], rest_by_skeleton: dict | None = None, log=print) -> Library:
    """Retarget every source onto ``target`` and assemble the library."""
    retargeters: dict[int, Retargeter] = {}

    def rt(clip: Clip) -> Retargeter:
        key = id(clip.skel)
        if key not in retargeters:
            retargeters[key] = Retargeter(clip.skel, target)
        return retargeters[key]

    h = target.roles["hips"]
    fingers = hand_joints(target)
    # standing pose (relaxed hands): first frame of the "stand" source, in place
    stand_src = next(s for s in sources if s.kind == "stand").clip
    tr = C.track(stand_src)
    stand = rt(stand_src)(C.in_place(stand_src, tr, 0, min(stand_src.num_frames - 1, 30), n=1, close=False))
    stand_rot, stand_hips = stand.rot[0], stand.trans[0, h]

    def relax_hands(clip: Clip) -> Clip:  # sources without finger motion get the standing pose's fingers
        clip.rot[:, fingers] = stand_rot[fingers]
        return clip

    # cycles
    walks = [s.clip for s in sources if s.kind == "walk"]
    picked = pick_cycles(walks, preferred={id(s.clip) for s in sources if s.kind == "walk" and s.weight > 1.0})
    cyc_rot, cyc_hips, cyc_speed, cyc_dur = [], [], [], []
    for clip, tr, c in sorted(picked, key=lambda x: x[2].speed):
        r = rt(clip)
        loop = r(C.in_place(clip, tr, c.a, c.b, n=N_PHASES, steady=True))
        left, right = C.stance_speeds(loop, c.duration)  # (the target's own legs set its speed)
        cyc_rot.append(loop.rot)
        cyc_hips.append(loop.trans[:, h])
        cyc_speed.append((left + right) / 2)
        cyc_dur.append(c.duration)
        log(f"[library] cycle {clip.name} {c.a}-{c.b}: {c.speed:.2f} m/s ({(left + right) / 2:.2f} here, left "
            f"{left:.2f} right {right:.2f}), {c.duration:.2f} s, turn {math.degrees(c.turn):+.1f} deg, closure "
            f"{c.closure * 100:.1f} cm")
    # style layers: the style's straightest cycle near 0.75 m/s
    lay_rot, lay_names = [], []
    for s in (s for s in sources if s.kind == "layer"):
        p = pick_cycles([s.clip], bins=(0.75, 0.6, 0.9), max_turn_deg=20.0, max_asym=0.07)
        if not p:
            log(f"[library] layer {s.style}: no cycle found")
            continue
        clip, tr, c = min(p, key=lambda x: abs(x[2].turn) + x[2].closure / 0.2)
        loop = relax_hands(rt(clip)(C.in_place(clip, tr, c.a, c.b, n=N_PHASES, steady=True)))
        lay_rot.append(loop.rot)
        lay_names.append(s.style)
        log(f"[library] layer {s.style}: {c.speed:.2f} m/s, {c.duration:.2f} s, turn {math.degrees(c.turn):+.1f} deg")
    # idles at a common frame rate
    fps = 30.0
    idle_rot, idle_hips, idle_start, idle_len, idle_names = [], [], [], [], []
    for s in (s for s in sources if s.kind == "idle"):
        seg = (0, s.clip.num_frames - 1) if s.clip.num_frames / s.clip.fps < 15 else stationary_segment(s.clip)
        if seg is None:
            log(f"[library] idle {s.style}: no stationary stretch")
            continue
        a, b = seg
        n = max(2, int(round((b - a) / s.clip.fps * fps)))
        tr = C.track(s.clip, smooth_s=2.0)
        loop = rt(s.clip)(C.in_place(s.clip, tr, a, b, n=n))
        if s.clip.skel.profile == "mixamo":
            relax_hands(loop)
        idle_start.append(sum(idle_len))
        idle_len.append(n)
        idle_rot.append(loop.rot)
        idle_hips.append(loop.trans[:, h])
        idle_names.append(s.style)
        log(f"[library] idle {s.style}: {n / fps:.1f} s")
    legs = np.array([[target.roles[f"{r}_{s}"] for r in ("thigh", "calf", "foot")] for s in SIDES])
    hands = np.array([[target.roles.get(f"{r}_{s}", -1) for r in ("hand", "middle1", "index1", "pinky1")] for s in SIDES])
    return Library(
        joints=list(target.names), parents=target.parents, legs=legs, hands=hands, hips=h, rest_rot=target.rest, rest_trans=target.offsets, frame=target.frame,
        unit=target.unit, cycle_rot=np.stack(cyc_rot).astype(np.float32), cycle_hips=np.stack(cyc_hips).astype(np.float32),
        cycle_speed=np.array(cyc_speed), cycle_duration=np.array(cyc_dur),
        layer_rot=(np.stack(lay_rot) if lay_rot else np.zeros((0, N_PHASES, target.num_joints, 4))).astype(np.float32),
        layer_names=lay_names, upper=upper_mask(target),
        idle_rot=np.concatenate(idle_rot).astype(np.float32), idle_hips=np.concatenate(idle_hips).astype(np.float32),
        idle_start=np.array(idle_start), idle_length=np.array(idle_len), idle_names=idle_names, idle_fps=fps,
        stand_rot=stand_rot.astype(np.float32), stand_hips=stand_hips.astype(np.float32),
        meta={"profile": target.profile, "height": target.height()},
    )
