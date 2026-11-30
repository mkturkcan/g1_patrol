"""Gait cycles from walking recordings: the walking direction, heel strikes, cycles from one left heel strike to the
next, and their in-place, loopable versions resampled by phase (offline; numpy only).

A cycle's in-place pose keeps everything but the progression along the walking direction: the hips' sway, bob and
pelvic rotation stay, relative to a frame that moves along the smoothed hips trajectory and turns with it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from . import quat as Q
from .io import Clip


def smooth(x: np.ndarray, sigma: float) -> np.ndarray:
    """Gaussian smoothing along axis 0 (``sigma`` in samples), edges padded by reflection."""
    if sigma <= 0:
        return x.copy()
    r = int(math.ceil(3 * sigma))
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    k /= k.sum()
    flat = x.reshape(len(x), -1)
    pad = np.pad(flat, [(r, r), (0, 0)], mode="reflect" if len(x) > r else "edge")
    out = np.stack([np.convolve(pad[:, i], k, mode="valid") for i in range(flat.shape[1])], -1)
    return out.reshape(x.shape)


@dataclass
class Track:
    """The walking frame of a clip: smoothed hips position (x, y), heading (rad) and speed (m/s) per frame, in the
    canonical frame."""

    center: np.ndarray
    heading: np.ndarray
    speed: np.ndarray
    hips: np.ndarray
    """(F, 3) hips positions."""
    pos: np.ndarray
    """(F, J, 3) joint positions."""
    rot: np.ndarray
    """(F, J, 4) joint world rotations."""


def track(clip: Clip, smooth_s: float = 0.4) -> Track:
    g, p = clip.global_canonical()
    hips = p[:, clip.skel.roles["hips"]]
    center = smooth(hips[:, :2], smooth_s * clip.fps)
    vel = np.gradient(center, axis=0) * clip.fps
    speed = np.linalg.norm(vel, axis=-1)
    # heading: the direction of travel where moving, else the hips' facing (relative to the rest pose's +x)
    face = Q.yaw(Q.mul(g[:, clip.skel.roles["hips"]], Q.conj(clip.skel.canonical(*clip.skel.rest_global())[0][clip.skel.roles["hips"]])))
    travel = np.arctan2(vel[:, 1], vel[:, 0])
    heading = np.where(speed > 0.25, travel, face)
    heading = np.unwrap(heading)
    heading = smooth(heading[:, None], smooth_s * clip.fps)[:, 0]
    return Track(center, heading, speed, hips, p, g)


def heel_strikes(clip: Clip, tr: Track, side: str = "l", min_gap_s: float = 0.6) -> np.ndarray:
    """Frames where the foot of ``side`` is furthest ahead of the hips along the heading (heel strikes)."""
    foot = tr.pos[:, clip.skel.roles[f"foot_{side}"]]
    d = np.stack([np.cos(tr.heading), np.sin(tr.heading)], -1)
    ahead = ((foot[:, :2] - tr.hips[:, :2]) * d).sum(-1)
    ahead = smooth(ahead[:, None], 0.03 * clip.fps)[:, 0]
    gap = int(min_gap_s * clip.fps)
    peaks = [i for i in range(1, len(ahead) - 1) if ahead[i] >= ahead[i - 1] and ahead[i] > ahead[i + 1] and ahead[i] > 0.05]
    out = []
    for i in peaks:  # keep the larger of peaks closer than the gap
        if out and i - out[-1] < gap:
            if ahead[i] > ahead[out[-1]]:
                out[-1] = i
        else:
            out.append(i)
    return np.array(out, dtype=np.int64)


@dataclass
class Cycle:
    """One gait cycle (frames ``a``..``b``, left heel strike to left heel strike) of a clip."""

    a: int
    b: int
    duration: float
    speed: float
    """Mean speed along the walking direction (m/s)."""
    turn: float
    """Change of heading over the cycle (rad)."""
    right: float
    """Phase (0..1) of the right heel strike within the cycle."""
    closure: float = 0.0
    """Pose mismatch between the cycle's ends (mean joint position difference, m), before looping."""


def find_cycles(clip: Clip, tr: Track | None = None) -> list[Cycle]:
    tr = tr or track(clip)
    left = heel_strikes(clip, tr, "l")
    right = heel_strikes(clip, tr, "r")
    out = []
    for a, b in zip(left[:-1], left[1:]):
        dur = (b - a) / clip.fps
        if not 0.7 < dur < 2.0:
            continue
        r = right[(right > a) & (right < b)]
        if len(r) != 1:
            continue
        disp = np.linalg.norm(tr.center[b] - tr.center[a])
        out.append(Cycle(int(a), int(b), dur, disp / dur, float(tr.heading[b] - tr.heading[a]), float((r[0] - a) / (b - a))))
    return out


def in_place(clip: Clip, tr: Track, a: int, b: int, n: int = 64, close: bool = True, steady: bool = False) -> Clip:
    """Frames ``a``..``b`` of ``clip`` as a loop of ``n`` phase samples, in place: the hips' world transform taken
    relative to the walking frame (``tr``; with ``steady``, the frame moves at constant velocity and turn rate from
    its position and heading at ``a`` to those at ``b``), which is rotated to +x. With ``close``, the pose difference
    between the ends is spread over the cycle so that it loops."""
    skel = clip.skel
    h = skel.roles["hips"]
    frames = np.linspace(a, b, n + 1)
    i0 = np.floor(frames).astype(int).clip(0, clip.num_frames - 1)
    i1 = (i0 + 1).clip(0, clip.num_frames - 1)
    w = frames - i0
    rot = Q.nlerp(clip.rot[i0], clip.rot[i1], np.broadcast_to(w[:, None], (n + 1, skel.num_joints)))
    trans = (1 - w)[:, None, None] * clip.trans[i0] + w[:, None, None] * clip.trans[i1]
    g, p = skel.canonical(*skel.fk(rot, trans))
    if steady:
        u = np.linspace(0.0, 1.0, n + 1)
        center = (1 - u)[:, None] * tr.center[a] + u[:, None] * tr.center[b]
        heading = (1 - u) * tr.heading[a] + u * tr.heading[b]
    else:
        center = (1 - w)[:, None] * tr.center[i0] + w[:, None] * tr.center[i1]
        heading = (1 - w) * tr.heading[i0] + w * tr.heading[i1]
    # hips relative to the walking frame
    unturn = Q.from_yaw(-heading)
    rel = p[:, h].copy()
    rel[:, :2] -= center
    rel = Q.rotate(unturn, rel)
    g_h = Q.mul(unturn, g[:, h])
    if close:  # spread the end-to-start difference of the hips and of every local rotation linearly over the cycle
        ramp = np.linspace(0.0, 1.0, n + 1)
        rel = rel - ramp[:, None] * (rel[-1] - rel[0])
        g_h = Q.slerp(g_h, Q.mul(g_h, Q.mul(Q.conj(g_h[-1]), g_h[0])[None].repeat(n + 1, 0)), ramp)
        fix = Q.mul(Q.conj(rot[-1]), rot[0])  # (J, 4): what takes the last frame's local rotations to the first's
        rot = Q.mul(rot, Q.slerp(np.broadcast_to(Q.IDENTITY, fix.shape), fix, ramp[:, None].repeat(skel.num_joints, 1)))
    # the hips' ancestors (e.g. a root joint carrying the clip's trajectory) at rest, the root at the origin
    k = skel.parents[h]
    while k >= 0:
        rot[:, k] = skel.rest[k]
        trans[:, k] = 0.0 if skel.parents[k] < 0 else skel.offsets[k]
        k = skel.parents[k]
    # write the hips' new world transform back as local transforms
    rot, trans = set_world(skel, rot, trans, h, g_h, rel)
    return Clip(skel, rot[:n], trans[:n], n / ((b - a) / clip.fps), clip.name)


def set_world(skel, rot: np.ndarray, trans: np.ndarray, j: int, g_can: np.ndarray, p_can: np.ndarray):
    """Local rotations/translations with joint ``j`` given the canonical world rotation ``g_can`` and position
    ``p_can`` (its ancestors keep their local transforms)."""
    rot, trans = rot.copy(), trans.copy()
    g, p = skel.fk(rot, trans)
    f = skel.frame
    g_nat = Q.mul(np.broadcast_to(Q.conj(f), g_can.shape), g_can)
    p_nat = Q.rotate(np.broadcast_to(Q.conj(f), g_can.shape), p_can) / skel.unit
    par = skel.parents[j]
    if par < 0:
        rot[:, j], trans[:, j] = g_nat, p_nat
    else:
        rot[:, j] = Q.mul(Q.conj(g[:, par]), g_nat)
        trans[:, j] = Q.rotate(Q.conj(g[:, par]), p_nat - p[:, par])
    return rot, trans


def stance_speeds(loop: Clip, duration: float) -> tuple[float, float]:
    """Backward speed (m/s) of the left and right foot through their stance (lowest 35% of the foot's height) in an
    in-place cycle of ``duration`` seconds: the ground speed at which that cycle's feet do not slide."""
    g, p = loop.global_canonical()
    dt = duration / loop.num_frames
    out = []
    for side in ("l", "r"):
        v = []
        for role in ("foot", "toe"):
            j = loop.skel.roles[f"{role}_{side}"]
            x, z = p[:, j, 0], p[:, j, 2]
            vx = (np.roll(x, -1) - x) / dt
            v.append(-np.median(vx[z <= np.percentile(z, 35)]))
        out.append(float(np.mean(v)))
    return out[0], out[1]
