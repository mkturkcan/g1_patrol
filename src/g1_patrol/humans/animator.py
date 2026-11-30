"""The locomotion animator: poses characters of one motion library for the simulated pedestrians they stand in for
(numpy only; vectorized over characters).

Each character's pose follows its pedestrian's smoothed velocity:

* **Facing** turns towards the direction of travel at a limited rate; a sharp turn or a reversal is taken quickly, with
  small steps, instead of a pivot on the spot or a backward walk.
* **Gait**: the two gait cycles nearest the speed along the facing are blended phase by phase, and the cycle's duration
  is the blended stride over the speed, so that the feet move with the ground (cadence and stride both grow with
  speed, as in people). Below the slowest cycle the strides shorten towards the idle pose.
* **Style**: a character may carry a style's upper body (phone, hands in pockets, arms folded, ...) over its gait and
  stands in the matching idle.
* **Idle**: standing people loop an idle (weight shifts, looking around, on the phone).

The character's root follows its pedestrian's simulated position exactly; only the pose and facing are animated.
"""

from __future__ import annotations

import math

import numpy as np

from . import quat as Q
from .footlock import FootLock
from .library import Library

TURN_RATE = math.radians(220.0)
"""Fastest turn (rad/s) of a walking character's facing ..."""
QUICK_TURN, REVERSAL_RATE = math.radians(45.0), math.radians(720.0)
"""... rising from ``QUICK_TURN`` off the facing (a sudden change of direction) to ``REVERSAL_RATE`` for a reversal, so
that a character never walks backwards for more than a moment."""
TURN_GAIN = 7.0
"""Facing error (rad) closed per second while within the rate limit."""
SPOT_TURN, SPOT_END = math.radians(70.0), math.radians(20.0)
"""A facing error above which a character turns with small steps (whatever its speed), until within ``SPOT_END``."""
LOOK_RANGE, LOOK_FIELD = 5.0, math.radians(110.0)
"""A character looks at its target (the robot) within this distance (m) and this angle off its facing ..."""
LOOK_YAW, LOOK_PITCH, LOOK_TAU = math.radians(70.0), math.radians(25.0), 0.3
"""... turning its head (neck and head joints) at most this far, settling with this time constant (s)."""
JUMP = 1.0
"""A pedestrian that moves further than this (m) in one update was moved (respawned): its character starts afresh."""
VEL_TAU = 0.25
"""Time constant (s) of the velocity smoothing that turns the facing (not the position)."""
GAIT_TAU = 0.05
"""Time constant (s) of the smoothing of the speed that sets the gait: short, so that the feet keep up with the
ground (the pedestrian's position is not smoothed)."""


def _wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


class Animator:
    """Characters ``0..n-1`` of one library. ``layers``: per character, the index of its style layer (-1: none);
    ``idles``: its idle clip; ``stride``: per character factor on stride length (people's steps differ)."""

    def __init__(self, lib: Library, n: int, rng: np.random.Generator, layers=None, idles=None, stride=None,
                 foot_lock: bool = True):
        self.lib, self.n = lib, n
        self.footlock = FootLock(lib, n) if foot_lock else None
        self.layer = np.full(n, -1) if layers is None else np.asarray(layers)
        self.idle = rng.integers(len(lib.idle_names), size=n) if idles is None else np.asarray(idles)
        self.stride = rng.uniform(0.94, 1.06, n) if stride is None else np.asarray(stride)
        self.phase = rng.uniform(size=n)
        self.idle_t = rng.uniform(0.0, 30.0, n)
        self.yaw = np.full(n, np.nan)
        self.vel = np.zeros((n, 2))
        self.gait_vel = np.zeros((n, 2))
        self.pos = np.full((n, 2), np.inf)
        self.walk = np.zeros(n)  # 0: idle pose .. 1: full gait
        self.spot = np.zeros(n, dtype=bool)  # turning on the spot
        self.speeds = lib.cycle_speed.astype(np.float64)
        self.durations = lib.cycle_duration.astype(np.float64)
        self.strides = self.speeds * self.durations
        self.base_trans = np.broadcast_to(lib.rest_trans.astype(np.float32), (n,) + lib.rest_trans.shape).copy()
        self.look = np.zeros((n, 3))  # (weight, yaw, pitch) of the head turn towards the target
        try:  # the neck chain and head, whose shares of a head turn grow towards the head
            from .skeleton import detect_roles

            roles = detect_roles(lib.joints)[1]
            chain = list(roles.get("neck", [])) + [roles["head"]]
            self.look_joints = np.array(chain)
            self.look_share = np.linspace(1.0 / len(chain), 1.0, len(chain)) ** 1.5
        except (ValueError, KeyError):
            self.look_joints = None

    def reset(self, ids, yaw, vel=None):
        """Characters ``ids`` (re)appear facing ``yaw``."""
        self.yaw[ids] = yaw
        self.vel[ids] = 0.0 if vel is None else vel
        self.gait_vel[ids] = self.vel[ids]
        self.spot[ids] = False
        self.walk[ids] = np.clip(np.linalg.norm(self.vel[ids], axis=-1) / max(self.speeds[0], 1e-3), 0.0, 1.0)

    def update(self, dt: float, vel: np.ndarray, active: np.ndarray, pos: np.ndarray | None = None,
               ground: np.ndarray | None = None, look_at: np.ndarray | None = None):
        """Advance the characters by ``dt`` seconds for pedestrian velocities ``vel`` (n, 2; world frame) and return
        local joint rotations (n, J, 4; w, x, y, z), hips translations (n, 3) and facings (n,) of the ``active`` ones
        (others are returned unchanged and should be hidden). With the pedestrians' positions ``pos`` (n, 2) and
        ``ground`` heights (n,), the feet are locked to the ground while down (:mod:`.footlock`), and characters with a
        ``look_at`` point (n, 3, world; nan: none) in front of them and near turn their head towards it."""
        lib = self.lib
        act = np.asarray(active, dtype=bool)
        if pos is not None:  # respawned pedestrians (moved too far in one update) start afresh
            jump = act & (np.linalg.norm(pos - self.pos, axis=-1) > JUMP)
            self.yaw[jump] = np.nan
            if self.footlock is not None:
                self.footlock.reset(jump)
            self.pos = np.where(act[:, None], pos, self.pos)
        new = act & np.isnan(self.yaw)
        if new.any():  # appearing: face the direction of travel
            v = vel[new]
            self.reset(np.flatnonzero(new), np.arctan2(v[:, 1], v[:, 0]), v)
        a = 1.0 - math.exp(-dt / VEL_TAU)
        self.vel[act] += (vel[act] - self.vel[act]) * a
        a = 1.0 - math.exp(-dt / GAIT_TAU) if GAIT_TAU > 0 else 1.0
        self.gait_vel[act] += (vel[act] - self.gait_vel[act]) * a
        speed = np.linalg.norm(self.vel, axis=-1)
        # facing
        want = np.where(speed > 0.12, np.arctan2(self.vel[:, 1], self.vel[:, 0]), self.yaw)
        # slow motion backwards (a pedestrian shuffling back): turn towards it too, rather than step back
        raw = np.linalg.norm(vel, axis=-1)
        back = (raw > 0.03) & ((vel * np.stack([np.cos(self.yaw), np.sin(self.yaw)], -1)).sum(-1) < -0.02)
        want = np.where(back & (speed <= 0.12), np.arctan2(vel[:, 1], vel[:, 0]), want)
        err = _wrap(want - self.yaw)
        self.spot = act & np.where(self.spot, np.abs(err) > SPOT_END, np.abs(err) > SPOT_TURN)
        quick = np.clip((np.abs(err) - QUICK_TURN) / (np.pi - QUICK_TURN), 0.0, 1.0)
        rate = TURN_RATE + quick * (REVERSAL_RATE - TURN_RATE)
        step = np.clip(err * min(1.0, TURN_GAIN * dt), -rate * dt, rate * dt)
        self.yaw = np.where(act, _wrap(self.yaw + step), self.yaw)
        # gait along the facing
        fwd = np.stack([np.cos(self.yaw), np.sin(self.yaw)], -1)
        u = np.maximum(0.0, (self.gait_vel * fwd).sum(-1))
        u = np.where(self.spot, np.maximum(u, 0.35 * self.speeds[0]), u)  # small steps while turning sharply
        sp = self.speeds[None, :] * self.stride[:, None]  # this character's cycle speeds (n, K)
        K = len(self.speeds)
        k = np.clip((u[:, None] >= sp).sum(-1) - 1, 0, K - 1)  # cycle at or below the speed
        k2 = np.minimum(k + 1, K - 1)
        lo, hi = sp[np.arange(self.n), k], sp[np.arange(self.n), k2]
        w = np.where(k2 > k, np.clip((u - lo) / np.maximum(hi - lo, 1e-6), 0.0, 1.0), 0.0)
        stride = (1 - w) * self.strides[k] * self.stride + w * self.strides[k2] * self.stride
        x = u / np.maximum(sp[:, 0], 1e-6)  # below the slowest cycle: shorter, slower steps
        slow = x < 1.0
        amp = np.where(slow, 1.4 * x / (1.0 + 0.4 * x), 1.0)
        duration = np.where(slow, self.durations[0] * (1.0 + 0.4 * (1.0 - amp)), stride / np.maximum(u, 1e-6))
        duration = np.maximum(duration, 0.75 * self.durations[-1])  # (beyond the fastest cycle the feet slide)
        moving = amp > 0.02
        self.phase = np.where(act & moving, (self.phase + dt / duration) % 1.0, self.phase)
        self.walk = np.where(act, amp, self.walk)
        self.idle_t = np.where(act, self.idle_t + dt, self.idle_t)
        # poses
        rot, hips = self._cycles(k, k2, w)
        lay = self.layer >= 0
        if lay.any():
            lr = self._sample(lib.layer_rot, self.layer[lay], self.phase[lay])
            m = lib.upper
            rot[np.ix_(np.flatnonzero(lay), np.flatnonzero(m))] = lr[:, m]
        irot, ihips = self._idle()
        wt = self.walk[:, None]
        rot = Q.nlerp(irot, rot, np.broadcast_to(wt, rot.shape[:-1]))
        hips = (1 - wt) * ihips + wt * hips
        if self.look_joints is not None and pos is not None:
            rot = self._look(rot, hips, look_at, pos, ground, act, dt)
        yaw = self.yaw.copy()
        if self.footlock is not None and pos is not None:
            trans = self.translations(hips).astype(np.float64)
            rot = self.footlock.apply(rot, trans, yaw, pos, np.zeros(self.n) if ground is None else ground, dt, act)
        self.yaw[~act] = np.nan  # (a pedestrian that leaves is set up afresh when it reappears)
        return rot, hips, yaw

    def _look(self, rot, hips, look_at, pos, ground, act, dt):
        """Turn the heads of characters whose ``look_at`` point is near and in front of them towards it."""
        lib = self.lib
        n = self.n
        ground = np.zeros(n) if ground is None else ground
        want = np.zeros((n, 3))
        if look_at is not None:
            head = self.look_joints[-1]
            g, p = chain_fk(lib.parents, rot, self.translations(hips).astype(np.float64), [head])
            frame = np.broadcast_to(lib.frame, (n, 4))
            turn = Q.mul(Q.from_yaw(np.nan_to_num(self.yaw)), frame)
            eye = Q.rotate(turn, p[:, head] * lib.unit) + np.concatenate([pos, ground[:, None]], -1)
            d = look_at - eye
            dist = np.linalg.norm(d[:, :2], axis=-1)
            rel = _wrap(np.arctan2(d[:, 1], d[:, 0]) - self.yaw)
            ok = act & np.isfinite(dist) & (dist < LOOK_RANGE) & (np.abs(rel) < LOOK_FIELD) & (dist > 0.3)
            want = np.stack([ok.astype(float), np.clip(np.nan_to_num(rel), -LOOK_YAW, LOOK_YAW),
                             np.clip(np.arctan2(np.nan_to_num(d[:, 2]), np.maximum(dist, 1e-6)), -LOOK_PITCH, LOOK_PITCH)], -1)
            want[:, 1:] *= want[:, :1]
        a = 1.0 - math.exp(-dt / LOOK_TAU)
        self.look += (want - self.look) * a
        self.look[~act] = 0.0
        sel = np.flatnonzero(self.look[:, 0] > 0.01)
        if not len(sel):
            return rot
        # rotations about the character's up and left axes (its native frame), shared along the neck to the head
        up = Q.rotate(Q.conj(lib.frame), np.array([0.0, 0.0, 1.0]))
        left = Q.rotate(Q.conj(lib.frame), np.array([0.0, 1.0, 0.0]))
        trans = self.translations(hips).astype(np.float64)
        g, _ = chain_fk(lib.parents, rot[sel], trans[sel], self.look_joints)
        yaw, pitch = self.look[sel, 1], self.look[sel, 2]
        new_g = {}
        for j, share in zip(self.look_joints, self.look_share):
            delta = Q.mul(Q.from_axis_angle(np.broadcast_to(up, (len(sel), 3)), share * yaw),
                          Q.from_axis_angle(np.broadcast_to(left, (len(sel), 3)), -share * pitch))
            par = lib.parents[j]
            parent_g = new_g.get(par, g[:, par])
            new_g[j] = Q.mul(delta, g[:, j])
            rot[sel, j] = Q.mul(Q.conj(parent_g), new_g[j])
        return rot

    def _sample(self, table: np.ndarray, which: np.ndarray, phase: np.ndarray) -> np.ndarray:
        n = table.shape[1]
        f = phase * n
        i0 = np.floor(f).astype(int) % n
        i1 = (i0 + 1) % n
        t = (f - np.floor(f))[:, None]
        a, b = table[which, i0].astype(np.float64), table[which, i1].astype(np.float64)
        return Q.nlerp(a, b, np.broadcast_to(t, a.shape[:-1]))

    def _cycles(self, k, k2, w):
        lib = self.lib
        a = self._sample(lib.cycle_rot, k, self.phase)
        b = self._sample(lib.cycle_rot, k2, self.phase)
        rot = Q.nlerp(a, b, np.broadcast_to(w[:, None], a.shape[:-1]))
        n = lib.cycle_hips.shape[1]
        f = self.phase * n
        i0 = np.floor(f).astype(int) % n
        i1 = (i0 + 1) % n
        t = (f - np.floor(f))[:, None]
        ha = (1 - t) * lib.cycle_hips[k, i0] + t * lib.cycle_hips[k, i1]
        hb = (1 - t) * lib.cycle_hips[k2, i0] + t * lib.cycle_hips[k2, i1]
        return rot, (1 - w[:, None]) * ha + w[:, None] * hb

    def _idle(self):
        lib = self.lib
        start, length = lib.idle_start[self.idle], lib.idle_length[self.idle]
        f = (self.idle_t * lib.idle_fps) % length
        i0 = np.floor(f).astype(int)
        i1 = (i0 + 1) % length
        t = (f - i0)[:, None]
        a, b = lib.idle_rot[start + i0].astype(np.float64), lib.idle_rot[start + i1].astype(np.float64)
        rot = Q.nlerp(a, b, np.broadcast_to(t, a.shape[:-1]))
        hips = (1 - t) * lib.idle_hips[start + i0] + t * lib.idle_hips[start + i1]
        return rot, hips

    def translations(self, hips: np.ndarray) -> np.ndarray:
        """Local translations of every joint (rest offsets, the hips from the pose)."""
        out = self.base_trans
        out[:, self.lib.hips] = hips
        return out


def chain_fk(parents: np.ndarray, rot: np.ndarray, trans: np.ndarray, joints) -> tuple[np.ndarray, np.ndarray]:
    """Global rotations and positions (n, J, ...; native frame and units) of ``joints`` and their ancestors (others are
    left at zero) for local rotations ``rot`` (n, J, 4) and translations ``trans`` (n, J, 3)."""
    needed = set()
    for j in joints:
        while j >= 0 and j not in needed:
            needed.add(int(j))
            j = int(parents[j])
    n, J = rot.shape[:2]
    g, p = np.zeros((n, J, 4)), np.zeros((n, J, 3))
    for j in sorted(needed):
        par = parents[j]
        if par < 0:
            g[:, j], p[:, j] = rot[:, j], trans[:, j]
        else:
            g[:, j] = Q.mul(g[:, par], rot[:, j])
            p[:, j] = p[:, par] + Q.rotate(g[:, par], trans[:, j])
    return g, p
