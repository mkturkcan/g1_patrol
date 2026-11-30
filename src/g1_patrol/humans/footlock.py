"""Foot locking: a foot that the animation puts down stays where it landed in the world until the animation lifts it,
the leg reaching it by two-joint inverse kinematics (hip and knee), so that feet do not slide when the pedestrian's
speed or direction changes during a step (numpy; vectorized over characters).
"""

from __future__ import annotations

import numpy as np

from . import quat as Q

LOCK_HEIGHT = 0.02
"""A foot (ankle joint) within this height (m) above its rest height and slower than :data:`LOCK_SPEED` is put down."""
LOCK_SPEED = 0.5
RELEASE_HEIGHT = 0.035
"""A locked foot is released when the animation lifts its ankle this high above its rest height ..."""
RELEASE_DISTANCE = 0.15
"""... or when the animated foot is this far (m) from where it was locked."""
ENGAGE_S, RELEASE_S = 0.06, 0.15
"""Blend times (s) into and out of a lock."""


def _two_joint_ik(a, b, c, t, a_gr, b_gr, a_lr, b_lr, bend_hint):
    """Local rotations of the hip (``a_lr``) and knee (``b_lr``) that put the ankle at ``t``: positions ``a`` (hip),
    ``b`` (knee), ``c`` (ankle), global rotations ``a_gr``, ``b_gr`` (all (n, ...)), keeping the leg's bending plane
    (``bend_hint``: an axis for nearly straight legs). After D. Holden, "Simple Two Joint IK"."""
    eps = 1e-4
    lab = np.linalg.norm(b - a, axis=-1)
    lcb = np.linalg.norm(b - c, axis=-1)
    lat = np.clip(np.linalg.norm(t - a, axis=-1), eps, lab + lcb - eps)

    def unit(v):
        return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)

    def ang(u, v):
        return np.arccos(np.clip((unit(u) * unit(v)).sum(-1), -1.0, 1.0))

    ac_ab_0 = ang(c - a, b - a)
    ba_bc_0 = ang(a - b, c - b)
    ac_at_0 = ang(c - a, t - a)
    ac_ab_1 = np.arccos(np.clip((lcb**2 - lab**2 - lat**2) / (-2 * lab * lat), -1.0, 1.0))
    ba_bc_1 = np.arccos(np.clip((lat**2 - lab**2 - lcb**2) / (-2 * lab * lcb), -1.0, 1.0))
    axis0 = np.cross(c - a, b - a)
    weak = np.linalg.norm(axis0, axis=-1, keepdims=True) < 1e-3
    axis0 = unit(np.where(weak, bend_hint, axis0))
    axis1 = np.cross(c - a, t - a)
    axis1 = unit(np.where(np.linalg.norm(axis1, axis=-1, keepdims=True) < 1e-9, axis0, axis1))
    r0 = Q.from_axis_angle(Q.rotate(Q.conj(a_gr), axis0), ac_ab_1 - ac_ab_0)
    r1 = Q.from_axis_angle(Q.rotate(Q.conj(b_gr), axis0), ba_bc_1 - ba_bc_0)
    r2 = Q.from_axis_angle(Q.rotate(Q.conj(a_gr), axis1), ac_at_0)
    # (the bends within the leg's plane first, then the swing of the whole leg onto the target)
    return Q.mul(a_lr, Q.mul(r2, r0)), Q.mul(b_lr, r1)


class FootLock:
    """Foot locking for ``n`` characters of a library's skeleton."""

    def __init__(self, lib, n: int):
        self.lib, self.parents, self.n = lib, np.asarray(lib.parents), n
        self.legs = [tuple(int(j) for j in leg) for leg in lib.legs]  # (thigh, calf, foot) left, right
        needed = set()
        for leg in self.legs:
            for j in leg:
                while j >= 0:
                    needed.add(j)
                    j = int(self.parents[j])
        self.chain = sorted(needed)  # (parents precede children)
        # rest heights of the ankles above the lowest foot point, in the canonical frame
        g, p = self._fk(lib.rest_rot[None].astype(np.float64), lib.rest_trans[None].astype(np.float64))
        can = Q.rotate(np.broadcast_to(lib.frame, p.shape[:-1] + (4,)), p) * lib.unit
        self.rest_z = np.array([can[0, leg[2], 2] for leg in self.legs])
        self.locked = np.zeros((n, 2), dtype=bool)
        self.lock_pos = np.zeros((n, 2, 3))
        self.alpha = np.zeros((n, 2))
        self.prev = np.full((n, 2, 3), np.nan)

    def _fk(self, rot, trans):
        """Global rotations and positions (native frame and units) of the leg chains' joints."""
        n = rot.shape[0]
        J = rot.shape[1]
        g = np.zeros((n, J, 4))
        p = np.zeros((n, J, 3))
        for j in self.chain:
            par = self.parents[j]
            if par < 0:
                g[:, j], p[:, j] = rot[:, j], trans[:, j]
            else:
                g[:, j] = Q.mul(g[:, par], rot[:, j])
                p[:, j] = p[:, par] + Q.rotate(g[:, par], trans[:, j])
        return g, p

    def reset(self, ids):
        self.locked[ids] = False
        self.alpha[ids] = 0.0
        self.prev[ids] = np.nan

    def apply(self, rot, trans, yaw, pos, ground, dt: float, active):
        """Lock the feet of the poses ``rot`` (n, J, 4; modified and returned) with local translations ``trans``, for
        characters facing ``yaw`` at ``pos`` (n, 2) on ``ground`` (n,)."""
        lib = self.lib
        act = np.asarray(active, dtype=bool)
        self.reset(~act)
        g, p = self._fk(rot, trans)
        # native -> world: canonical frame, then the character's facing and position
        frame = np.broadcast_to(lib.frame, (self.n, 4))
        turn = Q.mul(Q.from_yaw(np.nan_to_num(yaw)), frame)
        origin = np.concatenate([pos, ground[:, None]], -1)

        def to_world(x):
            return Q.rotate(turn, x * lib.unit) + origin

        def to_native(x):
            return Q.rotate(Q.conj(turn), x - origin) / lib.unit

        hint = Q.rotate(Q.conj(frame), np.broadcast_to(np.array([0.0, -1.0, 0.0]), (self.n, 3)))  # knees bend forward
        for side, (th, ca, fo) in enumerate(self.legs):
            ankle_w = to_world(p[:, fo])
            height = (Q.rotate(frame, p[:, fo]) * lib.unit)[:, 2]  # above the character's ground, canonical
            speed = np.linalg.norm(ankle_w[:, :2] - self.prev[:, side, :2], axis=-1) / dt
            speed = np.where(np.isnan(speed), np.inf, speed)
            self.prev[:, side] = ankle_w
            down = act & (height < self.rest_z[side] + LOCK_HEIGHT) & (speed < LOCK_SPEED)
            far = np.linalg.norm(ankle_w - self.lock_pos[:, side], axis=-1) > RELEASE_DISTANCE
            lifted = height > self.rest_z[side] + RELEASE_HEIGHT
            release = self.locked[:, side] & (lifted | far | ~act)
            engage = ~self.locked[:, side] & down & (self.alpha[:, side] < 0.05)
            self.locked[:, side] &= ~release
            self.lock_pos[engage, side] = ankle_w[engage]
            self.locked[:, side] |= engage
            self.alpha[:, side] = np.where(self.locked[:, side], np.minimum(1.0, self.alpha[:, side] + dt / ENGAGE_S),
                                           np.maximum(0.0, self.alpha[:, side] - dt / RELEASE_S))
            w = self.alpha[:, side]
            sel = act & (w > 0)
            if not sel.any():
                continue
            target_w = (1 - w[:, None]) * ankle_w + w[:, None] * self.lock_pos[:, side]
            target = to_native(target_w)
            i = np.flatnonzero(sel)
            foot_g = g[i, fo].copy()
            new_th, new_ca = _two_joint_ik(p[i, th], p[i, ca], p[i, fo], target[i], g[i, th], g[i, ca],
                                           rot[i, th], rot[i, ca], hint[i])
            rot[i, th], rot[i, ca] = new_th, new_ca
            # the foot keeps its animated world orientation
            par_th = self.parents[th]
            g_th = Q.mul(g[i, par_th], new_th) if par_th >= 0 else new_th
            g_ca = Q.mul(g_th, new_ca)
            rot[i, fo] = Q.mul(Q.conj(g_ca), foot_g)
        return rot
