"""Quaternion helpers in (w, x, y, z) order, vectorized over leading dimensions.

USD's ``Vt.QuatfArray`` converts to and from numpy as (x, y, z, w): use :func:`from_xyzw` / :func:`to_xyzw` at that
boundary.
"""

from __future__ import annotations

import numpy as np

IDENTITY = np.array([1.0, 0.0, 0.0, 0.0])


def normalize(q: np.ndarray) -> np.ndarray:
    return q / np.linalg.norm(q, axis=-1, keepdims=True)


def mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Hamilton product ``a * b`` (``b`` applied first)."""
    aw, ax, ay, az = np.moveaxis(a, -1, 0)
    bw, bx, by, bz = np.moveaxis(b, -1, 0)
    return np.stack([aw * bw - ax * bx - ay * by - az * bz,
                     aw * bx + ax * bw + ay * bz - az * by,
                     aw * by - ax * bz + ay * bw + az * bx,
                     aw * bz + ax * by - ay * bx + az * bw], axis=-1)  # fmt: skip


def conj(q: np.ndarray) -> np.ndarray:
    """Inverse of a unit quaternion."""
    return q * np.array([1.0, -1.0, -1.0, -1.0])


def rotate(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Rotate vectors ``v`` (..., 3) by unit quaternions ``q`` (..., 4)."""
    u, w = q[..., 1:], q[..., :1]
    t = 2.0 * np.cross(u, v)
    return v + w * t + np.cross(u, t)


def from_axis_angle(axis: np.ndarray, angle: np.ndarray) -> np.ndarray:
    axis = np.asarray(axis, dtype=np.float64)
    axis = axis / np.linalg.norm(axis, axis=-1, keepdims=True)
    half = 0.5 * np.asarray(angle, dtype=np.float64)[..., None]
    return np.concatenate([np.cos(half), np.sin(half) * axis], axis=-1)


def from_matrix(m: np.ndarray) -> np.ndarray:
    """Quaternion of rotation matrices (..., 3, 3) acting on column vectors."""
    m = np.asarray(m, dtype=np.float64)
    tr = m[..., 0, 0] + m[..., 1, 1] + m[..., 2, 2]
    cand = np.stack([
        np.stack([1 + tr, m[..., 2, 1] - m[..., 1, 2], m[..., 0, 2] - m[..., 2, 0], m[..., 1, 0] - m[..., 0, 1]], -1),
        np.stack([m[..., 2, 1] - m[..., 1, 2], 1 + m[..., 0, 0] - m[..., 1, 1] - m[..., 2, 2], m[..., 0, 1] + m[..., 1, 0], m[..., 0, 2] + m[..., 2, 0]], -1),
        np.stack([m[..., 0, 2] - m[..., 2, 0], m[..., 0, 1] + m[..., 1, 0], 1 - m[..., 0, 0] + m[..., 1, 1] - m[..., 2, 2], m[..., 1, 2] + m[..., 2, 1]], -1),
        np.stack([m[..., 1, 0] - m[..., 0, 1], m[..., 0, 2] + m[..., 2, 0], m[..., 1, 2] + m[..., 2, 1], 1 - m[..., 0, 0] - m[..., 1, 1] + m[..., 2, 2]], -1),
    ], axis=-2)  # fmt: skip
    pick = np.stack([tr, m[..., 0, 0], m[..., 1, 1], m[..., 2, 2]], -1).argmax(-1)
    q = np.take_along_axis(cand, pick[..., None, None], axis=-2)[..., 0, :]
    q = normalize(q)
    return np.where(q[..., :1] < 0, -q, q)


def to_matrix(q: np.ndarray) -> np.ndarray:
    w, x, y, z = np.moveaxis(q, -1, 0)
    return np.stack([
        np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1),
        np.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1),
        np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1),
    ], axis=-2)  # fmt: skip


def between(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Shortest-arc rotation taking directions ``u`` to ``v``."""
    u = u / np.linalg.norm(u, axis=-1, keepdims=True)
    v = v / np.linalg.norm(v, axis=-1, keepdims=True)
    d = (u * v).sum(-1, keepdims=True)
    c = np.cross(u, v)
    q = np.concatenate([1.0 + d, c], axis=-1)
    # opposite directions: any axis perpendicular to u
    alt = np.cross(u, np.array([1.0, 0.0, 0.0]))
    alt = np.where(np.linalg.norm(alt, axis=-1, keepdims=True) < 1e-6, np.cross(u, np.array([0.0, 1.0, 0.0])), alt)
    q = np.where(d < -0.999999, np.concatenate([np.zeros_like(d), alt], axis=-1), q)
    return normalize(q)


def align(q_ref: np.ndarray, q: np.ndarray) -> np.ndarray:
    """``q`` with its sign flipped where it is on the other hemisphere from ``q_ref``."""
    return np.where((q_ref * q).sum(-1, keepdims=True) < 0, -q, q)


def nlerp(a: np.ndarray, b: np.ndarray, t) -> np.ndarray:
    t = np.asarray(t, dtype=np.float64)
    if t.ndim:
        t = t[..., None]
    return normalize((1.0 - t) * a + t * align(a, b))


def slerp(a: np.ndarray, b: np.ndarray, t) -> np.ndarray:
    t = np.asarray(t, dtype=np.float64)
    if t.ndim:
        t = t[..., None]
    b = align(a, b)
    d = np.clip((a * b).sum(-1, keepdims=True), -1.0, 1.0)
    theta = np.arccos(d)
    s = np.sin(theta)
    small = s < 1e-6
    wa = np.where(small, 1.0 - t, np.sin((1.0 - t) * theta) / np.where(small, 1.0, s))
    wb = np.where(small, t, np.sin(t * theta) / np.where(small, 1.0, s))
    return normalize(wa * a + wb * b)


def from_euler(angles_deg: np.ndarray, order: str) -> np.ndarray:
    """Rotation of Euler angles (..., 3) in degrees, composed in ``order`` as listed (e.g. "ZYX": R = Rz Ry Rx, the
    convention of BVH channel lists)."""
    axes = {"X": np.array([1.0, 0.0, 0.0]), "Y": np.array([0.0, 1.0, 0.0]), "Z": np.array([0.0, 0.0, 1.0])}
    a = np.radians(np.asarray(angles_deg, dtype=np.float64))
    q = None
    for k, ax in enumerate(order.upper()):
        r = from_axis_angle(np.broadcast_to(axes[ax], a.shape[:-1] + (3,)), a[..., k])
        q = r if q is None else mul(q, r)
    return q


def yaw(q: np.ndarray, forward=(1.0, 0.0, 0.0)) -> np.ndarray:
    """Heading (rad, about +z) of the rotated ``forward`` direction."""
    f = rotate(q, np.broadcast_to(np.asarray(forward, dtype=np.float64), q.shape[:-1] + (3,)))
    return np.arctan2(f[..., 1], f[..., 0])


def from_yaw(angle) -> np.ndarray:
    angle = np.asarray(angle, dtype=np.float64)
    return from_axis_angle(np.broadcast_to(np.array([0.0, 0.0, 1.0]), angle.shape + (3,)), angle)


def to_xyzw(q: np.ndarray) -> np.ndarray:
    return q[..., [1, 2, 3, 0]]


def from_xyzw(q: np.ndarray) -> np.ndarray:
    return q[..., [3, 0, 1, 2]]


def log(q: np.ndarray) -> np.ndarray:
    """Rotation vector (axis * angle) of unit quaternions."""
    q = np.where(q[..., :1] < 0, -q, q)
    v = q[..., 1:]
    s = np.linalg.norm(v, axis=-1, keepdims=True)
    angle = 2.0 * np.arctan2(s, q[..., :1])
    return np.where(s < 1e-9, 2.0 * v, v / np.where(s < 1e-9, 1.0, s) * angle)


def exp(r: np.ndarray) -> np.ndarray:
    """Unit quaternion of rotation vectors."""
    angle = np.linalg.norm(r, axis=-1, keepdims=True)
    half = 0.5 * angle
    k = np.where(angle < 1e-9, 0.5, np.sin(half) / np.where(angle < 1e-9, 1.0, angle))
    return np.concatenate([np.cos(half), k * r], axis=-1)
