"""Transfer of motions between humanoid skeletons of different conventions, proportions and rest poses.

Each target joint with a role (hips, spine, neck, head, arms, legs, fingers) takes the world-frame rotation of its
source joint relative to a *reference pose*: the source's rest pose with every limb bone turned (shortest arc) onto the
direction of the target's bone in the target's rest pose, so that a T-posed source drives an A-posed target. Spine and
neck chains of different lengths are matched by their relative position along the chain. Joints without a role keep
their rest pose relative to their parent. The hips' trajectory is scaled by the ratio of the skeletons' hip heights.
All of this happens in the skeletons' canonical frames (metres, +z up, facing +x), whatever their own units and axes.
"""

from __future__ import annotations

import numpy as np

from . import quat as Q
from .io import Clip
from .skeleton import FINGERS, SIDES, Skeleton

LIMB_AIMS = {"clavicle": "upperarm", "upperarm": "forearm", "forearm": "hand", "hand": "middle1",
             "thigh": "calf", "calf": "foot", "foot": "toe"}  # fmt: skip
"""Role -> role of the joint its bone points at (for the rest-pose alignment)."""


def _chain_positions(skel: Skeleton, pos: np.ndarray, chain: list[int], end: int) -> np.ndarray:
    """Relative positions (0..1) of a chain's joints by length along the chain up to joint ``end``."""
    pts = np.concatenate([pos[chain], pos[end][None]])
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=-1)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    return cum[:-1] / max(cum[-1], 1e-9)


class Retargeter:
    """Retargets clips of skeleton ``src`` onto skeleton ``dst``."""

    def __init__(self, src: Skeleton, dst: Skeleton):
        self.src, self.dst = src, dst
        self.gs_rest, self.ps_rest = src.canonical(*src.rest_global())
        self.gt_rest, self.pt_rest = dst.canonical(*dst.rest_global())
        rs, rt = src.roles, dst.roles
        # target joint -> (source joint a, source joint b, weight of b): single roles are (s, s, 0)
        self.map: dict[int, tuple[int, int, float]] = {}
        singles = ["hips", "head"] + [f"{r}_{s}" for r in LIMB_AIMS.keys() | {"toe"} for s in SIDES]
        singles += [f"{f}{k}_{s}" for f in FINGERS for k in (1, 2, 3) for s in SIDES]
        for role in singles:
            if role in rs and role in rt:
                self.map[rt[role]] = (rs[role], rs[role], 0.0)
        for chain, end in (("spine", "neck"), ("neck", "head")):
            if chain not in rs or chain not in rt:
                continue
            end_s = rs[end][0] if isinstance(rs[end], list) else rs[end]
            end_t = rt[end][0] if isinstance(rt[end], list) else rt[end]
            us = _chain_positions(src, self.ps_rest, rs[chain], end_s)
            ut = _chain_positions(dst, self.pt_rest, rt[chain], end_t)
            us = us / max(us[-1], 1e-9) if len(us) > 1 else np.zeros(1)
            ut = ut / max(ut[-1], 1e-9) if len(ut) > 1 else np.zeros(1)
            for t, u in zip(rt[chain], ut):
                i = int(np.clip(np.searchsorted(us, u, side="right") - 1, 0, len(us) - 1))
                if i == len(us) - 1:
                    self.map[t] = (rs[chain][i], rs[chain][i], 0.0)
                else:
                    w = (u - us[i]) / max(us[i + 1] - us[i], 1e-9)
                    self.map[t] = (rs[chain][i], rs[chain][i + 1], float(w))
        # reference pose of the source: rest rotations with limb bones turned onto the target's rest directions
        align = {j: Q.IDENTITY for j in range(src.num_joints)}
        for s in SIDES:
            for role, aim in list(LIMB_AIMS.items()) + [(f"{f}{k}", f"{f}{k + 1}") for f in FINGERS for k in (1, 2)]:
                r, a = f"{role}_{s}", f"{aim}_{s}"
                if not all(x in rs and x in rt for x in (r, a)):
                    continue
                d_src = self.ps_rest[rs[a]] - self.ps_rest[rs[r]]
                d_dst = self.pt_rest[rt[a]] - self.pt_rest[rt[r]]
                if np.linalg.norm(d_src) > 1e-4 and np.linalg.norm(d_dst) > 1e-4:
                    align[rs[r]] = Q.between(d_src, d_dst)
            # end bones (toes, finger tips) turn with their parent bone
            for r, parent in [("toe", "foot")] + [(f"{f}3", f"{f}2") for f in FINGERS]:
                if f"{r}_{s}" in rs and f"{parent}_{s}" in rs:
                    align[rs[f"{r}_{s}"]] = align[rs[f"{parent}_{s}"]]
        self.gs_ref = np.stack([Q.mul(align[j], self.gs_rest[j]) for j in range(src.num_joints)])
        hip_s, hip_t = self.ps_rest[rs["hips"], 2], self.pt_rest[rt["hips"], 2]
        self.scale = float(hip_t / hip_s)
        """Target / source hip height: the hips' trajectory is scaled by it."""

    def __call__(self, clip: Clip, name: str | None = None) -> Clip:
        src, dst = self.src, self.dst
        assert clip.skel.names == src.names, "clip of another skeleton"
        gs, ps = clip.global_canonical()
        F = clip.num_frames
        delta = Q.mul(gs, Q.conj(self.gs_ref)[None])  # (F, Js, 4) world rotation of each source joint from reference
        frame_t = dst.frame
        g = np.empty((F, dst.num_joints, 4))
        local = np.empty((F, dst.num_joints, 4))
        for j, p in enumerate(dst.parents):
            if j in self.map:
                a, b, w = self.map[j]
                d = delta[:, a] if w == 0.0 else Q.slerp(delta[:, a], delta[:, b], w)
                g[:, j] = Q.mul(d, np.broadcast_to(self.gt_rest[j], (F, 4)))
            elif p < 0:
                g[:, j] = Q.mul(np.broadcast_to(frame_t, (F, 4)), np.broadcast_to(dst.rest[j], (F, 4)))
            else:
                g[:, j] = Q.mul(g[:, p], np.broadcast_to(dst.rest[j], (F, 4)))
            parent = np.broadcast_to(frame_t, (F, 4)) if p < 0 else g[:, p]
            local[:, j] = Q.mul(Q.conj(parent), g[:, j])
        # translations: the target's own bone offsets; the hips follow the source's hips (scaled)
        trans = np.broadcast_to(dst.offsets, (F, dst.num_joints, 3)).copy()
        hips = dst.roles["hips"]
        hips_can = ps[:, src.roles["hips"]] * self.scale
        # position of the hips' parent (unanimated ancestors keep their rest pose) in the target's canonical frame
        p = dst.parents[hips]
        if p < 0:
            parent_rot = np.broadcast_to(frame_t, (F, 4))
            parent_pos = np.zeros((F, 3))
        else:
            parent_rot = g[:, p]
            parent_pos = np.broadcast_to(self.pt_rest[p], (F, 3))
        trans[:, hips] = Q.rotate(Q.conj(parent_rot), hips_can - parent_pos) / dst.unit
        return Clip(dst, local, trans, clip.fps, name or clip.name)
