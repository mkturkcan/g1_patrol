"""Reading skeletons and motions: BVH files and USD skeletons / skeletal animations (``pxr`` only, no Kit app)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import quat as Q
from .skeleton import Skeleton


@dataclass
class Clip:
    """A motion of a skeleton: local rotations and translations of every joint per frame."""

    skel: Skeleton
    rot: np.ndarray
    """(F, J, 4) local rotations (w, x, y, z)."""
    trans: np.ndarray
    """(F, J, 3) local translations, in the skeleton's units."""
    fps: float
    name: str = ""

    @property
    def num_frames(self) -> int:
        return len(self.rot)

    def global_canonical(self):
        """Global rotations and positions per frame in the canonical frame (metres, +z up, rest facing +x)."""
        return self.skel.canonical(*self.skel.fk(self.rot, self.trans))

    def slice(self, a: int, b: int, name: str | None = None) -> "Clip":
        return Clip(self.skel, self.rot[a:b], self.trans[a:b], self.fps, name or self.name)


# --------------------------------------------------------------------------------------------------------------- BVH


def read_bvh(path: str, unit: float = 0.01, rest_from: str | None = None, name: str | None = None) -> Clip:
    """A BVH file as a clip (``unit``: metres per BVH unit). The rest pose is the zero rotation of every joint, or the
    first frame of the BVH ``rest_from`` (e.g. a bind pose saved as a one-frame BVH of the same skeleton)."""
    with open(path) as f:
        text = f.read()
    head, motion = text.split("MOTION", 1)
    tokens = head.split()
    names, parents, offsets, channels = [], [], [], []
    stack, i, end_site = [], 0, 0
    while i < len(tokens):
        t = tokens[i]
        if t in ("ROOT", "JOINT"):
            names.append(tokens[i + 1])
            parents.append(stack[-1] if stack else -1)
            offsets.append(None)
            channels.append([])
            i += 2
        elif t == "End":  # End Site: skipped, but its braces count
            end_site += 1
            i += 2
        elif t == "{":
            stack.append(len(names) - 1 if not end_site else -2)
            i += 1
        elif t == "}":
            if stack.pop() == -2:
                end_site -= 1
            i += 1
        elif t == "OFFSET":
            if stack and stack[-1] != -2:
                offsets[stack[-1]] = [float(x) for x in tokens[i + 1 : i + 4]]
            i += 4
        elif t == "CHANNELS":
            n = int(tokens[i + 1])
            channels[stack[-1]] = tokens[i + 2 : i + 2 + n]
            i += 2 + n
        else:
            i += 1
    lines = motion.strip().split("\n")
    frames = int(lines[0].split(":")[1])
    dt = float(lines[1].split(":")[1])
    data = np.array(" ".join(lines[2 : 2 + frames]).split(), dtype=np.float64).reshape(frames, -1)
    J = len(names)
    rot = np.empty((frames, J, 4))
    trans = np.broadcast_to(np.array(offsets, dtype=np.float64), (frames, J, 3)).copy()
    col = 0
    for j, ch in enumerate(channels):
        pos_idx = [k for k, c in enumerate(ch) if c.endswith("position")]
        rot_idx = [k for k, c in enumerate(ch) if c.endswith("rotation")]
        block = data[:, col : col + len(ch)]
        if pos_idx and parents[j] < 0:  # only the root's translation is animated (bone lengths stay)
            axes = {"X": 0, "Y": 1, "Z": 2}
            for k in pos_idx:
                trans[:, j, axes[ch[k][0]]] = block[:, k]
        order = "".join(ch[k][0] for k in rot_idx)
        rot[:, j] = Q.from_euler(block[:, rot_idx], order) if rot_idx else Q.IDENTITY
        col += len(ch)
    rest = np.tile(Q.IDENTITY, (J, 1))
    if rest_from is not None:
        ref = read_bvh(rest_from, unit)
        idx = {n: k for k, n in enumerate(ref.skel.names)}
        rest = np.array([ref.rot[0, idx[n]] if n in idx else Q.IDENTITY for n in names])
    skel = Skeleton(names, parents, np.array(offsets), rest, unit=unit)
    return Clip(skel, rot, trans, 1.0 / dt, name or path.rsplit("/", 1)[-1].rsplit(".", 1)[0])


# --------------------------------------------------------------------------------------------------------------- USD


def _local_rt(matrices) -> tuple[np.ndarray, np.ndarray]:
    """Rotations (w, x, y, z) and translations of USD (row-vector) 4x4 transforms."""
    m = np.array([np.array(x) for x in matrices], dtype=np.float64).reshape(-1, 4, 4)
    r = np.transpose(m[:, :3, :3], (0, 2, 1))  # column-vector rotation (scale removed below)
    r = r / np.linalg.norm(r, axis=1, keepdims=True)
    return Q.from_matrix(r), m[:, 3, :3].copy()


def _hierarchy(paths: list[str]) -> tuple[list[str], list[int]]:
    index = {p: k for k, p in enumerate(paths)}
    names = [p.rsplit("/", 1)[-1] for p in paths]
    parents = [index.get(p.rsplit("/", 1)[0], -1) if "/" in p else -1 for p in paths]
    return names, parents


def _open(stage_or_path):
    from pxr import Usd

    return Usd.Stage.Open(stage_or_path) if isinstance(stage_or_path, str) else stage_or_path


def usd_skeleton_prim(stage, path: str | None = None):
    from pxr import Usd, UsdSkel

    if path:
        return stage.GetPrimAtPath(path)
    return next(p for p in Usd.PrimRange(stage.GetPseudoRoot()) if p.IsA(UsdSkel.Skeleton))


def read_usd_skeleton(stage_or_path, path: str | None = None) -> Skeleton:
    """The first ``UsdSkel.Skeleton`` (or the one at ``path``) with its rest pose (``restTransforms``, else derived from
    the bind pose)."""
    from pxr import UsdGeom, UsdSkel

    stage = _open(stage_or_path)
    sk = UsdSkel.Skeleton(usd_skeleton_prim(stage, path))
    paths = [str(p) for p in sk.GetJointsAttr().Get()]
    names, parents = _hierarchy(paths)
    rest = sk.GetRestTransformsAttr().Get()
    if rest:
        rot, trans = _local_rt(rest)
    else:  # local = world * inverse(parent world) (row vectors)
        world = np.array([np.array(x) for x in sk.GetBindTransformsAttr().Get()], dtype=np.float64)
        local = np.array([w if p < 0 else w @ np.linalg.inv(world[p]) for w, p in zip(world, parents)])
        rot, trans = _local_rt(local)
    return Skeleton(names, parents, trans, rot, unit=UsdGeom.GetStageMetersPerUnit(stage))


def read_usd_bind(stage_or_path, path: str | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Bind pose of a skeleton: world (skeleton-space) rotations and positions of every joint."""
    from pxr import UsdSkel

    stage = _open(stage_or_path)  # (kept alive while the prim is used)
    sk = UsdSkel.Skeleton(usd_skeleton_prim(stage, path))
    return _local_rt(sk.GetBindTransformsAttr().Get())


def read_usd_animation(stage_or_path, skel: Skeleton | None = None, path: str | None = None, name: str = "",
                       rest_from: Skeleton | None = None) -> Clip:
    """The first ``UsdSkel.Animation`` (or the one at ``path``) as a clip of ``skel`` (joints matched by name; joints
    the animation does not drive keep their rest pose), or of a skeleton built from the animation's own joints
    (offsets: its translations in the first frame; rest rotations: those of ``rest_from``'s joints of the same names)."""
    from pxr import Usd, UsdGeom, UsdSkel

    stage = _open(stage_or_path)
    prim = stage.GetPrimAtPath(path) if path else next(p for p in Usd.PrimRange(stage.GetPseudoRoot())
                                                       if p.IsA(UsdSkel.Animation))
    anim = UsdSkel.Animation(prim)
    paths = [str(p) for p in anim.GetJointsAttr().Get()]
    times = anim.GetRotationsAttr().GetTimeSamples() or [Usd.TimeCode.Default()]
    rot = np.stack([Q.from_xyzw(np.array(anim.GetRotationsAttr().Get(t), dtype=np.float64)) for t in times])
    t_times = anim.GetTranslationsAttr().GetTimeSamples() or times
    trans = np.stack([np.array(anim.GetTranslationsAttr().Get(t), dtype=np.float64) for t in t_times])
    if len(trans) != len(rot):  # translations sampled differently: hold the nearest
        idx = np.clip(np.searchsorted(np.array(t_times, dtype=float), np.array(times, dtype=float)), 0, len(trans) - 1)
        trans = trans[idx]
    fps = stage.GetTimeCodesPerSecond()
    if skel is None:
        names, parents = _hierarchy(paths)
        rest = np.tile(Q.IDENTITY, (len(names), 1))
        if rest_from is not None:
            rest = np.array([rest_from.rest[rest_from.index[n]] if n in rest_from.index else Q.IDENTITY for n in names])
        skel = Skeleton(names, parents, trans[0], rest, unit=UsdGeom.GetStageMetersPerUnit(stage))
        return Clip(skel, rot, trans, fps, name)
    full_rot = np.broadcast_to(skel.rest, (len(rot),) + skel.rest.shape).copy()
    full_trans = np.broadcast_to(skel.offsets, (len(rot),) + skel.offsets.shape).copy()
    for k, p in enumerate(paths):
        j = skel.index.get(p.rsplit("/", 1)[-1])
        if j is not None:
            full_rot[:, j] = rot[:, k]
            full_trans[:, j] = trans[:, k]
    return Clip(skel, full_rot, full_trans, fps, name)
