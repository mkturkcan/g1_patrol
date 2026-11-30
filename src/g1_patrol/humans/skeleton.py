"""Humanoid skeletons: joint hierarchy, rest pose, forward kinematics and the roles (hips, spine, arms, ...) by which
motions are transferred between skeletons of different conventions.

Profiles name the joints of the skeleton families used here: NVIDIA's biped (Isaac Sim's animation clips and motion
library), Reallusion (Isaac Sim's People characters), Unreal Engine 4/5 and MetaHuman (``pelvis``, ``spine_01``, ...,
``thigh_l``), and the Mixamo-style naming of the 100STYLE retarget (``Hips``, ``LeftUpLeg``, ...).

Every skeleton is also given a *canonical frame*: metres, +z up, the character facing +x in its rest pose, so that
motions can be compared and transferred whatever the source's units, up axis and facing.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np

from . import quat as Q

SIDES = ("l", "r")
FINGERS = ("thumb", "index", "middle", "ring", "pinky")
LIMBS = ("clavicle", "upperarm", "forearm", "hand", "thigh", "calf", "foot", "toe")


def _sided(table: dict[str, str]) -> dict[str, str]:
    """Expand ``{role: pattern}`` with ``{s}``/``{S}``/``{side}`` placeholders into per-side roles (``upperarm_l``)."""
    out = {}
    for role, pattern in table.items():
        for s, S, side in (("l", "L", "Left"), ("r", "R", "Right")):
            out[f"{role}_{s}"] = pattern.format(s=s, S=S, side=side)
    return out


def _fingers(pattern: str, names: dict[str, str] | None = None, start: int = 1) -> dict[str, str]:
    names = names or {f: f.capitalize() for f in FINGERS}
    table = {}
    for f in FINGERS:
        for k in range(1, 4):
            table[f"{f}{k}"] = pattern.format(finger=names[f], k=k + start - 1, s="{s}", S="{S}", side="{side}")
    return _sided(table)


PROFILES: dict[str, dict] = {
    "biped": {  # NVIDIA Isaac Sim biped (animation clips and motion library)
        "hips": "Pelvis",
        "spine": ["Spine1", "Spine2", "Spine3", "Chest"],
        "neck": ["Neck1", "Neck2"],
        "head": "Head",
        **_sided({"clavicle": "{S}_Clavicle", "upperarm": "{S}_UpArm", "forearm": "{S}_LoArm", "hand": "{S}_Wrist",
                  "thigh": "{S}_UpLeg", "calf": "{S}_LoLeg", "foot": "{S}_Ankle", "toe": "{S}_Ball"}),
        **_fingers("{S}_{finger}Finger{k}", {"thumb": "Thumb", "index": "Index", "middle": "Middle", "ring": "Ring",
                                             "pinky": "Pinky"}),
        "twist": _sided({"upperarm": "{S}_UpArmTwist1", "forearm": "{S}_LoArmTwist1", "thigh": "{S}_UpLegTwist1",
                         "calf": "{S}_LoLegTwist1"}),
    },
    "reallusion": {  # Isaac Sim People characters (Reallusion Character Creator 3)
        "hips": "Hip",
        "spine": ["Waist", "Spine01", "Spine02"],
        "neck": ["NeckTwist01", "NeckTwist02"],
        "head": "Head",
        **_sided({"clavicle": "{S}_Clavicle", "upperarm": "{S}_Upperarm", "forearm": "{S}_Forearm", "hand": "{S}_Hand",
                  "thigh": "{S}_Thigh", "calf": "{S}_Calf", "foot": "{S}_Foot", "toe": "{S}_ToeBase"}),
        **_fingers("{S}_{finger}{k}", {"thumb": "Thumb", "index": "Index", "middle": "Mid", "ring": "Ring",
                                       "pinky": "Pinky"}),
        "twist": _sided({"upperarm": "{S}_UpperarmTwist01,{S}_UpperarmTwist02",
                         "forearm": "{S}_ForearmTwist01,{S}_ForearmTwist02",
                         "thigh": "{S}_ThighTwist01,{S}_ThighTwist02", "calf": "{S}_CalfTwist01,{S}_CalfTwist02"}),
    },
    "unreal": {  # Unreal Engine 4/5 mannequins and MetaHumans (spine_01..05 and neck_01..02 found by name)
        "hips": "pelvis",
        "spine": r"spine_\d+",
        "neck": r"neck_\d+",
        "head": "head",
        **_sided({"clavicle": "clavicle_{s}", "upperarm": "upperarm_{s}", "forearm": "lowerarm_{s}",
                  "hand": "hand_{s}", "thigh": "thigh_{s}", "calf": "calf_{s}", "foot": "foot_{s}", "toe": "ball_{s}"}),
        **_fingers("{finger}_0{k}_{s}", {f: f for f in FINGERS}),
        "twist": _sided({"upperarm": "upperarm_twist_01_{s},upperarm_twist_02_{s}",
                         "forearm": "lowerarm_twist_01_{s},lowerarm_twist_02_{s}",
                         "thigh": "thigh_twist_01_{s},thigh_twist_02_{s}", "calf": "calf_twist_01_{s},calf_twist_02_{s}"}),
    },
    "mixamo": {  # Mixamo naming (100STYLE retarget onto Geno, mixamorig: prefixes stripped)
        "hips": "Hips",
        "spine": r"Spine\d*",
        "neck": r"Neck\d*",
        "head": "Head",
        **_sided({"clavicle": "{side}Shoulder", "upperarm": "{side}Arm", "forearm": "{side}ForeArm",
                  "hand": "{side}Hand", "thigh": "{side}UpLeg", "calf": "{side}Leg", "foot": "{side}Foot",
                  "toe": "{side}ToeBase"}),
        **_fingers("{side}Hand{finger}{k}"),
        "twist": {},
    },
}
REQUIRED = ["hips", "head"] + [f"{r}_{s}" for r in ("upperarm", "forearm", "hand", "thigh", "calf", "foot") for s in SIDES]


def strip_namespace(name: str) -> str:
    return re.sub(r"^.*[:|]", "", name)


@dataclass
class Skeleton:
    """A joint hierarchy with its rest pose (local transforms, parents before children)."""

    names: list[str]
    parents: np.ndarray
    """(J,) parent index of each joint, -1 for roots."""
    offsets: np.ndarray
    """(J, 3) rest local translations, in the skeleton's units."""
    rest: np.ndarray
    """(J, 4) rest local rotations (w, x, y, z)."""
    unit: float = 1.0
    """Metres per unit."""
    roles: dict = field(default_factory=dict)
    """Role -> joint index (``spine``/``neck``: lists; ``twist``: role -> list of indices)."""
    profile: str = ""
    frame: np.ndarray | None = None
    """Rotation (w, x, y, z) from the skeleton's world frame to the canonical frame (+z up, facing +x)."""

    def __post_init__(self):
        self.parents = np.asarray(self.parents, dtype=np.int64)
        self.offsets = np.asarray(self.offsets, dtype=np.float64)
        self.rest = Q.normalize(np.asarray(self.rest, dtype=np.float64))
        assert all(p < j for j, p in enumerate(self.parents)), "parents must precede their children"
        self.index = {n: j for j, n in enumerate(self.names)}
        if not self.roles:
            self.profile, self.roles = detect_roles(self.names)
        self._check_unit()
        if self.frame is None:
            self.frame = canonical_rotation(self)

    def _check_unit(self):
        """Correct ``unit`` when the rest hip height it gives is not a person's (USD stages without ``metersPerUnit``
        default to centimetres)."""
        _, pos = self.fk(self.rest)
        r = self.roles
        legs = np.linalg.norm(pos[r["thigh_l"]] - pos[r["calf_l"]]) + np.linalg.norm(pos[r["calf_l"]] - pos[r["foot_l"]])
        if not 0.5 < legs * self.unit < 1.3:  # thigh + shin length of an adult: ~0.8 m
            self.unit = min((1.0, 0.01, 0.001, 0.0254, 0.1), key=lambda u: abs(np.log(legs * u / 0.8)))

    @property
    def num_joints(self) -> int:
        return len(self.names)

    def fk(self, rot: np.ndarray, trans: np.ndarray | None = None):
        """Global rotations (..., J, 4) and positions (..., J, 3) of local rotations ``rot`` (..., J, 4) and local
        translations ``trans`` (..., J, 3; default: the rest offsets), in the skeleton's own frame and units."""
        shape = rot.shape[:-2]
        trans = np.broadcast_to(self.offsets if trans is None else trans, shape + (self.num_joints, 3))
        g_rot = np.empty(shape + (self.num_joints, 4))
        g_pos = np.empty(shape + (self.num_joints, 3))
        for j, p in enumerate(self.parents):
            if p < 0:
                g_rot[..., j, :] = rot[..., j, :]
                g_pos[..., j, :] = trans[..., j, :]
            else:
                g_rot[..., j, :] = Q.mul(g_rot[..., p, :], rot[..., j, :])
                g_pos[..., j, :] = g_pos[..., p, :] + Q.rotate(g_rot[..., p, :], trans[..., j, :])
        return g_rot, g_pos

    def rest_global(self):
        return self.fk(self.rest)

    def canonical(self, g_rot: np.ndarray, g_pos: np.ndarray):
        """Global rotations and positions in the canonical frame (metres, +z up, rest facing +x)."""
        f = np.broadcast_to(self.frame, g_rot.shape)
        return Q.mul(f, g_rot), Q.rotate(f, g_pos) * self.unit

    def joint(self, role: str) -> int:
        return self.roles[role]

    def has(self, role: str) -> bool:
        return role in self.roles

    def children(self, j: int) -> list[int]:
        return [k for k, p in enumerate(self.parents) if p == j]

    def height(self) -> float:
        """Rest height (m) of the head joint above the lowest foot joint, in the canonical frame."""
        _, pos = self.canonical(*self.rest_global())
        feet = [self.roles[f"{r}_{s}"] for r in ("foot", "toe") for s in SIDES if f"{r}_{s}" in self.roles]
        return float(pos[self.roles["head"], 2] - pos[feet, 2].min())


def detect_roles(names: list[str]) -> tuple[str, dict]:
    """Best-matching profile for joint ``names`` and its role -> joint index map."""
    plain = [strip_namespace(n) for n in names]
    lower = {n.lower(): j for j, n in enumerate(plain)}
    best = ("", {}, -1.0)
    for profile, table in PROFILES.items():
        roles = {}
        for role, pattern in table.items():
            if role == "twist":
                roles["twist"] = {}
                for k, joints in pattern.items():
                    idx = [lower[x.lower()] for x in joints.split(",") if x.lower() in lower]
                    if idx:
                        roles["twist"][k] = idx
            elif isinstance(pattern, list):
                idx = [lower[x.lower()] for x in pattern if x.lower() in lower]
                if idx:
                    roles[role] = idx
            elif role in ("spine", "neck"):
                idx = sorted((j for j, n in enumerate(plain) if re.fullmatch(pattern, n, flags=re.I)), key=lambda j: j)
                if idx:
                    roles[role] = idx
            elif pattern.lower() in lower:
                roles[role] = lower[pattern.lower()]
        score = sum(r in roles for r in REQUIRED) / len(REQUIRED) + 0.01 * len(roles)
        if score > best[2]:
            best = (profile, roles, score)
    profile, roles, score = best
    missing = [r for r in REQUIRED if r not in roles]
    if missing:
        raise ValueError(f"no humanoid profile matches the skeleton (best {profile!r}, missing {missing})")
    return profile, roles


def canonical_rotation(skel: Skeleton) -> np.ndarray:
    """Rotation taking the skeleton's frame to the canonical one: up = from the feet to the head, left = from the right
    to the left thigh (both at rest), facing = left x up."""
    _, pos = skel.fk(skel.rest)
    r = skel.roles
    feet = (pos[r["foot_l"]] + pos[r["foot_r"]]) / 2
    up = pos[r["head"]] - feet
    up /= np.linalg.norm(up)
    left = pos[r["thigh_l"]] - pos[r["thigh_r"]]
    left -= up * (left @ up)
    left /= np.linalg.norm(left)
    fwd = np.cross(left, up)
    m = np.stack([fwd, left, up])  # rows: the skeleton's facing, left and up axes -> canonical x, y, z
    return Q.from_matrix(m)
