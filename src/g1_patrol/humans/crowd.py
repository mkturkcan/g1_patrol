"""Animated characters for the simulated pedestrians (rendering only; requires a running Kit app).

:class:`Puppets` are USD characters posed every frame by :class:`g1_patrol.humans.animator.Animator` (gait cycles
blended by speed, sharp turns taken with small steps, feet locked to the ground while down, styles and idles), each from
its own motion library (``scripts/assets/build_people_motions.py``). :class:`AnimatedCrowd` puts one on every pedestrian
of a scenario, with the interface of the demo's first animated crowd (``scripts/demo/people.py``): the kinematic
capsules the robot and its sensors interact with are hidden, and their motion is what the characters follow.
"""

from __future__ import annotations

import math
import os

import numpy as np
import torch

from . import quat as Q
from . import sources as S
from .animator import Animator, chain_fk
from .library import Library

WEIGHTS = {"F_Business_02": 4, "F_Medical_01": 2, "M_Medical_01": 2, "male_construction_01": 1,
           "male_construction_03": 1, "male_construction_05": 1, "female_police_01": 0.3, "female_police_02": 0.3,
           "female_police_03": 0.3, "male_police_04": 0.3}  # fmt: skip
"""How often each of Isaac Sim's People characters appears (a street crowd, not a police parade)."""
STYLES = {"": 0.62, "OnPhoneLeft": 0.05, "OnPhoneRight": 0.07, "HandsInPockets": 0.1, "ArmsFolded": 0.03,
          "ArmsBehindBack": 0.04, "Proud": 0.05, "Depressed": 0.04}  # fmt: skip
"""Share of pedestrians walking in each style ("": the plain gait)."""
STYLE_IDLE = {"OnPhoneLeft": "OnPhoneLeft", "OnPhoneRight": "OnPhoneRight", "HandsInPockets": "HandsInPockets",
              "ArmsFolded": "ArmsFolded", "ArmsBehindBack": "ArmsBehindBack"}  # fmt: skip
PLAIN_IDLES = ("Idle", "IdleTired", "Neutral")
PHONE_HAND = {"OnPhoneLeft": 0, "OnPhoneRight": 1}
"""Styles that hold a phone, and in which hand (0: left, 1: right)."""
PHONE_SIZE = (0.072, 0.15, 0.008)
"""Width, length and thickness (m) of the phone."""
TOPS = [(0.05, 0.05, 0.06), (0.12, 0.13, 0.2), (0.25, 0.25, 0.27), (0.55, 0.42, 0.28), (0.35, 0.08, 0.1),
        (0.2, 0.25, 0.15), (0.85, 0.85, 0.85), (0.45, 0.55, 0.7), (0.7, 0.2, 0.15), (0.9, 0.75, 0.3),
        (0.15, 0.3, 0.45), (0.6, 0.6, 0.62)]  # fmt: skip
BOTTOMS = [(0.05, 0.1, 0.22), (0.1, 0.17, 0.32), (0.04, 0.04, 0.05), (0.3, 0.3, 0.32), (0.45, 0.38, 0.27),
           (0.2, 0.2, 0.25)]  # fmt: skip
SHOES = [(0.9, 0.9, 0.9), (0.08, 0.08, 0.08), (0.35, 0.22, 0.12), (0.6, 0.6, 0.6)]


def characters() -> dict[str, tuple[str, float]]:
    """Characters with a motion library: name -> (USD, weight). Isaac Sim's People characters, and the characters
    imported into :func:`g1_patrol.humans.sources.characters_root` (e.g. MetaHumans, by
    ``scripts/assets/import_character.py``), each of the latter weighted by ``$G1_PATROL_PEOPLE_EXTRA_WEIGHT``;
    ``$G1_PATROL_PEOPLE_ONLY`` (comma-separated names) restricts the choice."""
    root = S.default_root()
    out = {}
    for name, rel in S.NVIDIA_CHARACTERS.items():
        if os.path.exists(S.library_path(name, root)):
            out[name] = (f"{S.NVIDIA}/{rel}", WEIGHTS.get(name, 1.0))
    extra = float(os.environ.get("G1_PATROL_PEOPLE_EXTRA_WEIGHT", "2.0"))
    chars = os.path.realpath(S.characters_root())
    for f in sorted(os.listdir(root)) if os.path.isdir(root) else []:
        name = f[:-4]
        if f.endswith(".npz") and name not in out:
            usd = Library.load(os.path.join(root, f)).meta.get("usd")
            if usd and os.path.exists(usd) and os.path.realpath(usd).startswith(chars + os.sep):
                out[name] = (usd, extra)
    only = os.environ.get("G1_PATROL_PEOPLE_ONLY")
    if only:
        out = {k: v for k, v in out.items() if k in only.split(",")}
    assert out, f"no character motion libraries in {root}: run scripts/assets/build_people_motions.py"
    return out


def pick(rng: np.random.Generator, chars: dict, libraries: dict) -> dict:
    """A random person: character (by weight), style and idle."""
    names = list(chars)
    weights = np.array([chars[n][1] for n in names], dtype=np.float64)
    name = names[rng.choice(len(names), p=weights / weights.sum())]
    styles = list(STYLES)
    p = np.array([STYLES[s] for s in styles])
    style = styles[rng.choice(len(styles), p=p / p.sum())]
    if name not in libraries:
        libraries[name] = Library.load(S.library_path(name))
    lib = libraries[name]
    if style and style not in lib.layer_names:
        style = ""
    plain = [i for i in lib.idle_names if i not in STYLE_IDLE.values() and i != "IdleTilt"] or list(PLAIN_IDLES)
    idle = STYLE_IDLE.get(style) or plain[int(rng.integers(len(plain)))]
    return {"name": name, "style": style, "idle": idle}


class Puppets:
    """USD characters (``people``: dicts with ``name``, ``style``, ``idle`` and ``path``, the prim to create) posed by
    animators, one per character library."""

    def __init__(self, people: list[dict], rng: np.random.Generator, chars: dict | None = None,
                 libraries: dict | None = None, dress=True, choose=None):
        """``choose(i)``, if given, returns person ``i``'s name/style/idle just before its prim is created;
        ``dress``: tint the clothes with ``rng`` (True), not at all (False), or ``dress(prim)``."""
        import omni.usd
        from pxr import Usd, UsdGeom, UsdSkel, Vt

        stage = omni.usd.get_context().get_stage()
        chars = chars or characters()
        self.libraries = libraries if libraries is not None else {}
        self.n = len(people)
        groups = {}
        for i, q in enumerate(people):
            if choose is not None:
                q.update(choose(i))
            name = q["name"]
            if name not in self.libraries:
                self.libraries[name] = Library.load(S.library_path(name))
            lib = self.libraries[name]
            prim = stage.DefinePrim(q["path"], "Xform")
            prim.GetReferences().AddReference(chars[name][0])
            xf = UsdGeom.Xformable(prim)
            xf.ClearXformOpOrder()
            translate, rotate = xf.AddTranslateOp(), xf.AddRotateZOp()
            skel = next(x for x in Usd.PrimRange(prim) if x.IsA(UsdSkel.Skeleton))
            joints = UsdSkel.Skeleton(skel).GetJointsAttr().Get()
            assert [str(j).rsplit("/", 1)[-1] for j in joints] == lib.joints, f"{name}: skeleton differs from its library"
            anim = UsdSkel.Animation.Define(stage, q["path"] + "_anim")
            anim.CreateJointsAttr().Set(joints)
            anim.CreateScalesAttr().Set(Vt.Vec3hArray.FromNumpy(np.ones((len(joints), 3), dtype=np.float16)))
            UsdSkel.BindingAPI.Apply(skel).CreateAnimationSourceRel().SetTargets([anim.GetPath()])
            if callable(dress):
                dress(prim)
            elif dress:
                _dress_up(prim, rng)
            phone = None
            if q.get("style") in PHONE_HAND and lib.hands[PHONE_HAND[q["style"]], 1] >= 0:
                phone = _phone(stage, q["path"] + "/phone", lib, skel, prim)
                phone["hand"] = PHONE_HAND[q["style"]]
                phone["offset"], phone["axes"] = phone["offsets"][phone["hand"]], phone["axes_all"][phone["hand"]]
            groups.setdefault(name, []).append({
                "index": i, "prim": UsdGeom.Imageable(prim), "translate": translate, "rotate": rotate,
                "rot": anim.CreateRotationsAttr(), "trans": anim.CreateTranslationsAttr(), "visible": None,
                "layer": lib.layer_names.index(q["style"]) if q.get("style") else -1,
                "idle": lib.idle_names.index(q["idle"]) if q.get("idle") in lib.idle_names else 0, "phone": phone,
            })  # fmt: skip
        self.groups = []
        for name, persons in groups.items():
            lib = self.libraries[name]
            anim = Animator(lib, len(persons), rng, layers=[q["layer"] for q in persons],
                            idles=[q["idle"] for q in persons])
            self.groups.append((lib, anim, persons, np.array([q["index"] for q in persons])))
        self.yaw = np.full(self.n, np.nan)

    def heading(self) -> np.ndarray:
        """Each character's current facing (nan: not yet shown)."""
        out = np.full(self.n, np.nan)
        for _, anim, _, idx in self.groups:
            out[idx] = anim.yaw
        return out

    def update(self, dt: float, pos: np.ndarray, vel: np.ndarray, active: np.ndarray, ground: np.ndarray,
               look_at: np.ndarray | None = None) -> np.ndarray:
        """Pose every character for its pedestrian at ``pos`` (n, 2) moving at ``vel`` (n, 2) on ``ground`` (n,),
        looking at ``look_at`` (n, 3; nan: nothing) when it is near and in front; inactive ones are hidden. Returns the
        facings (n,; nan where hidden)."""
        from pxr import Gf, Vt

        for lib, anim, persons, idx in self.groups:
            act = active[idx]
            rot, hips, yaw = anim.update(dt, vel[idx], act, pos=pos[idx], ground=ground[idx],
                                         look_at=None if look_at is None else look_at[idx])
            trans = anim.translations(hips)
            xyzw = Q.to_xyzw(rot).astype(np.float32)
            phones = [j for j, q in enumerate(persons) if q["phone"] is not None and act[j]]
            if phones:  # phones follow their hand (skeleton space -> the character's prim)
                sel = np.array(phones)
                hands = lib.hands[:, 0]
                g, p = chain_fk(lib.parents, rot[sel], trans[sel].astype(np.float64), hands)
                for k, j in enumerate(phones):
                    ph = persons[j]["phone"]
                    h = hands[ph["hand"]]
                    center = p[k, h] + Q.rotate(g[k, h], ph["offset"])
                    orient = Q.mul(g[k, h], ph["axes"])
                    m = Gf.Matrix4d(Gf.Rotation(Gf.Quatd(float(orient[0]), Gf.Vec3d(*orient[1:].tolist()))),
                                    Gf.Vec3d(*center.tolist())) * ph["to_prim"]
                    ph["op"].Set(m)
            for j, person in enumerate(persons):
                if person["visible"] != bool(act[j]):
                    person["visible"] = bool(act[j])
                    person["prim"].MakeVisible() if act[j] else person["prim"].MakeInvisible()
                if not act[j]:
                    continue
                person["rot"].Set(Vt.QuatfArray.FromNumpy(xyzw[j]))
                person["trans"].Set(Vt.Vec3fArray.FromNumpy(trans[j]))
                x, y = pos[idx[j]]
                person["translate"].Set(Gf.Vec3d(float(x), float(y), float(ground[idx[j]])))
                person["rotate"].Set(math.degrees(yaw[j] - lib.forward_yaw))
            self.yaw[idx] = np.where(act, yaw, np.nan)
        return self.yaw.copy()


def _phone(stage, path: str, lib: Library, skel_prim, person_prim) -> dict:
    """A phone held in the palm: a dark slab under the character's prim, placed every frame from its hand (both hands'
    offsets and axes from the rest pose: along the fingers, against the palm)."""
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade

    g, p = chain_fk(lib.parents, lib.rest_rot[None].astype(np.float64), lib.rest_trans[None].astype(np.float64),
                    [j for j in lib.hands.flatten() if j >= 0])
    out = {"offset": [], "axes": []}
    for side, (h, mid, ind, pin) in enumerate(lib.hands):
        d = p[0, mid] - p[0, h]
        length = np.linalg.norm(d)
        d = d / max(length, 1e-9)
        across = p[0, ind] - p[0, pin] if ind >= 0 and pin >= 0 else np.cross(d, [0.0, 0.0, 1.0])
        across = across - d * (across @ d)
        across /= max(np.linalg.norm(across), 1e-9)
        normal = np.cross(d, across) * (1.0 if side == 0 else -1.0)  # (towards the palm)
        center = p[0, h] + d * 0.8 * length + normal * 0.02 / lib.unit
        axes = Q.from_matrix(np.stack([across, d, normal], -1))  # phone x: across the hand, y: along it, z: out of the palm
        inv = Q.conj(g[0, h])
        out["offset"].append(Q.rotate(inv, center - p[0, h]))
        out["axes"].append(Q.mul(inv, axes))
    xf = UsdGeom.Xform.Define(stage, path)
    op = xf.AddTransformOp()
    cube = UsdGeom.Cube.Define(stage, path + "/body")
    cube.CreateSizeAttr(1.0)
    UsdGeom.Xformable(cube).AddScaleOp().Set(Gf.Vec3f(*(np.array(PHONE_SIZE) / lib.unit).tolist()))
    looks = "/World/Looks/Phone"
    if not stage.GetPrimAtPath(looks):
        mat = UsdShade.Material.Define(stage, looks)
        shader = UsdShade.Shader.Define(stage, looks + "/Shader")
        shader.CreateIdAttr("UsdPreviewSurface")
        shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.02, 0.02, 0.025))
        shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.25)
        shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.2)
        mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    UsdShade.MaterialBindingAPI.Apply(cube.GetPrim()).Bind(UsdShade.Material(stage.GetPrimAtPath(looks)))
    # skeleton space -> the character prim's space (the character's own transforms between them)
    cache = UsdGeom.XformCache(Usd.TimeCode.Default())
    to_prim, _ = cache.ComputeRelativeTransform(skel_prim, person_prim)
    return {"op": op, "to_prim": to_prim, "offsets": out["offset"], "axes_all": out["axes"]}


def _dress_up(prim, rng: np.random.Generator):
    """Give this person their own clothing colors (per-instance overrides of the clothes' tints; Isaac Sim People)."""
    from pxr import Gf, Sdf, Usd, UsdShade

    for q in Usd.PrimRange(prim):
        if not q.IsA(UsdShade.Shader):
            continue
        name = q.GetPath().pathString.lower()
        if "fabric" in name and "safety" not in name:
            palette = BOTTOMS if any(k in name for k in ("jeans", "pants", "trousers", "slacks")) else TOPS
        elif "leather" in name and "boots" not in name:
            palette = SHOES
        else:
            continue
        color = np.array(palette[int(rng.integers(len(palette)))]) * rng.uniform(0.85, 1.15)
        UsdShade.Shader(q).CreateInput("diffuse_tint", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*np.clip(color, 0, 1)))


class AnimatedCrowd:
    """Characters standing in for the pedestrians of ``env_ids`` in the scenario command ``scenario``."""

    _dress_up = staticmethod(_dress_up)  # (as the first crowd's, which the civic demo uses for its own characters)

    def __init__(self, scenario, env_ids: list[int], clips_dir: str | None = None, root: str = "/World/Demo/People",
                 seed: int = 0, stairs: list | None = None, slots: list[int] | None = None, offsets: dict | None = None):
        import omni.usd
        from pxr import UsdGeom

        del clips_dir  # (the first crowd's clips; the motion libraries replace them)
        stage = omni.usd.get_context().get_stage()
        self.scenario = scenario
        self.env_ids = torch.as_tensor(env_ids, device=scenario.device)
        self.stairs = stairs or [[] for _ in env_ids]
        rng = np.random.default_rng(seed + 1)  # (styles and idles; the characters: below)
        p = scenario.num_peds
        self.slots = list(range(p)) if slots is None else list(slots)
        self.offsets = offsets or {}
        self.visible = np.zeros((len(env_ids), p), dtype=bool)
        self.points = np.zeros((len(env_ids), p, 3))
        self.backward = np.zeros((len(env_ids), p), dtype=bool)
        chars, libraries = characters(), {}
        people = [{"env": i, "slot": k, "path": f"{root}/env_{e}/person_{k}"}
                  for i, e in enumerate(env_ids) for k in self.slots]
        # with Isaac Sim's characters alone, every pedestrian is the character, with the clothing colors, that the
        # first crowd draws for it (its random draws, in its order), so that only the motion differs
        same = set(chars) == set(S.NVIDIA_CHARACTERS)
        draws = np.random.default_rng(seed)
        names = list(S.NVIDIA_CHARACTERS)
        weights = np.array([WEIGHTS[n] for n in names])

        def choose(i):
            person = pick(rng, chars, libraries)
            if same:
                person["name"] = names[draws.choice(len(names), p=weights / weights.sum())]
                draws.integers(2)  # (the first crowd's choice of mirrored clips)
                lib = libraries.setdefault(person["name"], Library.load(S.library_path(person["name"])))
                if person["style"] and person["style"] not in lib.layer_names:
                    person["style"] = ""
                plain = [x for x in lib.idle_names if x not in STYLE_IDLE.values() and x != "IdleTilt"]
                person["idle"] = STYLE_IDLE.get(person["style"]) or plain[int(rng.integers(len(plain)))]
            return person

        def dress(prim):
            _dress_up(prim, draws if same else rng)
            if same:
                draws.uniform(size=3)  # (the first crowd's gait phases and stride)

        self.people = people
        self.puppets = Puppets(people, np.random.default_rng(seed + 7919), chars, libraries, dress=dress, choose=choose)
        self.env = np.array([q["env"] for q in people])
        self.slot = np.array([q["slot"] for q in people])
        self.shift = np.array([self.offsets.get(int(k), 0.0) for k in self.slot])
        for e in env_ids:  # hide the capsules these characters replace
            for k in self.slots:
                capsule = stage.GetPrimAtPath(f"/World/envs/env_{e}/Ped_{k}")
                if capsule:
                    UsdGeom.Imageable(capsule).MakeInvisible()

    def _ground(self, ids) -> np.ndarray:
        """Ground height under each pedestrian: the tile's, and the stairs of subway entrances (as the first crowd)."""
        s = self.scenario
        local = s.tile_local(s.ped_pos[ids])
        ground = s.layout.ground_height(s.tile_row[ids], s.tile_col[ids], local).cpu().numpy()
        local = local.cpu().numpy()
        for e, stairs in enumerate(self.stairs):
            for x0, x1, y0, y1 in stairs:
                lay_top = s.layout.ground_height(s.tile_row[ids][e : e + 1], s.tile_col[ids][e : e + 1],
                                                 torch.tensor([[[x1 + 0.3, (y0 + y1) / 2]]], device=s.device))
                top = float(lay_top.flatten()[0])
                x, y = local[e, :, 0], local[e, :, 1]
                inside = (x >= x0) & (x <= x1) & (y >= y0) & (y <= y1)
                ramp = top - 1.0 * (1.0 - np.clip((x - x0) / (x1 - x0), 0.0, 1.0))
                ground[e] = np.where(inside, ramp, ground[e])
        return ground

    def _robot_heads(self, ids) -> np.ndarray | None:
        """World position of each filmed environment's robot head (its root 0.45 m up), if the scenario has a robot."""
        s = self.scenario
        try:
            xy = (s.robot_pos()[ids] + s.tile_center[ids]).cpu().numpy()
            z = s.robot.data.root_pos_w.torch[ids, 2].cpu().numpy() + 0.45
        except Exception:  # noqa: BLE001  (no robot in this scene)
            return None
        return np.concatenate([xy, z[:, None]], -1).astype(np.float64)

    def yaw(self, env_index: int, slot: int) -> float | None:
        hit = np.flatnonzero((self.env == env_index) & (self.slot == slot))
        if not len(hit):
            return None
        y = self.puppets.yaw[hit[0]]
        return None if not math.isfinite(y) else float(y)

    def update(self, dt: float):
        """Move and pose the characters to the pedestrians' current state (call before each rendered frame)."""
        s, ids = self.scenario, self.env_ids
        pos = (s.ped_pos[ids] + s.tile_center[ids][:, None]).cpu().numpy().astype(np.float64)
        ground = self._ground(ids)
        vel = s.ped_vel[ids].cpu().numpy().astype(np.float64)
        visible = (s.ped_mode[ids] != 0).cpu().numpy()  # PARKED = 0
        shown = np.zeros_like(visible)
        shown[:, self.slots] = True
        visible &= shown
        self.visible[:] = visible
        self.points[..., :2], self.points[..., 2] = pos[..., :2], ground + 1.2
        e, k = self.env, self.slot
        v = vel[e, k]
        # characters drawn ahead of or behind their pedestrian (``offsets``) are placed, and lock their feet, there
        heading = self.puppets.heading()
        heading = np.where(np.isnan(heading), np.arctan2(v[:, 1], v[:, 0]), heading)
        at = pos[e, k] + self.shift[:, None] * np.stack([np.cos(heading), np.sin(heading)], -1)
        look = self._robot_heads(ids)  # (pedestrians who notice the robot look at it)
        if look is not None:
            look = np.where(s.ped_aware[ids].cpu().numpy()[e, k][:, None], look[e], np.nan)
        yaw = self.puppets.update(dt, at, v, visible[e, k], ground[e, k], look_at=look)
        fwd = np.stack([np.cos(np.nan_to_num(yaw)), np.sin(np.nan_to_num(yaw))], -1)
        self.backward[:] = False
        self.backward[e, k] = visible[e, k] & ((v * fwd).sum(-1) < -0.05)
