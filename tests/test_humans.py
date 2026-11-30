"""Tests of the pedestrian animation package (g1_patrol.humans): quaternions, skeleton profiles and canonical frames,
retargeting between skeletons of different rest poses and proportions, two-joint IK and the animator's facing rules.
Synthetic skeletons only (numpy; no Kit app, no downloads)."""

import math

import numpy as np
import pytest

from g1_patrol.humans import quat as Q
from g1_patrol.humans.footlock import _two_joint_ik
from g1_patrol.humans.io import Clip
from g1_patrol.humans.retarget import Retargeter
from g1_patrol.humans.skeleton import Skeleton


def humanoid(names: str = "unreal", arms_down_deg: float = 0.0, scale: float = 1.0, unit: float = 0.01,
             facing: str = "+y") -> Skeleton:
    """A small humanoid in its own frame (z up, facing ``facing``), in centimetres, arms ``arms_down_deg`` below
    horizontal (0: T-pose), limbs scaled by ``scale``."""
    if names == "unreal":
        n = dict(root="root", hips="pelvis", spine=["spine_01", "spine_02", "spine_03"], neck=["neck_01"], head="head",
                 cl="clavicle_{}", ua="upperarm_{}", fa="lowerarm_{}", ha="hand_{}", th="thigh_{}", ca="calf_{}",
                 fo="foot_{}", to="ball_{}", sides=("l", "r"))  # fmt: skip
    else:
        n = dict(root=None, hips="Hips", spine=["Spine", "Spine1"], neck=["Neck"], head="Head", cl="{}Shoulder",
                 ua="{}Arm", fa="{}ForeArm", ha="{}Hand", th="{}UpLeg", ca="{}Leg", fo="{}Foot", to="{}ToeBase",
                 sides=("Left", "Right"))  # fmt: skip
    fwd = {"+y": np.array([0.0, 1.0, 0.0]), "+x": np.array([1.0, 0.0, 0.0]), "-y": np.array([0.0, -1.0, 0.0])}[facing]
    up = np.array([0.0, 0.0, 1.0])
    left = np.cross(up, fwd)
    names_, parents, pos = [], [], []

    def add(name, parent, p):
        names_.append(name)
        parents.append(names_.index(parent) if parent else -1)
        pos.append(np.asarray(p, dtype=float))

    if n["root"]:
        add(n["root"], None, [0, 0, 0])
    add(n["hips"], n["root"], up * 95)
    prev = n["hips"]
    for k, s in enumerate(n["spine"]):
        add(s, prev, up * (105 + 12 * k))
        prev = s
    top = 105 + 12 * (len(n["spine"]) - 1)
    add(n["neck"][0], prev, up * (top + 20))
    add(n["head"], n["neck"][0], up * (top + 30))
    a = math.radians(arms_down_deg)
    for side, sgn in zip(n["sides"], (1.0, -1.0)):
        sh = up * (top + 15) + left * sgn * 18
        arm = left * sgn * math.cos(a) - up * math.sin(a)
        add(n["cl"].format(side), n["spine"][-1], up * (top + 15) + left * sgn * 5)
        add(n["ua"].format(side), n["cl"].format(side), sh)
        add(n["fa"].format(side), n["ua"].format(side), sh + arm * 28 * scale)
        add(n["ha"].format(side), n["fa"].format(side), sh + arm * 54 * scale)
        hip = up * 92 + left * sgn * 10
        add(n["th"].format(side), n["hips"], hip)
        add(n["ca"].format(side), n["th"].format(side), hip - up * 44 * scale)
        add(n["fo"].format(side), n["ca"].format(side), hip - up * 86 * scale)
        add(n["to"].format(side), n["fo"].format(side), hip - up * 92 * scale + fwd * 14)
    pos = np.array(pos)
    offsets = np.array([p - (pos[q] if q >= 0 else 0.0) for p, q in zip(pos, parents)])
    return Skeleton(names_, parents, offsets, np.tile(Q.IDENTITY, (len(names_), 1)), unit=unit)


def random_clip(skel: Skeleton, frames: int = 20, seed: int = 0, amplitude: float = 0.5) -> Clip:
    rng = np.random.default_rng(seed)
    rot = Q.mul(np.broadcast_to(skel.rest, (frames,) + skel.rest.shape),
                Q.exp(rng.normal(scale=amplitude, size=(frames, skel.num_joints, 3))))
    trans = np.broadcast_to(skel.offsets, (frames, skel.num_joints, 3)).copy()
    trans[:, skel.roles["hips"]] += rng.normal(scale=3.0, size=(frames, 3))
    return Clip(skel, rot, trans, 30.0)


def test_quaternions():
    rng = np.random.default_rng(0)
    q = Q.normalize(rng.normal(size=(50, 4)))
    v = rng.normal(size=(50, 3))
    assert np.allclose(Q.rotate(Q.mul(q, Q.conj(q)), v), v)
    assert np.allclose(Q.to_matrix(q) @ v[..., None], Q.rotate(q, v)[..., None])
    assert np.allclose(np.abs((Q.from_matrix(Q.to_matrix(q)) * q).sum(-1)), 1.0)
    a, b = q[:25], q[25:]
    assert np.allclose(np.abs((Q.slerp(a, b, 0.0) * a).sum(-1)), 1.0)
    assert np.allclose(np.abs((Q.slerp(a, b, 1.0) * b).sum(-1)), 1.0)
    u, w = rng.normal(size=(20, 3)), rng.normal(size=(20, 3))
    got = Q.rotate(Q.between(u, w), u / np.linalg.norm(u, axis=-1, keepdims=True))
    assert np.allclose(got, w / np.linalg.norm(w, axis=-1, keepdims=True), atol=1e-9)
    assert np.allclose(Q.exp(Q.log(q)), q * np.sign(q[:, :1]), atol=1e-9)  # (log takes the w >= 0 hemisphere)


@pytest.mark.parametrize("names,facing", [("unreal", "+y"), ("mixamo", "-y"), ("unreal", "+x")])
def test_profile_and_canonical_frame(names, facing):
    skel = humanoid(names, facing=facing)
    assert skel.profile == names
    g, p = skel.canonical(*skel.rest_global())
    r = skel.roles
    assert p[r["toe_l"], 0] > p[r["foot_l"], 0] + 0.1  # toes point forward (+x)
    assert p[r["hand_l"], 1] > 0.5 and p[r["hand_r"], 1] < -0.5  # left is +y
    assert p[r["head"], 2] > p[r["hips"], 2] > 0.8  # up is +z, metres
    assert skel.unit == pytest.approx(0.01)


def test_unit_correction():
    skel = humanoid(unit=1.0)  # centimetre offsets declared as metres: corrected
    assert skel.unit == pytest.approx(0.01)


def test_retarget_onto_itself_is_identity():
    skel = humanoid()
    clip = random_clip(skel)
    out = Retargeter(skel, skel)(clip)
    _, p_in = clip.global_canonical()
    _, p_out = out.global_canonical()
    assert np.abs(p_out - p_in).max() < 1e-6


def test_retarget_t_pose_to_a_pose_keeps_bone_directions():
    src = humanoid("mixamo", arms_down_deg=0.0, facing="-y")
    dst = humanoid("unreal", arms_down_deg=45.0, scale=1.15, facing="+y")
    clip = random_clip(src, amplitude=0.4)
    out = Retargeter(src, dst)(clip)
    _, ps = clip.global_canonical()
    _, pt = out.global_canonical()
    for parent, child in (("upperarm", "forearm"), ("forearm", "hand"), ("thigh", "calf"), ("calf", "foot")):
        for side in ("l", "r"):
            a = ps[:, src.roles[f"{child}_{side}"]] - ps[:, src.roles[f"{parent}_{side}"]]
            b = pt[:, dst.roles[f"{child}_{side}"]] - pt[:, dst.roles[f"{parent}_{side}"]]
            cos = (a * b).sum(-1) / np.linalg.norm(a, axis=-1) / np.linalg.norm(b, axis=-1)
            assert cos.min() > 0.999, (parent, side)
    # and the target's own bone lengths are kept
    rest_len = np.linalg.norm(dst.offsets[dst.roles["forearm_l"]]) * dst.unit
    got = np.linalg.norm(pt[:, dst.roles["forearm_l"]] - pt[:, dst.roles["upperarm_l"]], axis=-1)
    assert np.allclose(got, rest_len)


def test_two_joint_ik_reaches_targets():
    rng = np.random.default_rng(1)
    n = 64
    a = np.zeros((n, 3))
    b = np.tile([0.05, 0.0, -0.45], (n, 1))  # (slightly bent knee)
    c = np.tile([0.0, 0.0, -0.9], (n, 1))
    gr = np.tile(Q.IDENTITY, (n, 1))
    t = np.stack([rng.uniform(-0.3, 0.3, n), rng.uniform(-0.2, 0.2, n), rng.uniform(-0.85, -0.5, n)], -1)
    a_lr, b_lr = _two_joint_ik(a, b, c, t, gr, gr, gr, gr, np.tile([0.0, -1.0, 0.0], (n, 1)))
    # forward kinematics of the new hip and knee rotations (local = global here: the parent is identity)
    knee = a + Q.rotate(a_lr, b - a)
    ankle = knee + Q.rotate(Q.mul(a_lr, b_lr), c - b)
    assert np.abs(ankle - t).max() < 1e-6


def test_animator_turns_with_limited_rate_and_never_walks_backwards():
    from g1_patrol.humans.animator import QUICK_TURN, REVERSAL_RATE, TURN_RATE, Animator
    from g1_patrol.humans.library import Library

    J = 3
    ident = np.tile(Q.IDENTITY, (J, 1)).astype(np.float32)
    lib = Library(joints=["root", "pelvis", "x"], parents=np.array([-1, 0, 1]), legs=np.zeros((2, 3), dtype=int),
                  hands=-np.ones((2, 4), dtype=int), hips=1, rest_rot=ident, rest_trans=np.zeros((J, 3)),
                  frame=Q.IDENTITY, unit=1.0, cycle_rot=np.tile(ident, (2, 64, 1, 1)),
                  cycle_hips=np.zeros((2, 64, 3), dtype=np.float32), cycle_speed=np.array([0.6, 1.3]),
                  cycle_duration=np.array([1.5, 1.1]), layer_rot=np.zeros((0, 64, J, 4)), layer_names=[],
                  upper=np.zeros(J, dtype=bool), idle_rot=np.tile(ident, (10, 1, 1)), idle_hips=np.zeros((10, 3)),
                  idle_start=np.array([0]), idle_length=np.array([10]), idle_names=["Idle"], idle_fps=30.0,
                  stand_rot=ident, stand_hips=np.zeros(3))  # fmt: skip
    anim = Animator(lib, 1, np.random.default_rng(0), foot_lock=False)
    dt = 1 / 30
    for _ in range(30):  # walking along +x
        _, _, yaw = anim.update(dt, np.array([[1.2, 0.0]]), np.array([True]))
    assert abs(yaw[0]) < 1e-3
    yaws = []
    for _ in range(30):  # reversal: turns at a bounded rate (with steps), never a snap
        _, _, yaw = anim.update(dt, np.array([[-1.2, 0.0]]), np.array([True]))
        yaws.append(yaw[0])
    rates = np.abs(np.diff(np.unwrap(np.r_[0.0, yaws]))) / dt
    assert rates.max() <= REVERSAL_RATE + 1e-6
    assert abs(abs(yaws[-1]) - math.pi) < math.radians(5)  # facing the new direction within a second
    assert anim.walk[0] > 0.2  # (stepping, not gliding in the idle pose)
    assert TURN_RATE < REVERSAL_RATE and QUICK_TURN > 0
    # a pedestrian that leaves and reappears faces its new direction at once
    anim.update(dt, np.array([[0.0, 0.0]]), np.array([False]))
    _, _, yaw = anim.update(dt, np.array([[0.0, 1.0]]), np.array([True]))
    assert abs(yaw[0] - math.pi / 2) < 1e-6


def _write_part(path, skel: Skeleton, extra: list[tuple[str, str, np.ndarray]], mesh_joint: str, meters_per_unit: float,
                up: str):
    """A USD file with a SkelRoot, the skeleton (plus ``extra`` joints: name, parent, offset) in ``meters_per_unit``
    units and ``up`` axis, and a small quad skinned to ``mesh_joint`` placed at that joint."""
    from pxr import Gf, Usd, UsdGeom, UsdSkel, Vt

    names = list(skel.names) + [e[0] for e in extra]
    parents = list(skel.parents) + [names.index(e[1]) for e in extra]
    offsets = np.concatenate([skel.offsets * skel.unit, np.array([e[2] for e in extra]).reshape(-1, 3)]) / meters_per_unit
    paths = []
    for j, p in enumerate(parents):
        paths.append(names[j] if p < 0 else f"{paths[p]}/{names[j]}")
    # z-up positions; a y-up file stores (x, z, -y)
    world = np.zeros((len(names), 3))
    for j, p in enumerate(parents):
        world[j] = offsets[j] + (world[p] if p >= 0 else 0.0)
    conv = (lambda v: v) if up == "z" else (lambda v: np.stack([v[..., 0], v[..., 2], -v[..., 1]], -1))
    # the joints' frames are the same physical frames in both files: in a y-up file they are turned accordingly
    turn = Gf.Matrix4d(1.0) if up == "z" else Gf.Matrix4d(1, 0, 0, 0, 0, 0, -1, 0, 0, 1, 0, 0, 0, 0, 0, 1)
    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageMetersPerUnit(stage, meters_per_unit)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z if up == "z" else UsdGeom.Tokens.y)
    root = UsdSkel.Root.Define(stage, "/Root")
    sk = UsdSkel.Skeleton.Define(stage, "/Root/Skeleton")
    sk.CreateJointsAttr().Set(paths)
    w = conv(world)
    sk.CreateBindTransformsAttr().Set(Vt.Matrix4dArray([Gf.Matrix4d(turn).SetTranslateOnly(Gf.Vec3d(*x)) for x in w]))
    rest = [Gf.Matrix4d(turn).SetTranslateOnly(Gf.Vec3d(*conv(x))) if p < 0 else
            Gf.Matrix4d(1.0).SetTranslateOnly(Gf.Vec3d(*x)) for x, p in zip(offsets, parents)]
    sk.CreateRestTransformsAttr().Set(Vt.Matrix4dArray(rest))
    UsdSkel.BindingAPI.Apply(root.GetPrim()).CreateSkeletonRel().SetTargets([sk.GetPath()])
    mesh = UsdGeom.Mesh.Define(stage, "/Root/Mesh")
    c = w[names.index(mesh_joint)]
    quad = c + conv(np.array([[-1.0, 0, 0], [1, 0, 0], [1, 0, 1], [-1, 0, 1]])) * (0.05 / meters_per_unit)
    mesh.CreatePointsAttr().Set(Vt.Vec3fArray.FromNumpy(quad.astype(np.float32)))
    mesh.CreateFaceVertexCountsAttr().Set([4])
    mesh.CreateFaceVertexIndicesAttr().Set([0, 1, 2, 3])
    binding = UsdSkel.BindingAPI.Apply(mesh.GetPrim())
    binding.CreateSkeletonRel().SetTargets([sk.GetPath()])
    binding.CreateJointIndicesPrimvar(False, 1).Set([names.index(mesh_joint)] * 4)
    binding.CreateJointWeightsPrimvar(False, 1).Set([1.0] * 4)
    binding.CreateGeomBindTransformAttr().Set(Gf.Matrix4d(1.0))
    stage.GetRootLayer().Save()
    return quad


def test_import_merges_parts_onto_one_skeleton(tmp_path):
    """A body file (metres, z up) and a face file on its own skeleton with facial joints (centimetres, y up): one
    skeleton, the facial joints replaced by the head, every mesh where it was (in metres, z up)."""
    from pxr import Usd, UsdGeom, UsdSkel

    from g1_patrol.humans import importer

    skel = humanoid("unreal")
    _write_part(tmp_path / "body.usda", skel, [], "spine_01", 1.0, "z")
    facial = [("FACIAL_C_FacialRoot", "head", np.array([0.0, 0.05, 0.05])),
              ("FACIAL_C_Jaw", "FACIAL_C_FacialRoot", np.array([0.0, 0.03, -0.04]))]
    _write_part(tmp_path / "face.usda", skel, facial, "FACIAL_C_Jaw", 0.01, "y")
    out = importer.build_character([str(tmp_path / "body.usda"), str(tmp_path / "face.usda")], str(tmp_path / "out"),
                                   "merged", log=lambda m: None)
    stage = Usd.Stage.Open(out)
    skels = [p for p in stage.Traverse() if p.IsA(UsdSkel.Skeleton)]
    assert len(skels) == 1
    joints = [str(j).rsplit("/", 1)[-1] for j in UsdSkel.Skeleton(skels[0]).GetJointsAttr().Get()]
    assert joints == skel.names  # (the body's skeleton, without the facial joints)
    meshes = {p.GetName(): p for p in stage.Traverse() if p.IsA(UsdGeom.Mesh)}
    face = next(p for n, p in meshes.items() if n.startswith("face"))
    ji = np.array(UsdSkel.BindingAPI(face).GetJointIndicesPrimvar().Get())
    assert set(ji.tolist()) == {joints.index("head")}
    pts = np.array(UsdGeom.Mesh(face).GetPointsAttr().Get())
    head = skel.canonical(*skel.rest_global())[1][skel.roles["head"]]  # (the synthetic skeleton faces +y: same frame)
    jaw = skel.fk(skel.rest)[1][skel.roles["head"]] * skel.unit + facial[0][2] + facial[1][2]
    assert np.allclose(pts.mean(0), jaw + np.array([0.0, 0.0, 0.025]), atol=1e-4)  # metres, z up, at the jaw
    assert UsdGeom.GetStageMetersPerUnit(stage) == 1.0 and UsdGeom.GetStageUpAxis(stage) == UsdGeom.Tokens.z
    del head


def test_import_metahuman_style_export(tmp_path):
    """An export folder as the Unreal script writes it (manifest, body, face, hair cards with a coverage texture):
    every part merged, the cards attached to the head with a hair material whose opacity is the coverage."""
    import importlib.util
    import json
    import os

    from pxr import Gf, Usd, UsdGeom, UsdShade

    from g1_patrol.humans import importer

    spec = importlib.util.spec_from_file_location("import_character", os.path.join(
        os.path.dirname(__file__), "..", "scripts", "assets", "import_character.py"))
    ic = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ic)
    export = tmp_path / "Ada"
    export.mkdir()
    skel = humanoid("unreal")
    _write_part(export / "Body.usda", skel, [], "spine_01", 0.01, "z")
    _write_part(export / "Face.usda", skel, [("FACIAL_C_Jaw", "head", np.array([0.0, 0.08, 0.0]))], "FACIAL_C_Jaw",
                0.01, "z")
    stage = Usd.Stage.CreateNew(str(export / "Hair.usda"))  # static cards around the head, in centimetres
    UsdGeom.SetStageMetersPerUnit(stage, 0.01)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    cards = UsdGeom.Mesh.Define(stage, "/Hair")
    cards.CreatePointsAttr([(-8, -8, 165), (8, -8, 165), (8, 8, 172), (-8, 8, 172)])
    cards.CreateFaceVertexCountsAttr([4])
    cards.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
    stage.GetRootLayer().Save()
    (export / "textures").mkdir()
    (export / "textures" / "Hair_coverage.tga").write_bytes(b"\0" * 64)  # (a placeholder file: copied, not decoded)
    manifest = {"name": "Ada", "lod": 1, "components": [
        {"name": "Body", "kind": "skeletal", "file": "Body.usda"},
        {"name": "Face", "kind": "face", "file": "Face.usda"},
        {"name": "Hair", "kind": "hair_cards", "file": "Hair.usda", "textures": {"coverage_texture": "textures/Hair_coverage.tga"},
         "materials": [{"scalar": {"Melanin": 0.9, "Redness": 0.1}}]}]}  # fmt: skip
    (export / "manifest.json").write_text(json.dumps(manifest))
    files, man = ic.part_files([str(export)])
    assert [os.path.basename(f) for f in files] == ["Body.usda", "Face.usda", "Hair.usda"]
    out = importer.build_character(files, str(tmp_path / "out"), "Ada", log=lambda m: None)
    ic.hair_materials(out, man, str(export))
    stage = Usd.Stage.Open(out)
    meshes = {p.GetName(): p for p in stage.Traverse() if p.IsA(UsdGeom.Mesh)}
    hair = next(p for n, p in meshes.items() if n.startswith("Hair"))
    mat = UsdShade.MaterialBindingAPI(hair).ComputeBoundMaterial()[0]
    assert mat and mat.GetPath().name == "Hair_Hair"
    surf = mat.ComputeSurfaceSource()[0]
    assert surf.GetInput("opacity").GetConnectedSource()  # (the coverage texture)
    assert (tmp_path / "out" / "textures" / "Hair_coverage.tga").exists()
    color = surf.GetInput("diffuseColor").Get()
    assert max(color) < 0.2  # (dark hair for a high melanin)
    pts = np.array(UsdGeom.Mesh(hair).GetPointsAttr().Get())
    assert np.allclose(pts[:, 2].min(), 1.65)  # (metres)
    del Gf


def test_crowd_draws_only_registered_characters(tmp_path, monkeypatch):
    """Imported characters join the crowd only from the characters root (test imports elsewhere do not)."""
    import json

    from g1_patrol.humans import crowd

    motions, chars = tmp_path / "motions", tmp_path / "characters"
    motions.mkdir()
    (chars / "Ada").mkdir(parents=True)
    (chars / "Ada" / "Ada.usda").write_text("#usda 1.0\n")
    (tmp_path / "elsewhere.usda").write_text("#usda 1.0\n")
    for name, usd in (("Ada", chars / "Ada" / "Ada.usda"), ("scratch", tmp_path / "elsewhere.usda")):
        np.savez(motions / f"{name}.npz", joints=np.array(["root"]), layer_names=np.array([], dtype=object),
                 idle_names=np.array([], dtype=object), scalars=np.array([0, 1.0, 30.0]),
                 meta=np.array([json.dumps({"usd": str(usd)})]))
    monkeypatch.setenv("G1_PATROL_PEOPLE_MOTIONS", str(motions))
    monkeypatch.setenv("G1_PATROL_CHARACTERS", str(chars))
    monkeypatch.delenv("G1_PATROL_PEOPLE_ONLY", raising=False)
    monkeypatch.setattr(crowd.Library, "load", classmethod(lambda cls, p: type("L", (), {"meta": json.loads(
        str(np.load(p, allow_pickle=True)["meta"][0]))})()))
    assert list(crowd.characters()) == ["Ada"]


def _rest_library(skel: Skeleton):
    """A motion library whose every cycle and idle frame is the skeleton's rest pose."""
    from g1_patrol.humans.library import Library

    J = skel.num_joints
    rest = skel.rest.astype(np.float32)
    h = skel.roles["hips"]
    return Library(joints=list(skel.names), parents=skel.parents,
                   legs=np.array([[skel.roles[f"{r}_{s}"] for r in ("thigh", "calf", "foot")] for s in ("l", "r")]),
                   hands=-np.ones((2, 4), dtype=int), hips=h, rest_rot=rest, rest_trans=skel.offsets, frame=skel.frame,
                   unit=skel.unit, cycle_rot=np.tile(rest, (2, 64, 1, 1)),
                   cycle_hips=np.tile(skel.offsets[h], (2, 64, 1)).astype(np.float32),
                   cycle_speed=np.array([0.6, 1.3]), cycle_duration=np.array([1.5, 1.1]),
                   layer_rot=np.zeros((0, 64, J, 4)), layer_names=[], upper=np.zeros(J, dtype=bool),
                   idle_rot=np.tile(rest, (10, 1, 1)), idle_hips=np.tile(skel.offsets[h], (10, 1)),
                   idle_start=np.array([0]), idle_length=np.array([10]), idle_names=["Idle"], idle_fps=30.0,
                   stand_rot=rest, stand_hips=skel.offsets[h])  # fmt: skip


def test_animator_turns_heads_towards_a_target():
    from g1_patrol.humans.animator import Animator, chain_fk

    skel = humanoid("unreal", facing="+y")
    lib = _rest_library(skel)
    anim = Animator(lib, 2, np.random.default_rng(0), foot_lock=False)
    pos, vel = np.zeros((2, 2)), np.zeros((2, 2))
    anim.update(1 / 30, np.array([[0.0, 0.0], [0.0, 0.0]]), np.ones(2, dtype=bool), pos=pos)
    anim.yaw[:] = 0.0  # (both face +x in the world)
    target = np.array([[0.5, 2.0, 1.6], [np.nan, np.nan, np.nan]])  # to the left and in front; nothing
    for _ in range(60):
        rot, hips, yaw = anim.update(1 / 30, vel, np.ones(2, dtype=bool), pos=pos, look_at=target)
    head = skel.roles["head"]
    g, _ = chain_fk(lib.parents, rot, anim.translations(hips).astype(np.float64), [head])
    # the head's facing (the skeleton's facing at rest, in its own frame) in the canonical frame (= the world: yaw 0)
    native_fwd = np.broadcast_to(Q.rotate(Q.conj(skel.frame), np.array([1.0, 0.0, 0.0])), (2, 3))
    fwd = Q.rotate(np.broadcast_to(skel.frame, (2, 4)), Q.rotate(g[:, head], native_fwd))
    yaw_head = np.degrees(np.arctan2(fwd[:, 1], fwd[:, 0]))
    assert 60 < yaw_head[0] <= 71 and abs(yaw_head[1]) < 1e-6  # (turned left, to the 70 degree limit; the other not)
