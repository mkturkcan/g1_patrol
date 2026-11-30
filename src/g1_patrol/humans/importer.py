"""Import a character exported from a content tool (e.g. a MetaHuman from Unreal Engine) as one USD skeletal character
for the crowd (``pxr`` only; FBX is converted to USD beforehand by ``scripts/assets/import_character.py``).

Every skinned mesh of the given USD files is bound to one skeleton (the one with the most joints that is a full
humanoid, e.g. the MetaHuman body skeleton): its joints are matched by name, and joints the skeleton lacks (the
MetaHuman face's ~800 facial joints) are replaced by their nearest ancestor it has (the head), so that a face keeps its
neutral expression and follows the head. Meshes without skinning (hair cards) are attached rigidly to the head, or to
the joint nearest to them. Everything is converted to metres and +z up, with the skeleton space as the character's
frame. Materials become UsdPreviewSurface materials (base color, normal, roughness, metallic, opacity) whose textures
are copied next to the character; what a material does beyond that (subsurface scattering, hair shading) is not kept.
"""

from __future__ import annotations

import hashlib
import os
import re
import shutil
from dataclasses import dataclass, field

import numpy as np

from .skeleton import detect_roles

ROLES = {  # texture role -> name fragments (inputs or files)
    "diffuse": ("diffuse", "albedo", "basecolor", "base_color", "color_map", "colormap", "_d.", "_bc", "_col"),
    "normal": ("normal", "_n.", "nrm", "_nm"),
    "roughness": ("rough", "_r."),
    "metallic": ("metal", "_m."),
    "opacity": ("opacity", "alpha", "coverage", "cutout", "mask"),
    "orm": ("orm", "occlusionroughnessmetal", "_arm"),
}
PREVIEW_INPUTS = {"diffuseColor": "diffuse", "normal": "normal", "roughness": "roughness", "metallic": "metallic",
                  "opacity": "opacity"}  # fmt: skip


@dataclass
class MeshPart:
    name: str
    points: np.ndarray
    counts: np.ndarray
    indices: np.ndarray
    joint_indices: np.ndarray
    """(V, k) into the merged skeleton."""
    joint_weights: np.ndarray
    normals: np.ndarray | None = None
    normals_interp: str = "vertex"
    uv: np.ndarray | None = None
    uv_interp: str = "vertex"
    uv_indices: np.ndarray | None = None
    material: str | None = None
    subsets: list = field(default_factory=list)
    """(name, face indices, material key)."""


def _mat(m) -> np.ndarray:
    return np.array(m, dtype=np.float64).reshape(4, 4)


def _rigid(m: np.ndarray) -> np.ndarray:
    """A (row-vector) transform with the scale removed from its rotation part."""
    out = m.copy()
    r = out[:3, :3]
    out[:3, :3] = r / np.linalg.norm(r, axis=1, keepdims=True)
    return out


def stage_to_canonical(stage) -> np.ndarray:
    """Row-vector transform from a stage's world (its units and up axis) to metres, +z up."""
    from pxr import UsdGeom

    s = UsdGeom.GetStageMetersPerUnit(stage)
    m = np.eye(4) * s
    m[3, 3] = 1.0
    if UsdGeom.GetStageUpAxis(stage) == UsdGeom.Tokens.y:  # (x, y, z) -> (x, -z, y): +y up becomes +z up
        rot = np.array([[1.0, 0, 0], [0, 0, 1.0], [0, -1.0, 0]])  # rows: images of x, y, z (row vectors)
        m[:3, :3] = rot * s
    return m


def select_lod(stage, lod: int | None):
    """Pick level of detail ``lod`` (or the nearest one available) in every "LOD" variant set of the stage."""
    if lod is None:
        return
    for prim in stage.Traverse():
        for name in prim.GetVariantSets().GetNames():
            if "lod" not in name.lower():
                continue
            vs = prim.GetVariantSets().GetVariantSet(name)
            options = vs.GetVariantNames()
            nums = {o: int(m.group(1)) for o in options if (m := re.search(r"(\d+)$", o))}
            if nums:
                best = min(nums, key=lambda o: (abs(nums[o] - lod), -nums[o]))
                vs.SetVariantSelection(best)


@dataclass
class SourceSkeleton:
    paths: list[str]
    names: list[str]
    bind: np.ndarray
    """(J, 4, 4) canonical world bind transforms (rigid)."""
    rest: np.ndarray
    """(J, 4, 4) local rest transforms (canonical units; roots in the canonical frame)."""
    parents: list[int]


def _skeleton(skel, to_canonical: np.ndarray) -> SourceSkeleton:
    from pxr import Usd, UsdGeom

    paths = [str(p) for p in skel.GetJointsAttr().Get()]
    names = [p.rsplit("/", 1)[-1] for p in paths]
    index = {p: k for k, p in enumerate(paths)}
    parents = [index.get(p.rsplit("/", 1)[0], -1) if "/" in p else -1 for p in paths]
    world = _mat(UsdGeom.Xformable(skel.GetPrim()).ComputeLocalToWorldTransform(Usd.TimeCode.Default()))
    x = world @ to_canonical
    scale = np.linalg.norm(x[:3, :3], axis=1).mean()
    bind = np.array([_rigid(_mat(b) @ x) for b in skel.GetBindTransformsAttr().Get()])
    rest_attr = skel.GetRestTransformsAttr().Get()
    if rest_attr:
        rest = np.array([_mat(r) for r in rest_attr])
        rest[:, 3, :3] *= scale
        for j, p in enumerate(parents):
            if p < 0:  # (roots absorb the skeleton's placement and the frame change)
                rest[j] = _rigid(_mat(rest_attr[j]) @ x)
    else:
        rest = np.array([b if p < 0 else b @ np.linalg.inv(bind[p]) for b, p in zip(bind, parents)])
    return SourceSkeleton(paths, names, bind, rest, parents)


def read_parts(path: str, lod: int | None = None):
    """Skinned and static meshes of a USD file: (skeletons, skinned [(prim, skeleton index, skinning query)],
    static [prim]), and the transform to canonical units."""
    from pxr import Usd, UsdGeom, UsdSkel

    stage = Usd.Stage.Open(path)
    select_lod(stage, lod)
    to_can = stage_to_canonical(stage)
    cache = UsdSkel.Cache()
    skeletons, skinned, bound = [], [], set()
    keys = {}
    for root in (p for p in stage.Traverse() if p.IsA(UsdSkel.Root)):
        skel_root = UsdSkel.Root(root)
        cache.Populate(skel_root, Usd.TraverseInstanceProxies())
        for binding in cache.ComputeSkelBindings(skel_root, Usd.TraverseInstanceProxies()):
            skel = binding.GetSkeleton()
            key = str(skel.GetPrim().GetPath())
            if key not in keys:
                keys[key] = len(skeletons)
                skeletons.append(_skeleton(skel, to_can))
            for query in binding.GetSkinningTargets():
                prim = query.GetPrim()
                if prim.IsA(UsdGeom.Mesh) and UsdGeom.Imageable(prim).ComputeVisibility() != UsdGeom.Tokens.invisible:
                    skinned.append((prim, keys[key], query))
                    bound.add(str(prim.GetPath()))
    static = [p for p in stage.Traverse() if p.IsA(UsdGeom.Mesh) and str(p.GetPath()) not in bound
              and UsdGeom.Imageable(p).ComputeVisibility() != UsdGeom.Tokens.invisible]
    return stage, to_can, skeletons, skinned, static


def _geometry(prim, xform: np.ndarray):
    """Points, normals and uvs of a mesh, points and normals transformed by ``xform`` (row vectors)."""
    from pxr import UsdGeom

    mesh = UsdGeom.Mesh(prim)
    pts = np.array(mesh.GetPointsAttr().Get(), dtype=np.float64)
    pts = pts @ xform[:3, :3] + xform[3, :3]
    counts = np.array(mesh.GetFaceVertexCountsAttr().Get(), dtype=np.int64)
    indices = np.array(mesh.GetFaceVertexIndicesAttr().Get(), dtype=np.int64)
    normals, n_interp = None, "vertex"
    pv = UsdGeom.PrimvarsAPI(prim)
    n_pv = pv.GetPrimvar("normals")
    if n_pv and n_pv.HasValue():
        normals = np.array(n_pv.ComputeFlattened(), dtype=np.float64)
        n_interp = n_pv.GetInterpolation()
    elif mesh.GetNormalsAttr().HasValue():
        normals = np.array(mesh.GetNormalsAttr().Get(), dtype=np.float64)
        n_interp = mesh.GetNormalsInterpolation()
    if normals is not None:
        r = xform[:3, :3] / np.linalg.norm(xform[:3, :3], axis=1, keepdims=True)
        normals = normals @ r
        if n_interp in ("faceVarying", "uniform") and len(pts):
            # per vertex (skinning deforms vertex normals; face-varying ones render wrongly once posed)
            per_corner = normals if n_interp == "faceVarying" else np.repeat(normals, counts, axis=0)
            acc = np.zeros((len(pts), 3))
            np.add.at(acc, indices, per_corner[: len(indices)])
            normals, n_interp = acc, "vertex"
        normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
    # normals that do not agree with the faces' winding (seen in FBX conversions) are recomputed: smooth, per vertex
    geo = _vertex_normals(pts, counts, indices, mesh.GetOrientationAttr().Get() == UsdGeom.Tokens.leftHanded)
    if normals is None or n_interp != "vertex" or len(normals) != len(pts) or np.mean((normals * geo).sum(1) > 0.2) < 0.8:
        normals, n_interp = geo, "vertex"
    uv, uv_interp, uv_idx = None, "vertex", None
    for name in ("st", "st0", "UVMap", "uv", "map1", "st_0"):
        p = pv.GetPrimvar(name)
        if p and p.HasValue():
            uv = np.array(p.Get(), dtype=np.float64)
            uv_interp = p.GetInterpolation()
            if p.IsIndexed():
                uv_idx = np.array(p.GetIndices(), dtype=np.int64)
            break
    return pts, counts, indices, normals, n_interp, uv, uv_interp, uv_idx


def _vertex_normals(pts: np.ndarray, counts: np.ndarray, indices: np.ndarray, left_handed: bool) -> np.ndarray:
    """Area-weighted vertex normals of polygons (fan-triangulated) from their winding."""
    acc = np.zeros_like(pts)
    starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
    for k in range(1, int(counts.max()) - 1 if len(counts) else 0):
        sel = counts > k + 1
        a, b, c = indices[starts[sel]], indices[starts[sel] + k], indices[starts[sel] + k + 1]
        fn = np.cross(pts[b] - pts[a], pts[c] - pts[a])
        for v in (a, b, c):
            np.add.at(acc, v, fn)
    if left_handed:
        acc = -acc
    return acc / np.maximum(np.linalg.norm(acc, axis=1, keepdims=True), 1e-12)


def _materials(prim) -> tuple[str | None, list]:
    """The material bound to a mesh, and its material-bind subsets (name, face indices, material path)."""
    from pxr import UsdGeom, UsdShade

    whole = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()[0]
    subsets = []
    for subset in UsdGeom.Subset.GetGeomSubsets(UsdGeom.Imageable(prim)):
        if subset.GetFamilyNameAttr().Get() not in (None, "", "materialBind"):
            continue
        mat = UsdShade.MaterialBindingAPI(subset.GetPrim()).ComputeBoundMaterial()[0]
        faces = np.array(subset.GetIndicesAttr().Get(), dtype=np.int64)
        subsets.append((subset.GetPrim().GetName(), faces, str(mat.GetPath()) if mat else None))
    return (str(whole.GetPath()) if whole else None), subsets


def material_info(stage, path: str) -> dict:
    """Textures (role -> (file, channel)) and constants (role -> value) of a material, from a UsdPreviewSurface graph
    or, for MDL and other shaders, by the names of their inputs and texture files."""
    from pxr import Sdf, Usd, UsdShade

    info = {"textures": {}, "constants": {}, "name": path.rsplit("/", 1)[-1]}
    mat = UsdShade.Material(stage.GetPrimAtPath(path))
    if not mat:
        return info
    surface = mat.ComputeSurfaceSource()[0]
    if surface and surface.GetIdAttr().Get() == "UsdPreviewSurface":
        for inp_name, role in PREVIEW_INPUTS.items():
            inp = surface.GetInput(inp_name)
            if not inp:
                continue
            src = inp.GetConnectedSource()
            if src:
                shader = UsdShade.Shader(src[0].GetPrim())
                f = shader.GetInput("file")
                if f and isinstance(f.Get(), Sdf.AssetPath) and f.Get().path:
                    channel = str(src[1])
                    info["textures"][role] = (f.Get().resolvedPath or f.Get().path, channel)
                    continue
            if inp.Get() is not None:
                info["constants"][role] = inp.Get()
        thr = surface.GetInput("opacityThreshold")
        if thr and thr.Get():
            info["constants"]["opacityThreshold"] = float(thr.Get())
        return info
    # other shaders: asset inputs classified by name
    for prim in Usd.PrimRange(mat.GetPrim()):
        if not prim.IsA(UsdShade.Shader):
            continue
        for inp in UsdShade.Shader(prim).GetInputs():
            v = inp.Get()
            n = inp.GetBaseName().lower()
            if isinstance(v, Sdf.AssetPath) and v.path:
                f = v.resolvedPath or v.path
                if f.lower().endswith(".mdl"):
                    continue
                role = classify(n, f)
                if role and role not in info["textures"]:
                    info["textures"][role] = (f, "rgb" if role in ("diffuse", "normal", "orm") else "r")
            elif v is not None and n == "diffuse_tint":
                info["constants"]["tint"] = v
            elif v is not None and ("diffuse_color_constant" in n or n == "base_color"):
                info["constants"].setdefault("diffuse", v)
            elif v is not None and "roughness_constant" in n:
                info["constants"].setdefault("roughness", v)
    return info


def classify(input_name: str, file: str) -> str | None:
    base = os.path.basename(file).lower()
    for text in (input_name.lower(), base):
        for role, keys in ROLES.items():
            if any(k in text for k in keys):
                return role
    return None


def _ancestor_map(src: SourceSkeleton, target: dict[str, int]) -> np.ndarray:
    """Source joint -> target joint: by name, else the nearest ancestor present in the target."""
    out = np.full(len(src.names), -1, dtype=np.int64)
    for j, name in enumerate(src.names):
        k = j
        while k >= 0 and src.names[k] not in target:
            k = src.parents[k]
        out[j] = target[src.names[k]] if k >= 0 else -1
    return out


def build_character(files: list[str], out_dir: str, name: str, lod: int | None = None, attach: str = "head",
                    log=print) -> str:
    """Merge the meshes of ``files`` into ``<out_dir>/<name>.usda`` (see the module docstring); returns its path."""
    os.makedirs(os.path.join(out_dir, "textures"), exist_ok=True)
    sources = [read_parts(f, lod) for f in files]
    # the merged skeleton: the largest full humanoid
    cands = []
    for si, (_, _, skels, _, _) in enumerate(sources):
        for ki, sk in enumerate(skels):
            try:
                detect_roles(sk.names)
                cands.append((len(sk.names) if not any("facial" in n.lower() for n in sk.names) else 0, si, ki))
            except ValueError:
                pass
    assert cands, "no humanoid skeleton among the files"
    _, si, ki = max(cands)
    main = sources[si][2][ki]
    target = {n: j for j, n in enumerate(main.names)}
    attach_joint = target.get(attach, max(target.values()))
    log(f"[import] skeleton of {os.path.basename(files[si])}: {len(main.names)} joints")
    parts, materials = [], {}

    def add_materials(fi, stage, keys):
        for key in keys:
            if key and (fi, key) not in materials:
                materials[(fi, key)] = material_info(stage, key)

    for fi, (stage, to_can, skels, skinned, static) in enumerate(sources):
        stem = os.path.splitext(os.path.basename(files[fi]))[0]
        for prim, k, query in skinned:
            sk = skels[k]
            amap = _ancestor_map(sk, target)
            # mesh space -> skeleton space (geom bind) -> world (the skeleton's placement) -> canonical
            xform = _mat(query.GetGeomBindTransform()) @ _skel_xform(query, to_can)
            pts, counts, idx, normals, n_interp, uv, uv_interp, uv_idx = _geometry(prim, xform)
            ji, jw = _influences(query, len(pts))
            order = query.GetJointOrder()
            if order:  # the mesh's own joint order -> its skeleton's
                remap = np.array([sk.names.index(str(p).rsplit("/", 1)[-1]) if str(p).rsplit("/", 1)[-1] in sk.names
                                  else 0 for p in order])
                ji = remap[ji]
            # a skeleton placed differently from the merged one: the mesh is moved by the offset between the two at
            # the shared joint nearest to the joint that moves most of it (positions only: tools differ in their
            # joints' axes, not in where the joints are)
            ref = int(np.bincount(ji.flatten(), weights=jw.flatten(), minlength=len(sk.names)).argmax())
            while ref >= 0 and sk.names[ref] not in target:
                ref = sk.parents[ref]
            if ref >= 0:
                shift = main.bind[target[sk.names[ref]]][3, :3] - sk.bind[ref][3, :3]
                if np.linalg.norm(shift) > 1e-3:
                    log(f"[import] {prim.GetPath()}: its skeleton is {np.linalg.norm(shift) * 100:.1f} cm off at "
                        f"{sk.names[ref]}; moved onto the merged one")
                    pts = pts + shift
            whole, subsets = _materials(prim)
            add_materials(fi, stage, [whole] + [m for _, _, m in subsets])
            parts.append(MeshPart(f"{stem}_{prim.GetName()}", pts, counts, idx, amap[ji], jw, normals, n_interp, uv,
                                  uv_interp, uv_idx, (fi, whole) if whole else None,
                                  [(n, f, (fi, m) if m else None) for n, f, m in subsets]))
        for prim in static:
            pts, counts, idx, normals, n_interp, uv, uv_interp, uv_idx = _geometry(prim, _world(prim) @ to_can)
            ji = np.full((len(pts), 1), attach_joint, dtype=np.int64)
            jw = np.ones((len(pts), 1))
            whole, subsets = _materials(prim)
            add_materials(fi, stage, [whole] + [m for _, _, m in subsets])
            parts.append(MeshPart(f"{stem}_{prim.GetName()}", pts, counts, idx, ji, jw, normals, n_interp, uv,
                                  uv_interp, uv_idx, (fi, whole) if whole else None,
                                  [(n, f, (fi, m) if m else None) for n, f, m in subsets]))
            log(f"[import] {prim.GetPath()}: no skinning, attached to {main.names[attach_joint]}")
    path = os.path.join(out_dir, f"{name}.usda")
    _write(path, name, main, parts, materials, out_dir, log)
    return path


def _world(prim) -> np.ndarray:
    from pxr import Usd, UsdGeom

    return _mat(UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default()))


def _skel_xform(query, to_can: np.ndarray) -> np.ndarray:
    """Skeleton space -> canonical frame for a skinned mesh: the bound skeleton prim's world transform, then the
    frame change."""
    from pxr import UsdSkel

    skel = UsdSkel.BindingAPI(query.GetPrim()).GetInheritedSkeleton()
    return (_world(skel.GetPrim()) if skel else np.eye(4)) @ to_can


def _influences(query, n: int) -> tuple[np.ndarray, np.ndarray]:
    ind = np.array(query.GetJointIndicesPrimvar().Get(), dtype=np.int64)
    wts = np.array(query.GetJointWeightsPrimvar().Get(), dtype=np.float64)
    k = query.GetNumInfluencesPerComponent()
    if query.IsRigidlyDeformed():  # one set of influences for the whole mesh
        return np.tile(ind.reshape(1, k), (n, 1)), np.tile(wts.reshape(1, k), (n, 1))
    return ind.reshape(n, k), wts.reshape(n, k)


def _copy_texture(src: str, out_dir: str) -> str:
    """Copy a texture next to the character (by content: same name, other content -> suffixed); returns its path
    relative to the character."""
    base = os.path.basename(src)
    dst = os.path.join(out_dir, "textures", base)
    if os.path.exists(dst):
        if _digest(dst) != _digest(src):
            stem, ext = os.path.splitext(base)
            dst = os.path.join(out_dir, "textures", f"{stem}_{_digest(src)[:8]}{ext}")
    if not os.path.exists(dst):
        shutil.copyfile(src, dst)
    return "./textures/" + os.path.basename(dst)


def _digest(path: str) -> str:
    with open(path, "rb") as f:
        return hashlib.sha1(f.read()).hexdigest()


def _write(path: str, name: str, skel: SourceSkeleton, parts: list[MeshPart], materials: dict, out_dir: str, log):
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade, UsdSkel, Vt

    stage = Usd.Stage.CreateNew(path)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    top = UsdGeom.Xform.Define(stage, f"/{name}")
    stage.SetDefaultPrim(top.GetPrim())
    root = UsdSkel.Root.Define(stage, f"/{name}/Skel")
    sk = UsdSkel.Skeleton.Define(stage, f"/{name}/Skel/Skeleton")
    sk.CreateJointsAttr().Set(skel.paths)
    sk.CreateBindTransformsAttr().Set(Vt.Matrix4dArray([Gf.Matrix4d(*m.flatten().tolist()) for m in skel.bind]))
    sk.CreateRestTransformsAttr().Set(Vt.Matrix4dArray([Gf.Matrix4d(*m.flatten().tolist()) for m in skel.rest]))
    UsdSkel.BindingAPI.Apply(root.GetPrim()).CreateSkeletonRel().SetTargets([sk.GetPath()])
    looks = {}
    for key, info in materials.items():
        mat_name = re.sub(r"[^A-Za-z0-9_]", "_", info["name"]) or "Material"
        while f"/{name}/Looks/{mat_name}" in looks.values():
            mat_name += "_"
        looks[key] = _write_material(stage, f"/{name}/Looks/{mat_name}", info, out_dir)
    used = set()
    for part in parts:
        pname = re.sub(r"[^A-Za-z0-9_]", "_", part.name)
        while pname in used:
            pname += "_"
        used.add(pname)
        mesh = UsdGeom.Mesh.Define(stage, f"/{name}/Skel/{pname}")
        mesh.CreatePointsAttr().Set(Vt.Vec3fArray.FromNumpy(part.points.astype(np.float32)))
        mesh.CreateFaceVertexCountsAttr().Set(Vt.IntArray.FromNumpy(part.counts.astype(np.int32)))
        mesh.CreateFaceVertexIndicesAttr().Set(Vt.IntArray.FromNumpy(part.indices.astype(np.int32)))
        mesh.CreateSubdivisionSchemeAttr().Set(UsdGeom.Tokens.none)
        lo, hi = part.points.min(0), part.points.max(0)
        mesh.CreateExtentAttr().Set(Vt.Vec3fArray([Gf.Vec3f(*lo.tolist()), Gf.Vec3f(*hi.tolist())]))
        if part.normals is not None:
            mesh.CreateNormalsAttr().Set(Vt.Vec3fArray.FromNumpy(part.normals.astype(np.float32)))
            mesh.SetNormalsInterpolation(part.normals_interp)
        if part.uv is not None:
            pv = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, part.uv_interp)
            pv.Set(Vt.Vec2fArray.FromNumpy(part.uv.astype(np.float32)))
            if part.uv_indices is not None:
                pv.SetIndices(Vt.IntArray.FromNumpy(part.uv_indices.astype(np.int32)))
        binding = UsdSkel.BindingAPI.Apply(mesh.GetPrim())
        k = part.joint_indices.shape[1]
        binding.CreateJointIndicesPrimvar(False, k).Set(Vt.IntArray.FromNumpy(part.joint_indices.flatten().astype(np.int32)))
        binding.CreateJointWeightsPrimvar(False, k).Set(Vt.FloatArray.FromNumpy(part.joint_weights.flatten().astype(np.float32)))
        binding.CreateGeomBindTransformAttr().Set(Gf.Matrix4d(1.0))
        binding.CreateSkeletonRel().SetTargets([sk.GetPath()])
        if part.material is not None and part.material in looks:
            UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(looks[part.material])
        for sub_name, faces, key in part.subsets:
            subset = UsdGeom.Subset.Define(stage, f"{mesh.GetPath()}/{re.sub(r'[^A-Za-z0-9_]', '_', sub_name)}")
            subset.CreateElementTypeAttr().Set(UsdGeom.Tokens.face)
            subset.CreateFamilyNameAttr().Set("materialBind")
            subset.CreateIndicesAttr().Set(Vt.IntArray.FromNumpy(faces.astype(np.int32)))
            if key in looks:
                UsdShade.MaterialBindingAPI.Apply(subset.GetPrim()).Bind(looks[key])
        if part.subsets:
            UsdGeom.Subset.SetFamilyType(mesh, "materialBind", UsdGeom.Tokens.partition)
        log(f"[import] mesh {pname}: {len(part.points)} vertices, {len(part.counts)} faces, {k} influences")
    stage.GetRootLayer().Save()


def _write_material(stage, path: str, info: dict, out_dir: str):
    from pxr import Gf, Sdf, UsdShade

    mat = UsdShade.Material.Define(stage, path)
    surf = UsdShade.Shader.Define(stage, f"{path}/Surface")
    surf.CreateIdAttr("UsdPreviewSurface")
    reader = UsdShade.Shader.Define(stage, f"{path}/st")
    reader.CreateIdAttr("UsdPrimvarReader_float2")
    reader.CreateInput("varname", Sdf.ValueTypeNames.String).Set("st")
    st = reader.CreateOutput("result", Sdf.ValueTypeNames.Float2)
    tex = info["textures"]
    const = info["constants"]

    def texture(role: str, file: str, raw: bool):
        t = UsdShade.Shader.Define(stage, f"{path}/{role}")
        t.CreateIdAttr("UsdUVTexture")
        t.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(_copy_texture(file, out_dir))
        t.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(st)
        t.CreateInput("wrapS", Sdf.ValueTypeNames.Token).Set("repeat")
        t.CreateInput("wrapT", Sdf.ValueTypeNames.Token).Set("repeat")
        t.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("raw" if raw else "sRGB")
        return t

    def out(t, channel: str, kind):
        return t.CreateOutput(channel, kind)

    if "diffuse" in tex and os.path.exists(tex["diffuse"][0]):
        t = texture("diffuse", tex["diffuse"][0], raw=False)
        if "tint" in const:  # a tint over the texture (MDL materials of shared texture atlases)
            c = [float(x) for x in list(const["tint"])[:3]]
            t.CreateInput("scale", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(*c, 1.0))
        surf.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(out(t, "rgb", Sdf.ValueTypeNames.Float3))
    else:
        c = np.array([float(x) for x in list(const.get("diffuse", (0.5, 0.5, 0.5)))[:3]])
        c = c * np.array([float(x) for x in list(const.get("tint", (1.0, 1.0, 1.0)))[:3]])
        surf.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*c.tolist()))
    if "normal" in tex and os.path.exists(tex["normal"][0]):
        t = texture("normal", tex["normal"][0], raw=True)
        t.CreateInput("scale", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(2, 2, 2, 1))
        t.CreateInput("bias", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(-1, -1, -1, 0))
        surf.CreateInput("normal", Sdf.ValueTypeNames.Normal3f).ConnectToSource(out(t, "rgb", Sdf.ValueTypeNames.Float3))
    for role, channel_default in (("roughness", "r"), ("metallic", "r")):
        if role in tex and os.path.exists(tex[role][0]):
            t = texture(role, tex[role][0], raw=True)
            ch = tex[role][1] if tex[role][1] in ("r", "g", "b", "a") else channel_default
            surf.CreateInput(role, Sdf.ValueTypeNames.Float).ConnectToSource(out(t, ch, Sdf.ValueTypeNames.Float))
        elif "orm" in tex and os.path.exists(tex["orm"][0]):
            t = UsdShade.Shader(stage.GetPrimAtPath(f"{path}/orm")) or texture("orm", tex["orm"][0], raw=True)
            surf.CreateInput(role, Sdf.ValueTypeNames.Float).ConnectToSource(
                out(t, "g" if role == "roughness" else "b", Sdf.ValueTypeNames.Float))
        else:
            v = const.get(role, 0.6 if role == "roughness" else 0.0)
            surf.CreateInput(role, Sdf.ValueTypeNames.Float).Set(float(v if np.isscalar(v) else list(v)[0]))
    if "opacity" in tex and os.path.exists(tex["opacity"][0]):
        t = texture("opacity", tex["opacity"][0], raw=True)
        ch = tex["opacity"][1] if tex["opacity"][1] in ("r", "g", "b", "a") else "r"
        surf.CreateInput("opacity", Sdf.ValueTypeNames.Float).ConnectToSource(out(t, ch, Sdf.ValueTypeNames.Float))
        surf.CreateInput("opacityThreshold", Sdf.ValueTypeNames.Float).Set(float(const.get("opacityThreshold", 0.4)))
    mat.CreateSurfaceOutput().ConnectToSource(surf.ConnectableAPI(), "surface")
    return mat
