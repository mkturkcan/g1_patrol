"""Import a character for the animated pedestrians: e.g. a MetaHuman exported from Unreal Engine by
``scripts/assets/ue/export_metahumans.py`` (USD or FBX), or any skinned humanoid (FBX, glTF, USD).

1. FBX / glTF / OBJ files are converted to USD with Isaac Sim's asset converter (headless Kit app).
2. Every part (body, face, clothing; hair cards and other unskinned meshes attached to the head) is merged onto one
   skeleton in metres, +z up (:mod:`g1_patrol.humans.importer`): ``<out>/<name>/<name>.usda`` with its textures.
3. Its motion library is built (gait cycles, styles and idles retargeted onto its skeleton;
   ``scripts/assets/build_people_motions.py``), after which the crowds draw it among the other characters
   (``G1_PATROL_PEOPLE_EXTRA_WEIGHT``, default 2; ``G1_PATROL_PEOPLE_ONLY=name1,name2`` to draw only some).

``--inputs`` takes files, or export directories: one with a ``manifest.json`` (from the Unreal export script) gives its
parts; otherwise every USD/FBX/glTF file in it is a part. ``<out>`` defaults to ``~/.cache/g1_patrol/characters``.
Nothing is redistributed; the files are read as data.

Usage:
    python scripts/assets/import_character.py --name Ada --inputs /data/mh_export/Ada [--lod 2]
    python scripts/assets/import_character.py --name Ada --inputs Ada_body.fbx Ada_face.fbx Ada_hair.fbx
"""

import argparse
import asyncio
import json
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(REPO, "src"))
sys.path.insert(0, os.path.join(REPO, "scripts", "assets"))

USD = (".usd", ".usda", ".usdc", ".usdz")
CONVERT = (".fbx", ".glb", ".gltf", ".obj")


def part_files(inputs: list[str]) -> tuple[list[str], dict]:
    files, manifest = [], {}
    for item in inputs:
        if os.path.isdir(item):
            mf = os.path.join(item, "manifest.json")
            if os.path.exists(mf):
                manifest = json.load(open(mf))
                files += [os.path.join(item, c["file"]) for c in manifest.get("components", []) if c.get("file")]
            else:
                files += sorted(os.path.join(item, f) for f in os.listdir(item) if f.lower().endswith(USD + CONVERT))
        else:
            files.append(item)
    return files, manifest


def convert(files: list[str], tmp: str, gpu: int, animations: bool = False):
    """FBX/glTF/OBJ -> USD with Isaac Sim's asset converter (skeletons, skinning and textures kept); returns the
    files and the Kit app (closed by the caller once done: closing it ends the process)."""
    todo = [f for f in files if f.lower().endswith(CONVERT)]
    if not todo:
        return files, None
    from isaacsim import SimulationApp

    app = SimulationApp({"headless": True, "active_gpu": gpu, "physics_gpu": gpu, "multi_gpu": False})
    import omni.kit.app

    omni.kit.app.get_app().get_extension_manager().set_extension_enabled_immediate("omni.kit.asset_converter", True)
    import omni.kit.asset_converter as converter

    async def run(src, dst):
        ctx = converter.AssetConverterContext()
        ctx.ignore_animations = not animations
        ctx.ignore_materials = False
        ctx.embed_textures = False
        ctx.export_preview_surface = True
        ctx.use_meter_as_world_unit = True
        task = converter.get_instance().create_converter_task(src, dst, None, ctx)
        ok = await task.wait_until_finished()
        return ok, task.get_error_message()

    out = []
    for f in files:
        if f not in todo:
            out.append(f)
            continue
        dst = os.path.join(tmp, os.path.splitext(os.path.basename(f))[0], os.path.splitext(os.path.basename(f))[0] + ".usd")
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        future = asyncio.ensure_future(run(os.path.abspath(f), dst))
        while not future.done():
            omni.kit.app.get_app().update()
        ok, error = future.result()
        print(f"[character] converted {f}: {'ok' if ok else 'FAILED ' + str(error)}", flush=True)
        if ok:
            out.append(dst)
    return out, app


def hair_color(params: dict) -> tuple[float, float, float]:
    """An approximate base color of MetaHuman hair from its material's melanin and redness (0..1; dark brown when
    absent)."""
    scalar = {k.lower(): v for p in params for k, v in p.get("scalar", {}).items() if v is not None}
    melanin = next((v for k, v in scalar.items() if "melanin" in k and "random" not in k), 0.8)
    redness = next((v for k, v in scalar.items() if "redness" in k), 0.2)
    blond, black, red = (0.55, 0.42, 0.25), (0.02, 0.015, 0.012), (0.35, 0.12, 0.05)
    t = min(max(melanin, 0.0), 1.0) ** 0.5
    c = [(1 - t) * a + t * b for a, b in zip(blond, black)]
    r = min(max(redness, 0.0), 1.0) * (1 - t) * 0.8
    return tuple((1 - r) * x + r * y for x, y in zip(c, red))


def hair_materials(path: str, manifest: dict, export_dir: str):
    """Hair cards (manifest components of kind hair_cards) get a hair material: the groom's color, the cards' coverage
    texture as a cutout opacity (the baked groom materials of the export are not usable)."""
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade

    from g1_patrol.humans.importer import _copy_texture

    stage = Usd.Stage.Open(path)
    root = stage.GetDefaultPrim().GetPath()
    out_dir = os.path.dirname(path)
    for comp in manifest.get("components", []):
        if comp.get("kind") != "hair_cards":
            continue
        stem = os.path.splitext(comp["file"])[0]
        meshes = [p for p in stage.Traverse() if p.IsA(UsdGeom.Mesh) and p.GetName().startswith(stem)]
        if not meshes:
            continue
        mat_path = f"{root}/Looks/Hair_{stem}"
        mat = UsdShade.Material.Define(stage, mat_path)
        surf = UsdShade.Shader.Define(stage, f"{mat_path}/Surface")
        surf.CreateIdAttr("UsdPreviewSurface")
        surf.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*hair_color(comp.get("materials", []))))
        surf.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.45)
        coverage = next((t for role, t in comp.get("textures", {}).items() if "coverage" in role.lower()), None)
        if coverage and os.path.exists(os.path.join(export_dir, coverage)):
            reader = UsdShade.Shader.Define(stage, f"{mat_path}/st")
            reader.CreateIdAttr("UsdPrimvarReader_float2")
            reader.CreateInput("varname", Sdf.ValueTypeNames.String).Set("st")
            tex = UsdShade.Shader.Define(stage, f"{mat_path}/coverage")
            tex.CreateIdAttr("UsdUVTexture")
            tex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(_copy_texture(os.path.join(export_dir, coverage), out_dir))
            tex.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(reader.CreateOutput("result", Sdf.ValueTypeNames.Float2))
            tex.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("raw")
            surf.CreateInput("opacity", Sdf.ValueTypeNames.Float).ConnectToSource(tex.CreateOutput("r", Sdf.ValueTypeNames.Float))
            surf.CreateInput("opacityThreshold", Sdf.ValueTypeNames.Float).Set(0.5)
        mat.CreateSurfaceOutput().ConnectToSource(surf.ConnectableAPI(), "surface")
        for mesh in meshes:
            for sub in [mesh] + [c for c in mesh.GetChildren() if c.IsA(UsdGeom.Subset)]:
                UsdShade.MaterialBindingAPI.Apply(sub).Bind(mat)
        print(f"[character] hair material for {stem}: {len(meshes)} meshes", flush=True)
    stage.GetRootLayer().Save()


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--name", required=True)
    parser.add_argument("--inputs", nargs="+", required=True)
    parser.add_argument("--out", default=None, help="Default: $G1_PATROL_CHARACTERS or ~/.cache/g1_patrol/characters, "
                                                    "where the crowds look for imported characters.")
    parser.add_argument("--lod", type=int, default=None, help="Level of detail to take from files that hold several.")
    parser.add_argument("--attach", default="head", help="Joint that unskinned meshes (hair cards) follow.")
    parser.add_argument("--style_zip", default=None, help="A local copy of the 100STYLE retarget's bvh.zip.")
    parser.add_argument("--gpu", type=int, default=0)
    args = parser.parse_args()

    from g1_patrol.humans import sources as S

    args.out = args.out or S.characters_root()
    files, manifest = part_files(args.inputs)
    assert files, "no character files"
    lod = args.lod if args.lod is not None else manifest.get("lod")
    out_dir = os.path.join(args.out, args.name)
    usd_files, app = convert(files, os.path.join(out_dir, "converted"), args.gpu)  # (kept, to inspect)
    from g1_patrol.humans import importer

    path = importer.build_character(usd_files, out_dir, args.name, lod=lod, attach=args.attach)
    export_dirs = [d for d in args.inputs if os.path.isdir(d) and os.path.exists(os.path.join(d, "manifest.json"))]
    if manifest and export_dirs:
        hair_materials(path, manifest, export_dirs[0])
    print(f"[character] {args.name}: {path}", flush=True)
    import build_people_motions as B

    from g1_patrol.humans import sources as S

    B.build({args.name: path}, S.default_root(), B.load_sources(S.default_root(), args.style_zip))
    if app is not None:
        app.close()


if __name__ == "__main__":
    main()
