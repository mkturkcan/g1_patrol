"""Export MetaHumans, and animation sequences, from an Unreal Engine 5 project for g1_patrol's animated pedestrians.

Run in the Unreal Editor (Output Log > Cmd > Python, or File > Execute Python Script), e.g.:

    py "D:/g1_patrol/scripts/assets/ue/export_metahumans.py" --out "D:/mh_export"
    py "D:/g1_patrol/scripts/assets/ue/export_metahumans.py" --out "D:/mh_export" --assets /Game/MetaHumans/Ada/BP_Ada
    py "D:/g1_patrol/scripts/assets/ue/export_metahumans.py" --out "D:/mh_export" --animations /Game/Pedestrians --no-metahumans

USD export needs the "USD Importer" plugin (Edit > Plugins; it also exports). ``--format fbx`` does without it, but
then materials are not baked: their textures are exported as parameters instead, and the skin looks plainer.

For each MetaHuman blueprint (default: every ``BP_*`` under ``/Game/MetaHumans``), writes ``<out>/<Name>/``:

* ``manifest.json``: the components exported, their files and levels of detail, and their materials' parameters;
* ``<Component>.usda``: each skeletal mesh component (Body, Face, Torso, Legs, Feet, outfit pieces) at its level of
  detail (``--face_lod``, ``--body_lod``), its materials baked into textures (UsdPreviewSurface);
* ``<Groom>.usda``: the hair cards of each groom component (Hair, Eyebrows, Beard, ...) at ``--cards_lod``, and the
  cards' textures in ``textures/`` (the coverage texture becomes the cards' opacity).

With ``--animations <folders>``, every AnimSequence under them is written to ``<out>/animations/<name>.usda`` (its
skeleton and animation; or ``.fbx``), with ``animations/motions.json`` listing them for the motion libraries.

Then, on the simulation machine (copy ``<out>`` over first):

    python scripts/assets/import_character.py --name <Name> --inputs <out>/<Name>
    python scripts/assets/build_people_motions.py --motions <out>/animations

Nothing here modifies the project: assets are only read and exported.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import unreal

FACE_HINTS = ("face", "head")


def log(message: str):
    unreal.log(f"[g1_patrol export] {message}")


def warn(message: str):
    unreal.log_warning(f"[g1_patrol export] {message}")


# ------------------------------------------------------------------------------------------------------ discovery


def _class_name(asset_data) -> str:
    path = getattr(asset_data, "asset_class_path", None)
    return str(path.asset_name) if path is not None else str(asset_data.asset_class)


def metahuman_blueprints(root: str) -> list[str]:
    registry = unreal.AssetRegistryHelpers.get_asset_registry()
    out = []
    for a in registry.get_assets_by_path(root, recursive=True):
        name, package = str(a.asset_name), str(a.package_name)
        if name.startswith("BP_") and _class_name(a) == "Blueprint" and "/Common/" not in package:
            out.append(package)
    return sorted(out)


def anim_sequences(folders: list[str]) -> list[str]:
    registry = unreal.AssetRegistryHelpers.get_asset_registry()
    out = []
    for folder in folders:
        for a in registry.get_assets_by_path(folder, recursive=True):
            if _class_name(a) == "AnimSequence":
                out.append(str(a.package_name))
    return sorted(out)


def components(blueprint) -> list:
    """(variable name, component template) of every component a blueprint adds."""
    subsystem = unreal.get_engine_subsystem(unreal.SubobjectDataSubsystem)
    lib = unreal.SubobjectDataBlueprintFunctionLibrary
    get = getattr(lib, "get_associated_object", None) or lib.get_object
    out = []
    for handle in subsystem.k2_gather_subobject_data_for_blueprint(blueprint):
        data = lib.get_data(handle)
        obj = get(data)
        if obj is not None:
            out.append((str(lib.get_variable_name(data)), obj))
    return out


def _prop(obj, *names):
    for name in names:
        try:
            value = obj.get_editor_property(name)
        except Exception:
            continue
        if value is not None:
            return value
    return None


# ------------------------------------------------------------------------------------------------------- materials


def material_parameters(material) -> dict:
    """Names and values of a material's scalar, vector and texture parameters (for the record and the FBX route)."""
    mel = unreal.MaterialEditingLibrary
    out = {"name": material.get_name(), "path": material.get_path_name(), "scalar": {}, "vector": {}, "texture": {}}
    instance = isinstance(material, unreal.MaterialInstance)
    try:
        for n in mel.get_scalar_parameter_names(material):
            out["scalar"][str(n)] = mel.get_material_instance_scalar_parameter_value(material, n) if instance else None
        for n in mel.get_vector_parameter_names(material):
            v = mel.get_material_instance_vector_parameter_value(material, n) if instance else None
            out["vector"][str(n)] = [v.r, v.g, v.b, v.a] if v is not None else None
        for n in mel.get_texture_parameter_names(material):
            t = mel.get_material_instance_texture_parameter_value(material, n) if instance else None
            out["texture"][str(n)] = t.get_path_name() if t is not None else None
    except Exception as e:  # (parameter queries differ between engine versions)
        warn(f"parameters of {material.get_name()}: {e}")
    return out


def component_materials(component) -> list:
    try:
        return [m for m in component.get_materials() if m is not None]
    except Exception:
        return []


# ---------------------------------------------------------------------------------------------------------- export


def _task(obj, filename: str):
    task = unreal.AssetExportTask()
    task.set_editor_property("object", obj)
    task.set_editor_property("filename", filename)
    task.set_editor_property("automated", True)
    task.set_editor_property("prompt", False)
    task.set_editor_property("replace_identical", True)
    return task


def _usd_class(*names):
    for n in names:
        if hasattr(unreal, n):
            return getattr(unreal, n)
    raise RuntimeError(f"none of {names} in this engine: enable the USD Importer plugin, or use --format fbx")


def export_mesh(mesh, filename: str, lod: int, fmt: str, static: bool = False) -> bool:
    """A skeletal (or static) mesh at one level of detail: USD with its materials baked, or FBX (all LODs)."""
    os.makedirs(os.path.dirname(filename), exist_ok=True)
    task = _task(mesh, filename)
    if fmt == "usd":
        exporter = _usd_class("StaticMeshExporterUsd", "StaticMeshExporterUSD") if static else \
            _usd_class("SkeletalMeshExporterUsd", "SkeletalMeshExporterUSD")
        options = (_usd_class("StaticMeshExporterUSDOptions") if static else _usd_class("SkeletalMeshExporterUSDOptions"))()
        mesh_options = options.get_editor_property("mesh_asset_options")
        for name, value in (("bake_materials", True), ("lowest_mesh_lod", lod), ("highest_mesh_lod", lod)):
            try:
                mesh_options.set_editor_property(name, value)
            except Exception as e:
                warn(f"USD option {name}: {e}")
        options.set_editor_property("mesh_asset_options", mesh_options)
        task.set_editor_property("exporter", exporter())
        task.set_editor_property("options", options)
    else:
        options = unreal.FbxExportOption()
        for name, value in (("level_of_detail", True), ("collision", False), ("vertex_color", True),
                            ("export_morph_targets", False)):
            try:
                options.set_editor_property(name, value)
            except Exception:
                pass
        task.set_editor_property("options", options)
    ok = unreal.Exporter.run_asset_export_task(task)
    if not ok:
        warn(f"failed: {mesh.get_path_name()} -> {filename}")
    return bool(ok)


def export_texture(texture, filename: str) -> bool:
    os.makedirs(os.path.dirname(filename), exist_ok=True)
    ok = unreal.Exporter.run_asset_export_task(_task(texture, filename))
    if not ok:
        warn(f"failed: texture {texture.get_path_name()} -> {filename}")
    return bool(ok)


def export_animation(sequence, filename: str, fmt: str) -> bool:
    os.makedirs(os.path.dirname(filename), exist_ok=True)
    task = _task(sequence, filename)
    if fmt == "usd":
        task.set_editor_property("exporter", _usd_class("AnimSequenceExporterUSD", "AnimSequenceExporterUsd")())
        options = _usd_class("AnimSequenceExporterUSDOptions")()
        for name in ("include_preview_mesh", "b_include_preview_mesh"):
            try:
                options.set_editor_property(name, False)
            except Exception:
                pass
        task.set_editor_property("options", options)
    else:
        options = unreal.FbxExportOption()
        for name, value in (("export_preview_mesh", False), ("map_skeletal_motion_to_root", False)):
            try:
                options.set_editor_property(name, value)
            except Exception:
                pass
        task.set_editor_property("options", options)
    ok = unreal.Exporter.run_asset_export_task(task)
    if not ok:
        warn(f"failed: {sequence.get_path_name()} -> {filename}")
    return bool(ok)


def _textures_in(struct) -> dict:
    """Texture objects found among the editor properties of a struct (e.g. a groom's cards textures)."""
    found = {}
    for name in dir(struct):
        if name.startswith("_"):
            continue
        try:
            value = struct.get_editor_property(name)
        except Exception:
            continue
        values = value if isinstance(value, (list, tuple, unreal.Array)) else [value]
        for k, v in enumerate(values):
            if isinstance(v, unreal.Texture):
                found[name if len(values) == 1 else f"{name}_{k}"] = v
    return found


def export_groom_cards(groom, out_dir: str, stem: str, lod: int, fmt: str) -> dict | None:
    """The hair cards meshes of a groom (the description nearest to ``lod``) and their textures."""
    cards = _prop(groom, "hair_groups_cards") or []
    best = None
    for k, desc in enumerate(cards):
        mesh = _prop(desc, "imported_mesh", "procedural_mesh")
        lod_index = _prop(desc, "lod_index")
        if mesh is None:
            continue
        key = abs((lod_index if lod_index is not None and lod_index >= 0 else 0) - lod)
        if best is None or key < best[0]:
            best = (key, k, desc, mesh)
    if best is None:
        warn(f"{groom.get_name()}: no hair cards meshes (generate cards in the groom asset first)")
        return None
    _, k, desc, mesh = best
    ext = "usda" if fmt == "usd" else "fbx"
    filename = os.path.join(out_dir, f"{stem}.{ext}")
    entry = {"name": stem, "kind": "hair_cards", "groom": groom.get_path_name(), "file": f"{stem}.{ext}",
             "mesh": mesh.get_path_name(), "lod": _prop(desc, "lod_index"), "textures": {}}
    if not export_mesh(mesh, filename, 0, fmt, static=True):
        return None
    textures = _prop(desc, "textures")
    if textures is not None:
        for role, tex in _textures_in(textures).items():
            path = os.path.join(out_dir, "textures", f"{stem}_{role}.tga")
            if export_texture(tex, path):
                entry["textures"][role] = os.path.relpath(path, out_dir).replace("\\", "/")
    return entry


def export_metahuman(package: str, out_root: str, args) -> dict | None:
    blueprint = unreal.EditorAssetLibrary.load_asset(package)
    if blueprint is None:
        warn(f"cannot load {package}")
        return None
    name = blueprint.get_name()
    name = name[3:] if name.startswith("BP_") else name
    out_dir = os.path.join(out_root, name)
    ext = "usda" if args.format == "usd" else "fbx"
    manifest = {"name": name, "blueprint": package, "format": args.format,
                "engine": unreal.SystemLibrary.get_engine_version(), "lod": args.body_lod, "components": []}
    for var, comp in components(blueprint):
        if isinstance(comp, unreal.SkeletalMeshComponent):
            mesh = _prop(comp, "skeletal_mesh_asset", "skeletal_mesh")
            if mesh is None:
                continue
            face = any(h in var.lower() for h in FACE_HINTS)
            lod = args.face_lod if face else args.body_lod
            try:  # (fewer levels of detail than asked: the last one)
                lods = mesh.get_editor_property("lod_info")
                lod = min(lod, len(lods) - 1) if lods else lod
            except Exception:
                pass
            filename = os.path.join(out_dir, f"{var}.{ext}")
            if args.dry_run or export_mesh(mesh, filename, lod, args.format):
                manifest["components"].append({
                    "name": var, "kind": "face" if face else "skeletal", "file": f"{var}.{ext}",
                    "mesh": mesh.get_path_name(), "lod": lod,
                    "skeleton": _prop(mesh, "skeleton").get_path_name() if _prop(mesh, "skeleton") else None,
                    "materials": [material_parameters(m) for m in component_materials(comp)],
                })  # fmt: skip
                log(f"{name}: {var} ({mesh.get_name()}, LOD {lod})")
        elif type(comp).__name__ == "GroomComponent":
            groom = _prop(comp, "groom_asset")
            if groom is None or args.dry_run:
                continue
            entry = export_groom_cards(groom, out_dir, var, args.cards_lod, args.format)
            if entry is not None:
                entry["materials"] = [material_parameters(m) for m in component_materials(comp)]
                manifest["components"].append(entry)
                log(f"{name}: {var} hair cards ({groom.get_name()})")
    if args.format == "fbx" and not args.dry_run:  # (no baking: export the textures the materials use)
        for comp in manifest["components"]:
            for mat in comp.get("materials", []):
                for param, path in mat["texture"].items():
                    if not path:
                        continue
                    tex = unreal.EditorAssetLibrary.load_asset(path.split(".")[0])
                    if tex is None:
                        continue
                    rel = f"textures/{tex.get_name()}.tga"
                    if export_texture(tex, os.path.join(out_dir, rel)):
                        mat.setdefault("files", {})[param] = rel
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)
    log(f"{name}: {len(manifest['components'])} components -> {out_dir}")
    return manifest


def main(argv):
    parser = argparse.ArgumentParser(prog="export_metahumans", description=__doc__.splitlines()[0])
    parser.add_argument("--out", required=True, help="Output folder (on this machine).")
    parser.add_argument("--assets", nargs="*", default=None, help="MetaHuman blueprints (default: all under --root).")
    parser.add_argument("--root", default="/Game/MetaHumans")
    parser.add_argument("--metahumans", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--animations", nargs="*", default=[], help="Content folders whose AnimSequences to export.")
    parser.add_argument("--format", default="usd", choices=("usd", "fbx"))
    parser.add_argument("--face_lod", type=int, default=2, help="Face LOD (MetaHuman faces: 0-7; 2 ~ 15k triangles).")
    parser.add_argument("--body_lod", type=int, default=1, help="LOD of the body and clothing (0-3).")
    parser.add_argument("--cards_lod", type=int, default=2, help="LOD whose hair cards to export.")
    parser.add_argument("--dry_run", action="store_true", help="List what would be exported.")
    args = parser.parse_args(argv)
    out = os.path.abspath(args.out)
    if args.metahumans:
        packages = args.assets or metahuman_blueprints(args.root)
        log(f"{len(packages)} MetaHuman blueprints: {packages}")
        for package in packages:
            export_metahuman(package, out, args)
    if args.animations:
        ext = "usda" if args.format == "usd" else "fbx"
        listing = []
        for package in anim_sequences(args.animations):
            seq = unreal.EditorAssetLibrary.load_asset(package)
            if seq is None:
                continue
            filename = os.path.join(out, "animations", f"{seq.get_name()}.{ext}")
            skeleton = _prop(seq, "skeleton")
            if args.dry_run or export_animation(seq, filename, args.format):
                listing.append({"name": seq.get_name(), "file": f"{seq.get_name()}.{ext}", "asset": package,
                                "skeleton": skeleton.get_path_name() if skeleton else None,
                                "length_s": float(_prop(seq, "sequence_length") or 0.0)})
        os.makedirs(os.path.join(out, "animations"), exist_ok=True)
        with open(os.path.join(out, "animations", "motions.json"), "w") as f:
            json.dump({"engine": unreal.SystemLibrary.get_engine_version(), "animations": listing}, f, indent=2)
        log(f"{len(listing)} animations -> {os.path.join(out, 'animations')}")


if __name__ == "__main__":
    main(sys.argv[1:])
