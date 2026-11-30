"""Build the motion libraries of the pedestrian characters (:mod:`g1_patrol.humans`): gait cycles, style layers and
idles retargeted onto each character's skeleton.

Downloads what is missing into ``<root>/sources`` (``<root>``: ``$G1_PATROL_PEOPLE_MOTIONS`` or
``~/.cache/g1_patrol/people_motions``): Isaac Sim's People characters, biped skeleton and motion-library clips, and the
100STYLE retarget's BVH archive (4.7 GB; only the styles used are extracted). Writes ``<root>/<character>.npz`` for
Isaac Sim's People characters and for every character USD given with ``--characters`` (e.g. MetaHumans imported by
``scripts/assets/import_metahuman.py``). Nothing is redistributed; the files are parsed as data.

``--motions`` adds animations of one's own (e.g. exported from Unreal Engine by
``scripts/assets/ue/export_metahumans.py --animations``; USD, or FBX converted with Isaac Sim's asset converter) to
every library: walks (names with walk/jog/stroll) give gait cycles, preferred over the built-in ones at the same speed,
and idles (idle/stand/wait/talk/phone/text) are added to the idles; ``motions.json``'s optional ``"kinds"`` (clip name ->
walk, idle or skip) overrides the names.

Usage:
    python -I scripts/assets/build_people_motions.py [--root DIR] [--characters NAME=PATH.usd ...] [--style_zip ZIP]
        [--motions DIR ...]
"""

import argparse
import os
import sys
import urllib.request
import zipfile

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(REPO, "src"))

from g1_patrol.humans import io, library  # noqa: E402
from g1_patrol.humans import sources as S  # noqa: E402


def fetch(url: str, path: str) -> str:
    if not os.path.exists(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        print(f"[motions] downloading {url}", flush=True)
        urllib.request.urlretrieve(url, path + ".part")
        os.replace(path + ".part", path)
    return path


def load_sources(root: str, style_zip: str | None = None) -> list:
    """The motion-capture sources of every library (downloaded into ``<root>/sources`` when missing)."""
    src = os.path.join(root, "sources")
    nv = lambda rel: fetch(f"{S.NVIDIA}/{rel}", os.path.join(src, "nvidia", rel))  # noqa: E731
    biped = io.read_usd_skeleton(nv(S.BIPED))

    def clip(rel):
        return io.read_usd_animation(nv(f"MotionLibrary/BuiltinActions/{rel}.usd"), rest_from=biped, name=rel.split("/")[-1])

    bvh_dir = os.path.join(src, "100style", "bvh")
    bind = fetch(S.STYLE_BIND, os.path.join(src, "100style", "Geno_bind.bvh"))
    wanted = [f"{s}_FW" for s in S.LAYERS] + [f"{s}_ID" for s in S.STYLE_IDLES]
    if not all(os.path.exists(os.path.join(bvh_dir, f"{w}.bvh")) for w in wanted):
        zip_path = style_zip or fetch(S.STYLE_ZIP, os.path.join(src, "100style", "bvh.zip"))
        with zipfile.ZipFile(zip_path) as z:
            for w in wanted:
                if not os.path.exists(os.path.join(bvh_dir, f"{w}.bvh")):
                    z.extract(f"bvh/{w}.bvh", os.path.dirname(bvh_dir))
    style = lambda name: io.read_bvh(os.path.join(bvh_dir, f"{name}.bvh"), rest_from=bind, name=name)  # noqa: E731

    sources = [library.Source(clip(w), "walk") for w in S.WALKS]
    sources.append(library.Source(clip(S.STAND), "stand"))
    sources += [library.Source(clip(i), "idle", style=i.split("/")[-1]) for i in S.NVIDIA_IDLES]
    sources += [library.Source(style(f"{s}_FW"), "layer", style=s) for s in S.LAYERS]
    sources += [library.Source(style(f"{s}_ID"), "idle", style=s) for s in S.STYLE_IDLES]
    return sources


WALK_WORDS = ("walk", "jog", "stroll")
IDLE_WORDS = ("idle", "stand", "wait", "talk", "phone", "text")


def own_motions(dirs: list[str], gpu: int = 0) -> list:
    """Sources from animation files of one's own (see the module docstring)."""
    import json

    files, kinds = [], {}
    for d in dirs:
        mf = os.path.join(d, "motions.json")
        if os.path.exists(mf):
            meta = json.load(open(mf))
            kinds.update(meta.get("kinds", {}))
            files += [os.path.join(d, a["file"]) for a in meta.get("animations", [])]
        else:
            files += sorted(os.path.join(d, f) for f in os.listdir(d)
                            if f.lower().endswith((".usd", ".usda", ".usdc", ".fbx")))
    out, tmp = [], None
    if any(f.lower().endswith(".fbx") for f in files):
        import tempfile

        import import_character

        tmp = tempfile.mkdtemp(prefix="g1_motions_")
        files, _ = import_character.convert(files, tmp, gpu, animations=True)
    for f in files:
        name = os.path.splitext(os.path.basename(f))[0]
        kind = kinds.get(name) or ("walk" if any(w in name.lower() for w in WALK_WORDS) else
                                   "idle" if any(w in name.lower() for w in IDLE_WORDS) else "skip")
        if kind == "skip":
            print(f"[motions] {name}: skipped (neither a walk nor an idle by its name)", flush=True)
            continue
        try:
            skel = io.read_usd_skeleton(f)
            clip = io.read_usd_animation(f, skel=skel, name=name)
        except Exception as e:  # noqa: BLE001
            print(f"[motions] {name}: unreadable ({e})", flush=True)
            continue
        print(f"[motions] {name}: {kind}, {clip.num_frames / clip.fps:.1f} s, {skel.profile} skeleton", flush=True)
        out.append(library.Source(clip, kind, style=name, weight=2.0))
    return out


def build(targets: dict[str, str], root: str, sources: list) -> dict[str, str]:
    """Build and save the library of every character ``name -> USD``; returns ``name -> library path``."""
    out = {}
    for name, path in targets.items():
        skel = io.read_usd_skeleton(path)
        print(f"[motions] {name}: {skel.profile} skeleton, {skel.num_joints} joints", flush=True)
        lib = library.build(skel, sources, log=lambda m: print("   ", m, flush=True))
        lib.meta["character"] = name
        lib.meta["usd"] = os.path.abspath(path) if "://" not in path else path
        out[name] = S.library_path(name, root)
        os.makedirs(root, exist_ok=True)
        lib.save(out[name])
        print(f"[motions] {name}: {len(lib.cycle_speed)} cycles ({lib.cycle_speed.min():.2f}-{lib.cycle_speed.max():.2f} "
              f"m/s), {len(lib.layer_names)} layers, {len(lib.idle_names)} idles -> {out[name]}", flush=True)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", default=S.default_root())
    parser.add_argument("--characters", nargs="*", default=[], help="Extra characters: NAME=PATH.usd")
    parser.add_argument("--nvidia", action=argparse.BooleanOptionalAction, default=True,
                        help="Build Isaac Sim's People characters too.")
    parser.add_argument("--style_zip", default=None, help="A local copy of the 100STYLE retarget's bvh.zip.")
    parser.add_argument("--motions", nargs="*", default=[], help="Folders of one's own walk and idle animations.")
    parser.add_argument("--gpu", type=int, default=0, help="GPU of the asset converter (FBX animations).")
    args = parser.parse_args()
    sources = load_sources(args.root, args.style_zip) + own_motions(args.motions, args.gpu)
    targets = {}
    if args.nvidia:
        src = os.path.join(args.root, "sources")
        targets.update({name: fetch(f"{S.NVIDIA}/{rel}", os.path.join(src, "nvidia", rel))
                        for name, rel in S.NVIDIA_CHARACTERS.items()})
    for item in args.characters:
        name, path = item.split("=", 1)
        targets[name] = path
    build(targets, args.root, sources)


if __name__ == "__main__":
    main()
