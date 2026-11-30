"""Render a line-up of animated pedestrian characters (:mod:`g1_patrol.humans`) walking side by side, to check
characters, styles and the animation: each walks a scripted course (straight on, speeding up and slowing down, a
90-degree turn, a stop with idling, a reversal) while a camera tracks the group from the side.

Usage (headless):
    python scripts/demo/people_lineup.py --out lineup.mp4 [--characters F_Business_02 ...] [--styles "" OnPhoneLeft ...]
        [--speed 1.2] [--seconds 16] [--camera side|front|top] [--gpu 0]
"""

import argparse
import math
import os
import sys

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(REPO, "src"))


def course(t: np.ndarray, speed: float) -> tuple[np.ndarray, np.ndarray]:
    """Scripted velocity (m/s, world) at times ``t``: straight along +x at ``speed`` with a slow-down and speed-up,
    a left turn, a stop, a reversal, and back to walking."""
    v = np.zeros(t.shape + (2,))
    for i, s in enumerate(t):
        if s < 4.0:  # walk, easing from 0.5x to 1x
            v[i] = [speed * min(1.0, 0.5 + 0.25 * s), 0.0]
        elif s < 6.0:  # slow down to 0.5 m/s and back
            v[i] = [speed * (0.6 + 0.4 * abs(s - 5.0)), 0.0]
        elif s < 8.0:  # turn left over 1 s, then walk along +y
            a = min(1.0, s - 6.0) * math.pi / 2
            v[i] = speed * np.array([math.cos(a), math.sin(a)])
        elif s < 10.0:  # stop and stand
            v[i] = [0.0, 0.0]
        elif s < 13.0:  # walk back the way it came (a reversal)
            v[i] = [0.0, -speed]
        else:  # and turn towards +x again
            a = -math.pi / 2 + min(1.0, (s - 13.0) / 1.5) * math.pi / 2
            v[i] = speed * np.array([math.cos(a), math.sin(a)])
    return v


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", required=True)
    parser.add_argument("--characters", nargs="*", default=None, help="Character names (default: all with a library).")
    parser.add_argument("--styles", nargs="*", default=None, help="Styles, one per character (default: cycle).")
    parser.add_argument("--speed", type=float, default=1.25)
    parser.add_argument("--seconds", type=float, default=16.0)
    parser.add_argument("--fps", type=float, default=30.0)
    parser.add_argument("--spacing", type=float, default=1.8)
    parser.add_argument("--camera", default="side", choices=("side", "front", "top", "low"))
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--gpu", type=int, default=0)
    args = parser.parse_args()

    from isaacsim import SimulationApp

    app = SimulationApp({"headless": True, "width": args.width, "height": args.height, "active_gpu": args.gpu,
                         "physics_gpu": args.gpu, "multi_gpu": False})
    import imageio.v2 as imageio
    import omni.replicator.core as rep
    import omni.usd
    from pxr import Gf, Sdf, UsdGeom, UsdLux, UsdShade

    from g1_patrol.humans import crowd

    ctx = omni.usd.get_context()
    ctx.new_stage()
    stage = ctx.get_stage()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    # ground with a grid of joints (to see feet slide), sky and sun
    ground = UsdGeom.Mesh.Define(stage, "/World/Ground")
    size = 200.0
    ground.CreatePointsAttr([(-size, -size, 0), (size, -size, 0), (size, size, 0), (-size, size, 0)])
    ground.CreateFaceVertexCountsAttr([4])
    ground.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
    mat = UsdShade.Material.Define(stage, "/World/Looks/Ground")
    shader = UsdShade.Shader.Define(stage, "/World/Looks/Ground/Shader")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.42, 0.42, 0.4))
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.9)
    mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    UsdShade.MaterialBindingAPI.Apply(ground.GetPrim()).Bind(mat)
    lines = UsdGeom.BasisCurves.Define(stage, "/World/Grid")
    pts, counts = [], []
    for c in np.arange(-40.0, 40.01, 1.0):
        pts += [(c, -40.0, 0.002), (c, 40.0, 0.002), (-40.0, c, 0.002), (40.0, c, 0.002)]
        counts += [2, 2]
    lines.CreatePointsAttr(pts)
    lines.CreateCurveVertexCountsAttr(counts)
    lines.CreateTypeAttr("linear")
    lines.CreateWidthsAttr([0.01] * len(pts))
    lines.CreateDisplayColorAttr([(0.15, 0.15, 0.15)])
    UsdLux.DomeLight.Define(stage, "/World/Sky").CreateIntensityAttr(900.0)
    sun = UsdLux.DistantLight.Define(stage, "/World/Sun")
    sun.CreateIntensityAttr(2500.0)
    UsdGeom.Xformable(sun).AddRotateXYZOp().Set(Gf.Vec3f(40.0, 0.0, 35.0))

    chars = crowd.characters()
    names = args.characters or list(chars)
    styles = args.styles if args.styles is not None else list(crowd.STYLES)
    rng = np.random.default_rng(0)
    people = []
    for i, name in enumerate(names):
        style = styles[i % len(styles)]
        idle = crowd.STYLE_IDLE.get(style) or crowd.PLAIN_IDLES[i % len(crowd.PLAIN_IDLES)]
        people.append({"name": name, "style": style, "idle": idle, "path": f"/World/People/p{i}"})
    puppets = crowd.Puppets(people, rng, chars)
    n = len(people)
    print(f"[lineup] {n} characters: " + ", ".join(f"{q['name']}/{q['style'] or 'plain'}" for q in people), flush=True)

    cam = UsdGeom.Camera.Define(stage, "/World/Camera")
    cam.CreateFocalLengthAttr(28.0)
    cam_xf = UsdGeom.Xformable(cam)
    cam_op = cam_xf.AddTransformOp()
    product = rep.create.render_product("/World/Camera", (args.width, args.height))
    rgb = rep.AnnotatorRegistry.get_annotator("rgb")
    rgb.attach(product)

    dt = 1.0 / args.fps
    frames = int(args.seconds * args.fps)
    times = np.arange(frames) * dt
    vel = course(times, args.speed)
    offsets = (np.arange(n) - (n - 1) / 2) * args.spacing
    pos = np.zeros((n, 2))
    pos[:, 0] = -offsets  # one behind the other along the direction of travel (side by side in a side view)
    writer = imageio.get_writer(args.out, fps=args.fps, codec="libx264", quality=9, macro_block_size=8)

    def look_at(eye, target):
        m = Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye), Gf.Vec3d(*target), Gf.Vec3d(0, 0, 1)).GetInverse()
        cam_op.Set(m)

    warmup, written = 30, 0
    for f in range(-warmup, frames):
        k = max(f, 0)
        v = np.repeat(vel[k][None], n, 0)
        if f >= 0:
            pos += v * dt
        puppets.update(dt, pos.copy(), v, np.ones(n, dtype=bool), np.zeros(n))
        center = pos.mean(0)
        if args.camera == "side":
            look_at((center[0], center[1] - 4.0 - 1.1 * n * args.spacing, 1.3), (center[0], center[1], 0.9))
        elif args.camera == "front":
            d = vel[k] / max(np.linalg.norm(vel[k]), 1e-6) if np.linalg.norm(vel[k]) > 0.05 else np.array([1.0, 0.0])
            look_at((center[0] + 7 * d[0], center[1] + 7 * d[1], 1.6), (center[0], center[1], 0.9))
        elif args.camera == "low":
            look_at((center[0] + 1.0, center[1] - 6.0, 0.35), (center[0], center[1], 0.3))
        else:
            look_at((center[0] - 0.01, center[1], 12.0), (center[0], center[1], 0.0))
        rep.orchestrator.step(rt_subframes=1, delta_time=0.0, pause_timeline=False)
        if f < 0:
            continue
        image = rgb.get_data()
        if image is None or len(image) == 0:
            continue
        writer.append_data(np.ascontiguousarray(np.asarray(image)[..., :3]))
        written += 1
    writer.close()
    print(f"[lineup] {args.out}: {written} of {frames} frames", flush=True)
    app.close()


if __name__ == "__main__":
    main()
