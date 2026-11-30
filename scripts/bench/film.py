"""Film one robot's episode of a traced Sidestep run (``scripts/bench/run.py --trace``) in the benchmark's world.

The robot and the people are replayed kinematically from the trace: the robot's pose and joints at every rendered
frame of the run (50 Hz), the pedestrians' positions at every step (10 Hz; interpolated between steps). The people are
drawn as the benchmark's animated characters and filmed, with the robot, by the demo's smoothed follow camera
(``scripts/demo/nyc_demo.py``); nothing is simulated. Writes the clip (``--out``, 25 frames per second, up to the
frame before the robot's episode ended) and, next to it, a JSON file with each frame's episode time.

With ``--camera head`` the robot's own head camera is rendered instead (the benchmark's camera on the same link, with
its depth), and nothing is filmed: for each episode time in ``--moments``, the frames that a realism transfer of the
robot's view at that moment would take are saved (``--out`` is then a directory): the last ``--continuous_s`` seconds
at 25 frames per second, and the frames of the robot's last 17 decisions (from the run's ``decisions.jsonl``).

Usage:
    python scripts/bench/film.py --run logs/bench_film/<label>/<cell> --robot 5 --out media/sidestep/<name>.mp4 \\
        --device cuda:0 --kit_args=--/renderer/multiGpu/activeCudaGpus=0, physics=isaacsim_physx
"""

import argparse
import contextlib
import json
import os
import sys

import numpy as np

from isaaclab.app import add_launcher_args, launch_simulation

import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils import resolve_task_config, setup_preset_cli

import g1_patrol.tasks  # noqa: F401

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.dirname(os.path.dirname(HERE))
DEMO = os.path.join(PROJECT, "scripts", "demo")


def main(argv):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", required=True, help="Directory of the traced run (config.json, trace_r<robot>.npz).")
    parser.add_argument("--robot", type=int, required=True)
    parser.add_argument("--out", required=True, help="The clip (.mp4).")
    parser.add_argument("--camera", default="chase", choices=("chase", "drone", "side", "head"))
    parser.add_argument("--moments", type=float, nargs="*", default=(),
                        help="head: episode times (s) of the decisions whose views are saved.")
    parser.add_argument("--continuous_s", type=float, default=8.0,
                        help="head: seconds of continuous video saved before each moment.")
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--warmup_frames", type=int, default=40, help="Frames rendered first (textures stream in).")
    parser.add_argument("--task", default="G1Patrol-Navigate-NYC-GameView")
    parser.add_argument("--people", default=os.environ.get("G1_PATROL_PEOPLE", "v1"), choices=("v1", "v2"),
                        help="v1: the benchmark's animated characters (scripts/demo/people.py); v2: g1_patrol.humans "
                             "(also $G1_PATROL_PEOPLE=v2, which every script that draws people follows).")
    add_launcher_args(parser)
    args, remaining = setup_preset_cli(parser, argv)
    sys.argv = [sys.argv[0], *remaining]  # Hydra overrides only

    from g1_patrol.bench.protocol import SETUPS
    from g1_patrol.tasks.navigation.nyc.terrain_cfg import nyc_terrain_generator_cfg

    config = json.load(open(os.path.join(args.run, "config.json")))
    trace = np.load(os.path.join(args.run, f"trace_r{args.robot}.npz"))
    episode = json.loads(str(trace["episode"]))
    env_cfg, _ = resolve_task_config(args.task, "rsl_rl_cfg_entry_point", play_mode=True)
    env_cfg.scene.terrain.max_init_terrain_level = None
    env_cfg.curriculum.levels = None
    env_cfg.scene.num_envs = config["num_envs"]
    env_cfg.scene.terrain.terrain_generator = nyc_terrain_generator_cfg(kinds=list(SETUPS[config["setup"]].kinds))
    head = args.camera == "head"
    if not head:  # (the head camera, as the benchmark renders it, only for --camera head)
        env_cfg.scene.head_rgb = None
    env_cfg.actions.walker.debug_vis = False
    env_cfg.seed = config["seed"]
    args.enable_cameras = True  # (the follow camera's render product: Kit's rendering and Replicator)
    with launch_simulation(env_cfg, args), contextlib.ExitStack() as cleanup:
        import carb
        import gymnasium as gym
        import imageio.v2 as imageio
        import omni.kit.app
        import omni.usd
        import torch
        from pxr import Gf, Sdf, Usd, UsdGeom

        sys.path.insert(0, DEMO)
        from nyc_demo import FollowCamera, _camera_bounds

        if args.people == "v2":
            os.environ["G1_PATROL_PEOPLE"] = "v2"
        from people import AnimatedCrowd

        from g1_patrol.tasks.navigation.config.b2w.camera_look import CLIPS
        from g1_patrol.tasks.navigation.nyc.terrain import NycTerrainGenerator

        env = gym.make(args.task, cfg=env_cfg)
        cleanup.callback(env.close)
        base = env.unwrapped
        env.reset()
        dev = base.device
        e = args.robot
        scenario = base.command_manager.get_term("nyc")
        robot = base.scene["robot"]
        assert list(robot.joint_names) == [str(x) for x in trace["joint_names"]], "joint order differs from the trace"
        stage = omni.usd.get_context().get_stage()
        settings = carb.settings.get_settings()
        settings.set("/rtx/post/dlss/execMode", 2)

        # the filmed robot's tile, from the trace (the people's positions are relative to its center)
        row, col = int(trace["tile_row"]), int(trace["tile_col"])
        scenario.tile_row[e], scenario.tile_col[e] = row, col
        scenario.tile_center[e] = torch.as_tensor(trace["tile_center"], device=dev, dtype=scenario.tile_center.dtype)
        center = trace["tile_center"]
        layout = NycTerrainGenerator.latest.layouts[(row, col)]

        # every other robot hidden; the filmed one posed from the trace at every frame. The renderer draws the robot's
        # links from their USD transforms, which the physics does not write back: the links' poses (forward kinematics
        # of the traced root pose and joints) are written to USD at every frame
        n = base.num_envs
        for k in range(n):
            if k != e:
                UsdGeom.Imageable(stage.GetPrimAtPath(f"/World/envs/env_{k}/Robot")).MakeInvisible()
        robot_path = f"/World/envs/env_{e}/Robot"
        root_inv = UsdGeom.Xformable(stage.GetPrimAtPath(robot_path)).ComputeLocalToWorldTransform(
            Usd.TimeCode.Default()).GetInverse()
        link_ops = []
        for name in robot.body_names:
            ops = {op.GetOpName(): op for op in UsdGeom.Xformable(stage.GetPrimAtPath(f"{robot_path}/{name}")).GetOrderedXformOps()}
            link_ops.append((ops["xformOp:translate"], ops["xformOp:orient"]))
        vec_type, quat_type = type(link_ops[0][0].Get()), type(link_ops[0][1].Get())

        def pose_robot(f):
            robot.write_root_link_pose_to_sim_index(
                root_pose=torch.as_tensor(trace["root"][f][None], device=dev, dtype=torch.float32), env_ids=[e])
            robot.write_joint_position_to_sim_index(
                position=torch.as_tensor(trace["joints"][f][None], device=dev, dtype=torch.float32), env_ids=[e])
            base.sim.forward()
            pos = _t(robot.data.body_pos_w)[e].cpu().numpy().astype(float)
            quat = _t(robot.data.body_quat_w)[e].cpu().numpy().astype(float)  # (x, y, z, w)
            for (t_op, q_op), p, q in zip(link_ops, pos, quat):
                world = Gf.Matrix4d(Gf.Rotation(Gf.Quatd(q[3], q[0], q[1], q[2])), Gf.Vec3d(*p))
                local = world * root_inv
                r = local.ExtractRotationQuat()
                t_op.Set(vec_type(*local.ExtractTranslation()))
                q_op.Set(quat_type(r.GetReal(), *r.GetImaginary()))

        # the people: the benchmark's animated characters, posed from the trace (interpolated between steps)
        crowd = AnimatedCrowd(scenario, [e], str(CLIPS), root="/World/Demo/FilmPeople")
        steps = trace["step"]
        ped_pos, ped_vel, ped_mode, ped_dir = (trace[k] for k in ("ped_pos", "ped_vel", "ped_mode", "ped_dir"))
        way = scenario.walking_direction().clone()
        scenario.walking_direction = lambda: way

        def pose_people(s: int, frac: float, final: bool):
            """The people during step s (from record s to s + 1). In the episode's last step the environment is reset
            at its end, so record s + 1 holds the next episode's people: they walk on from record s instead."""
            a, b = min(s, len(steps) - 1), min(s + 1, len(steps) - 1)
            if final:
                pos = ped_pos[a] + ped_vel[a] * frac * float(trace["step_dt"])
                vel, mode, way_e = ped_vel[a], ped_mode[a], ped_dir[a]
            else:
                pos = (1 - frac) * ped_pos[a] + frac * ped_pos[b]
                vel, mode, way_e = ped_vel[b], ped_mode[b], ped_dir[b]
            scenario.ped_pos[e] = torch.as_tensor(pos, device=dev, dtype=scenario.ped_pos.dtype)
            scenario.ped_vel[e] = torch.as_tensor(vel, device=dev, dtype=scenario.ped_vel.dtype)
            scenario.ped_mode[e] = torch.as_tensor(mode, device=dev, dtype=scenario.ped_mode.dtype)
            way[e] = torch.as_tensor(way_e, device=dev, dtype=way.dtype)

        if head:
            _save_head_views(args, e, base, trace, config, pose_robot, pose_people, crowd)
            return

        camera = FollowCamera(stage, "/World/Demo/Cameras/film", episode["kind"], args.width, args.height, args.camera)
        partition = camera.camera.GetPrim().CreateAttribute("omni:scenePartition", Sdf.ValueTypeNames.Token)
        partition.Set(f"env_{e}")  # (the filmed robot's environment; the dressing and the characters are shared)
        bounds = _camera_bounds(layout, center, inside_shed=args.camera == "chase")

        def render():
            play = settings.get("/app/player/playSimulations")
            settings.set("/app/player/playSimulations", False)
            omni.kit.app.get_app().update()
            settings.set("/app/player/playSimulations", bool(play))
            return camera.frame()

        # the frames of the episode: rendered during steps before the one after which the robot was inactive (it is
        # reset to a new start at the end of its last step)
        frame_step, active = trace["frame_step"], trace["active"]
        last = int(np.argmax(~active)) if (~active).any() else len(active)  # (first step record after the end)
        per_step = int(round(float(trace["step_dt"]) / float(trace["frame_dt"])))
        frames = [f for f in range(len(frame_step)) if frame_step[f] < last]
        frames = frames[::2]  # 25 per second
        frame_dt = 2 * float(trace["frame_dt"])
        writer = imageio.get_writer(args.out, fps=1.0 / frame_dt, codec="libx264", quality=9, macro_block_size=8)
        cleanup.callback(writer.close)
        times = []

        def pose(f, dt):
            pose_robot(f)
            s = int(frame_step[f])
            j = f - int(np.searchsorted(frame_step, s))  # (the frame's index within its step)
            pose_people(s, min(1.0, (j + 1) / per_step), final=s >= last - 1)
            crowd.update(dt)
            pos = trace["root"][f][:3]
            q = trace["root"][f][3:]  # (x, y, z, w)
            yaw = float(np.arctan2(2 * (q[3] * q[2] + q[0] * q[1]), 1 - 2 * (q[1] ** 2 + q[2] ** 2)))
            camera.update(pos, yaw, center, dt, bounds)

        for _ in range(args.warmup_frames):  # (the first frame, until textures and the camera have settled)
            pose(frames[0], frame_dt)
            render()
        # the demo's check of every clip: people appearing or vanishing in view, characters moving backwards
        events, prev, details = {"appeared": 0, "vanished": 0, "backward": 0}, None, []
        for f in frames:
            pose(f, frame_dt)
            image = render()
            if image is None:
                continue
            visible, view = crowd.visible[0].copy(), camera.in_view(crowd.points[0])
            dist = np.linalg.norm(crowd.points[0] - camera.eye, axis=-1)
            if prev is not None:
                for kind, hit in (("appeared", visible & ~prev[0] & view), ("vanished", ~visible & prev[0] & prev[1])):
                    events[kind] += int(hit.sum())
                    details.extend({"event": kind, "frame": len(times), "slot": int(k), "distance_m": round(float(
                        (dist if kind == "appeared" else prev[2])[k]), 1)} for k in np.flatnonzero(hit))
            back = crowd.backward[0] & visible & view
            events["backward"] += int(back.sum())
            details.extend({"event": "backward", "frame": len(times), "slot": int(k), "distance_m": round(float(dist[k]), 1)}
                           for k in np.flatnonzero(back))
            prev = (visible, view, dist)
            writer.append_data(np.ascontiguousarray(image))
            s = int(frame_step[f])
            times.append(round(float(trace["t"][s]) + (f - int(np.searchsorted(frame_step, s)) + 1) * float(trace["frame_dt"]), 3))
        with open(os.path.splitext(args.out)[0] + ".json", "w") as fh:
            json.dump({"run": args.run, "robot": e, "episode": episode, "fps": 1.0 / frame_dt, "t": times,
                       "people_in_view": events, "people_events": details}, fh)
        print(f"[film] {args.out}: {len(times)} frames, episode {episode['outcome']} at {episode['time']} s; people in "
              f"view: {events['appeared']} appeared, {events['vanished']} vanished, {events['backward']} "
              f"character-frames moving backwards (nearest event "
              f"{min((x['distance_m'] for x in details), default=float('nan'))} m)", flush=True)


def _save_head_views(args, e, base, trace, config, pose_robot, pose_people, crowd):
    """The robot's head camera (color and depth) at every simulated frame from the first saved one on; for each moment,
    the frames a transfer of its view takes are saved (see the module docstring). The benchmark's head camera prim (same
    mount and intrinsics) is rendered by Kit, like the follow camera, since the sensor's own renderer takes the robot's
    pose from the physics, which this playback does not step."""
    import carb
    import omni.kit.app
    import omni.replicator.core as rep
    import omni.usd
    from pxr import Sdf

    from g1_patrol.tasks.navigation.config.g1.gameview_env_cfg import HEAD_CAMERA_SIZE

    path = f"/World/envs/env_{e}/Robot/torso_link/head_rgb"
    prim = omni.usd.get_context().get_stage().GetPrimAtPath(path)
    assert prim.IsValid(), path
    prim.CreateAttribute("omni:scenePartition", Sdf.ValueTypeNames.Token).Set(f"env_{e}")
    product = rep.create.render_product(path, HEAD_CAMERA_SIZE)
    rgb_annotator = rep.AnnotatorRegistry.get_annotator("rgb")
    depth_annotator = rep.AnnotatorRegistry.get_annotator("distance_to_image_plane")
    rgb_annotator.attach(product)
    depth_annotator.attach(product)
    settings = carb.settings.get_settings()

    def render():
        play = settings.get("/app/player/playSimulations")
        settings.set("/app/player/playSimulations", False)
        omni.kit.app.get_app().update()
        settings.set("/app/player/playSimulations", bool(play))
        rgb, depth = rgb_annotator.get_data(), depth_annotator.get_data()
        if rgb is None or len(rgb) == 0 or depth is None or len(depth) == 0:
            return None
        depth = np.clip(np.nan_to_num(np.asarray(depth, dtype=np.float32), nan=60.0, posinf=60.0), 0.0, 60.0)
        return np.ascontiguousarray(np.asarray(rgb)[..., :3]), (depth * 1000).astype(np.uint16)  # (as run.py)

    # every simulated frame's episode time (a frame is rendered at the end of each physics substep group, 50 Hz)
    frame_step, frame_dt, step_dt = trace["frame_step"], float(trace["frame_dt"]), float(trace["step_dt"])
    per_step = int(round(step_dt / frame_dt))
    first = np.searchsorted(frame_step, frame_step)  # (each frame's step's first frame)
    times = np.array([float(trace["t"][int(s)]) for s in frame_step]) + (np.arange(len(frame_step)) - first + 1) * frame_dt
    decided = sorted(d["t"] for d in map(json.loads, open(os.path.join(args.run, "decisions.jsonl"))) if d["env"] == e)

    def frames_at(targets):
        targets = [x for x in targets if x >= times[0] - 1e-6]
        idx = [int(np.argmin(np.abs(times - x))) for x in targets]
        assert all(abs(times[i] - x) < 0.25 * frame_dt for i, x in zip(idx, targets)), "moment off the frame grid"
        return idx

    jobs = []
    for m in sorted(args.moments):
        n = int(round(args.continuous_s * 25)) + 1
        cont = frames_at(sorted(m - k * 0.04 for k in range(n)))
        dec = frames_at([t for t in decided if t <= m + 1e-6][-17:])
        assert dec and abs(times[dec[-1]] - m) < 0.25 * frame_dt, f"no decision of robot {e} at {m} s"
        jobs.append((m, cont, dec))
    if not jobs:
        return
    start = min(min(c[0], d[0]) for _, c, d in jobs)
    stop = max(max(c[-1], d[-1]) for _, c, d in jobs)
    os.makedirs(args.out, exist_ok=True)
    kept, pending = {}, list(jobs)
    for _ in range(args.warmup_frames):  # (textures stream in)
        pose_frame(start, frame_dt, pose_robot, pose_people, crowd, frame_step, per_step, trace)
        render()
    for f in range(start, stop + 1):
        pose_frame(f, frame_dt, pose_robot, pose_people, crowd, frame_step, per_step, trace)
        view = render()
        if any(f in c or f in d for _, c, d in pending):
            assert view is not None, f"no image at frame {f}"
            kept[f] = view
        while pending and pending[0][1][-1] <= f and pending[0][2][-1] <= f:
            m, cont, dec = pending.pop(0)
            np.savez_compressed(os.path.join(args.out, f"moment_t{m:07.2f}.npz"),
                                rgb=np.stack([kept[i][0] for i in cont]), depth=np.stack([kept[i][1] for i in cont]),
                                t=times[cont], rgb_dec=np.stack([kept[i][0] for i in dec]),
                                depth_dec=np.stack([kept[i][1] for i in dec]), t_dec=times[dec], robot=e, moment=m)
            print(f"[film] head views at t = {m:.2f} s: {len(cont)} continuous frames, {len(dec)} decision frames",
                  flush=True)
            needed = {i for _, c, d in pending for i in (*c, *d)}
            kept = {i: v for i, v in kept.items() if i in needed}


def pose_frame(f, dt, pose_robot, pose_people, crowd, frame_step, per_step, trace):
    """The traced robot and people at simulated frame ``f`` (as ``film.py``'s follow-camera clips pose them)."""
    pose_robot(f)
    s = int(frame_step[f])
    j = f - int(np.searchsorted(frame_step, s))
    active = trace["active"]
    last = int(np.argmax(~active)) if (~active).any() else len(active)
    pose_people(s, min(1.0, (j + 1) / per_step), final=s >= last - 1)
    crowd.update(dt)


def _t(x):
    return getattr(x, "torch", x)


if __name__ == "__main__":
    main(sys.argv[1:])
