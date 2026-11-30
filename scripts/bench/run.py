"""Run a model on Sidestep (:mod:`g1_patrol.bench`): each of ``--num_envs`` G1 robots plays one episode of the
setup, whose tile, difficulty, start, goal and pedestrians are fixed by ``--seed``, driven by the model's velocity
commands; the simulation waits for the model.

Each decision, a robot's head camera image (``G1Patrol-Navigate-NYC-GameView``; with ``--cosmos``, a realistic
transfer of it by NVIDIA Cosmos 3, ``scripts/bench/cosmos_frame_server.py``) goes to the model with what the track
gives (language: the task in words; marker: a destination marker drawn into the image; goal: the goal's position
relative to the robot), and the reply is executed: for the model's chunk (``Controller.chunk_steps`` navigation steps of
100 ms), or step by step as the plan the model returns (``Decision.plan``); a robot is asked again when its plan has
run out. A robot whose episode has ended stands still until all have.

Writes to ``--out``: ``episodes.jsonl`` (one line per robot: tile kind, level, outcome, time, distances, path length),
``decisions.jsonl`` (every decision), ``metrics.json`` (:func:`g1_patrol.bench.protocol.summarize`), ``config.json``
(the run's settings and the model's prompt) and with ``--record N`` the first N robots' views (5 frames per second of
decisions; the render next to the transfer with ``--cosmos``).

Usage:
    python scripts/bench/run.py --model gamescaling --server http://127.0.0.1:8000/v1 --setup sidewalk \\
        --track language --num_envs 32 --seed 1 --out logs/bench/gamescaling/sidewalk_language_s1 \\
        --device cuda:0 --kit_args=--/renderer/multiGpu/activeCudaGpus=0, physics=isaacsim_physx
"""

import argparse
import contextlib
import json
import math
import os
import sys
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor

from isaaclab.app import add_launcher_args, launch_simulation

from isaaclab_tasks.utils import resolve_task_config, setup_preset_cli

import g1_patrol.tasks  # noqa: F401

MODELS = ("gamescaling", "chat_vlm", "vlmnav", "egoactor", "citywalker", "forward", "idle", "goal_seeker",
          "vlmnav_rule", "internvla_n1", "internvla_n1_dual", "lightnav0", "dwa", "orca", "route_orca")
MAX_FAILURES = 0.005  # share of decisions whose model request or Cosmos transfer may fail in a valid run


def _t(x):
    return getattr(x, "torch", x)


def _rotation(q):
    """Rotation matrix of a quaternion in (x, y, z, w) order (Isaac Lab 3.0)."""
    import numpy as np

    x, y, z, w = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def _cosmos(url, seed, frames, depths_mm):
    """The Cosmos frame server's realistic version of a robot's latest render (same size), from its recent renders and
    depths (mm), or the render if the request fails three times."""
    import io

    import numpy as np
    import requests
    from PIL import Image

    buf = io.BytesIO()
    np.savez(buf, rgb=np.stack(frames), depth=np.stack(depths_mm).astype(np.uint16), seed=np.int64(seed))
    for attempt in range(3):
        try:
            r = requests.post(f"{url.rstrip('/')}/clip", data=buf.getvalue(), timeout=900,
                              headers={"Content-Type": "application/octet-stream"})
            r.raise_for_status()
            out = Image.open(io.BytesIO(r.content)).convert("RGB")
            h, w = frames[-1].shape[:2]
            return np.asarray(out.resize((w, h), Image.BILINEAR)), True
        except Exception as exc:  # noqa: BLE001 -- retried, then the render
            if attempt == 2:
                print(f"[bench] cosmos request failed: {exc}", flush=True)
                return frames[-1], False
            time.sleep(1.0 + attempt)


class _TransferStream:
    """The closed-loop realism track (``--transfer_stream``): one causal Cosmos3-Nano-Sim-Transfer session per robot
    and episode (``stream_transfer.Session``). Every navigation step, each robot's head camera gives a control frame
    (``capture``); every four frames (one latent frame) the robots' sessions generate the transfer of those frames
    from their own history, and the model sees, at each decision, the generated frame of that moment (``view``).
    Session frame 0 is 0.4 s before the first decision, so latents end at 1.0 + 0.4 k s: decisions must keep to that
    clock (``--plan_s 0.4 --full_stops``); a decision between latent ends sees the last generated frame (counted)."""

    def __init__(self, args, n, camera, base, camera_look):
        import tempfile

        import numpy as np

        from stream_transfer import Session

        from g1_patrol.bench.controllers import STEP_S

        self.camera, self.base, self.camera_look, self.control = camera, base, camera_look, args.transfer_control
        prompt = json.dumps(json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "cosmos_prompts",
                                                        "street.json"))))
        self.tmp = tempfile.mkdtemp(prefix="sidestep_transfer_")
        self.sessions = [Session(args.transfer_stream[i % len(args.transfer_stream)], prompt, args.transfer_control,
                                 args.seed * 1000 + i, 1.0 / STEP_S, self.tmp, window=args.transfer_window,
                                 sink=args.transfer_sink) for i in range(n)]
        self.fps = 1.0 / STEP_S
        self.pending = [[] for _ in range(n)]  # control frames not yet sent
        self.latest = [None] * n  # (time, generated frame at the head camera's size)
        self.open = [True] * n
        self.pool = ThreadPoolExecutor(max_workers=4 * len(args.transfer_stream))
        self.ticks, self.tick_s, self.lagged, self.failures, self.missing = 0, [], 0, 0, 0
        self.size = tuple(int(v) for v in camera.data.output["rgb"].shape[2:0:-1])  # (width, height)
        self.writers = {}  # (--record: every generated frame of the first robots, beside its control, at 10 Hz)
        if args.record:
            import imageio.v2 as imageio

            for i in range(min(args.record, n)):
                self.writers[i] = imageio.get_writer(os.path.join(args.out, f"transfer_{i}.mp4"), fps=self.fps,
                                                     quality=8, macro_block_size=8)

    def capture(self, robots, t=None):
        """This step's control frames of ``robots`` (episode times ``t``; warm-up frames count from the episode's start)
        and, where a session holds a whole latent's frames, its next tick."""
        import numpy as np
        from stream_transfer import depth_control, rgb_control

        self.camera_look.update(self.base)  # (the people where they are now: posed at every step)
        out = self.camera.data.output
        robots = [i for i in robots if self.open[i]]
        if self.control == "depth":
            depth = _t(out["distance_to_image_plane"])[..., 0].cpu().numpy()
            depth = np.clip(np.nan_to_num(depth, nan=60.0, posinf=60.0), 0.0, 60.0)
            frames = depth_control(depth[robots] * 1000.0) if robots else []
        else:
            frames = rgb_control(_t(out["rgb"])[robots][..., :3].cpu().numpy()) if robots else []
        times = t if t is not None else np.zeros(len(self.sessions))
        for j, i in enumerate(robots):
            self.pending[i].append((float(times[i]), frames[j]))
        ready = [i for i in robots if len(self.pending[i]) == (5 if self.sessions[i].frame == 0 else 4)]
        jobs = {i: self.pool.submit(self._tick, i) for i in ready}
        for i, job in jobs.items():
            job.result()

    def _tick(self, i):
        import numpy as np
        from PIL import Image

        times, frames = zip(*self.pending[i])
        self.pending[i] = []
        t0 = time.time()
        try:
            out = self.sessions[i].tick(np.stack(frames))
        except Exception as exc:  # noqa: BLE001 -- the session is lost: the robot's later decisions see renders
            print(f"[bench] transfer session of robot {i} failed: {exc}", flush=True)
            self.open[i], self.latest[i] = False, None
            self.failures += 1
            return
        self.ticks += 1
        self.tick_s.append(time.time() - t0)
        self.latest[i] = (times[-1], np.asarray(Image.fromarray(out[-1]).resize(self.size, Image.BICUBIC)))
        if i in self.writers:
            for control, generated in zip(frames, out[-len(frames):]):
                self.writers[i].append_data(np.concatenate([control, generated], axis=1))

    def view(self, i, t):
        """The generated frame of robot ``i`` at its decision at time ``t`` (None: no session; the render is used)."""
        if self.latest[i] is None:
            self.missing += 1
            return None
        if abs(self.latest[i][0] - float(t)) > 1e-6:
            self.lagged += 1
        return self.latest[i][1]

    def close(self, i):
        if self.open[i]:
            self.open[i] = False
            self.pool.submit(self.sessions[i].close)

    def close_all(self):
        for i in range(len(self.sessions)):
            self.close(i)
        self.pool.shutdown(wait=True)
        for writer in self.writers.values():
            writer.close()

    def stats(self):
        import numpy as np

        return {"transfer_ticks": self.ticks, "transfer_tick_s": round(float(np.mean(self.tick_s)), 3) if self.tick_s
                else None, "transfer_lagged_views": self.lagged, "transfer_missing_views": self.missing,
                "transfer_session_failures": self.failures}


def make_controller(args, n):
    from g1_patrol.bench import controllers as c

    if args.model == "gamescaling":
        return c.GameScaling(n, args.setup, args.track, args.server, rules_file=args.rules_file,
                             game_name=args.game_name, history=args.history if args.history is not None else 5,
                             reasoning=args.reasoning,
                             temperature=args.temperature if args.temperature is not None else 1.0,
                             chunk_steps=args.chunk_steps or 2)
    if args.model == "chat_vlm":
        return c.ChatVLM(n, args.setup, args.track, args.server, model=args.served_name,
                         temperature=args.temperature if args.temperature is not None else 0.7,
                         chunk_steps=args.chunk_steps or 5, history=args.history if args.history is not None else 3,
                         thinking=args.reasoning, prompt_file=args.prompt_file, people_text=args.people_text)
    if args.model == "vlmnav":
        return c.VLMNav(n, args.setup, args.track, args.server, model=args.served_name,
                        temperature=args.temperature if args.temperature is not None else 0.7,
                        history=args.history if args.history is not None else 3,
                        numbering=os.environ.get("SIDESTEP_VLMNAV_NUMBERING", "center_out"), plan_s=args.plan_s or 1.0,
                        prev_frames=args.prev_frames, prompt_file=args.prompt_file, thinking=args.reasoning,
                        evasive=args.evasive, people_text=args.people_text, motion_arrows=args.motion_arrows,
                        safe_evasive=args.safe_evasive, roadway_arrows=args.roadway_arrows,
                        lidar_arrows=args.lidar_arrows, people360=args.people360, turn_moves=args.turn_moves,
                        link_arrows=args.link_arrows, anticipation_gap=args.anticipation_gap,
                        full_stops=args.full_stops, **({"half_width": args.half_width} if args.half_width else {}))
    if args.model == "vlmnav_rule":
        if args.track not in c.VLMNavRule.tracks:
            raise ValueError(f"vlmnav_rule has no {args.track} track")
        return c.VLMNavRule(n, args.setup, args.track, plan_s=args.plan_s or 1.0, motion_arrows=args.motion_arrows,
                            roadway_arrows=args.roadway_arrows, lidar_arrows=args.lidar_arrows,
                            people360=args.people360, turn_moves=args.turn_moves, link_arrows=args.link_arrows,
                            anticipation_gap=args.anticipation_gap, full_stops=args.full_stops,
                            **({"half_width": args.half_width} if args.half_width else {}))
    if args.model == "dwa":  # (a classical planner with the interface's inputs; no model)
        return c.DynamicWindow(n, args.setup, args.track, plan_s=args.plan_s or 0.5, motion_arrows=args.motion_arrows,
                               roadway_arrows=args.roadway_arrows, lidar_arrows=args.lidar_arrows,
                               people360=args.people360, anticipation_gap=args.anticipation_gap,
                               route_heading=args.route_heading,
                               **({"half_width": args.half_width} if args.half_width else {}))
    if args.model == "orca":  # (a second classical reference with the interface's inputs; no model)
        return c.Orca(n, args.setup, args.track, plan_s=args.plan_s or 0.1, motion_arrows=args.motion_arrows,
                      roadway_arrows=args.roadway_arrows, lidar_arrows=args.lidar_arrows, people360=args.people360,
                      anticipation_gap=args.anticipation_gap,
                      **({"half_width": args.half_width} if args.half_width else {}))
    if args.model == "route_orca":  # (ORCA with a remembered map and a route: g1_patrol.bench.planners)
        from g1_patrol.bench.planners import RouteOrca

        return RouteOrca(n, args.setup, args.track, plan_s=args.plan_s or 0.1, motion_arrows=args.motion_arrows,
                         roadway_arrows=args.roadway_arrows, lidar_arrows=args.lidar_arrows, people360=args.people360,
                         anticipation_gap=args.anticipation_gap, **json.loads(args.planner_json or "{}"),
                         **({"half_width": args.half_width} if args.half_width else {}))
    if args.model == "internvla_n1":
        return c.InternVLAN1(n, args.setup, args.track, args.server, model=args.served_name)
    if args.model == "internvla_n1_dual":  # --server http://host:port of scripts/bench/internvla_dual_server.py
        return c.InternVLAN1Dual(n, args.setup, args.track, args.server)
    if args.model == "lightnav0":  # --server ws://host:port of lightnav-serve --task vln
        return c.LightNav0(n, args.setup, args.track, args.server, chunk_steps=args.chunk_steps)
    if args.model == "egoactor":
        return c.EgoActor(n, args.setup, args.track, args.server, model=args.served_name,
                          temperature=args.temperature if args.temperature is not None else 0.2)
    if args.model == "citywalker":
        if args.track != "goal":
            raise ValueError("CityWalker needs the goal: use the goal track")
        return c.CityWalker(n, args.weights, args.device if args.device.startswith("cuda") else "cuda:0",
                            chunk_steps=args.chunk_steps or 5)
    controller = {"forward": c.Forward, "idle": c.Idle, "goal_seeker": c.GoalSeeker}[args.model]()
    if args.track not in controller.tracks:
        raise ValueError(f"{args.model} has no {args.track} track")
    return controller


def main(argv):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", required=True, choices=MODELS)
    parser.add_argument("--label", default=None, help="Name of the model in the results (default: --model).")
    parser.add_argument("--setup", required=True, choices=("sidewalk", "crossing"))
    parser.add_argument("--track", default="language", choices=("language", "marker", "goal"))
    parser.add_argument("--task", default="G1Patrol-Navigate-NYC-GameView")
    parser.add_argument("--num_envs", type=int, default=32)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--all_aware", action="store_true",
                        help="Every pedestrian perceives the robot and steps around it (analysis condition).")
    parser.add_argument("--heading_noise", type=float, default=0.2,
                        help="Width (rad) of the start heading's noise around the direction of the route.")
    parser.add_argument("--server", default="http://127.0.0.1:8000/v1", help="OpenAI-compatible endpoint of the model.")
    parser.add_argument("--served_name", default="vlm", help="Model name on the server (chat_vlm, egoactor).")
    parser.add_argument("--weights", default=None, help="Weights file of an in-process model (citywalker).")
    parser.add_argument("--history", type=int, default=None)
    parser.add_argument("--reasoning", action="store_true", help="Let the model think before it acts.")
    parser.add_argument("--temperature", type=float, default=None)
    parser.add_argument("--plan_s", type=float, default=None,
                        help="vlmnav, vlmnav_rule: seconds walked per decision (default 1.0).")
    parser.add_argument("--prev_frames", type=int, default=0,
                        help="vlmnav: also show the images of this many previous decisions (analysis).")
    parser.add_argument("--chunk_steps", type=int, default=None, help="Navigation steps (100 ms) per decision.")
    parser.add_argument("--prompt_file", default=None,
                        help="chat_vlm, vlmnav: system prompt template replacing the default (same placeholders).")
    parser.add_argument("--evasive", action="store_true",
                        help="vlmnav: also offer stepping left, right and back (an analysis variant).")
    parser.add_argument("--people_text", action="store_true",
                        help="chat_vlm, vlmnav: list the people in view as an ideal tracker would (an analysis "
                             "variant).")
    parser.add_argument("--roadway_arrows", action="store_true",
                        help="vlmnav: end the arrows (and, with --safe_evasive, the moves) before the roadway, as from "
                             "a map.")
    parser.add_argument("--anticipation_gap", type=float, default=0.6,
                        help="vlmnav, vlmnav_rule: gap (m) to tracked people that the anticipation arrows and steps "
                             "keep.")
    parser.add_argument("--dump_clips", type=int, default=0,
                        help="Every N decision rounds, save robot 0's last renders and depths (a realism-transfer "
                             "clip).")
    parser.add_argument("--dump_views", type=int, default=0,
                        help="vlmnav: save the annotated image and text of every decision of the first N robots.")
    parser.add_argument("--norms", action="store_true",
                        help="Social-norm setup: sidewalk tiles with walking groups and lines of people waiting (no "
                             "other special people or incidents); episodes record passing between them (splits).")
    parser.add_argument("--link_arrows", action="store_true",
                        help="vlmnav, vlmnav_rule: end the arrows at the gap between people walking together or "
                             "waiting in line (semantic labels, as from a group detector; an analysis variant).")
    parser.add_argument("--perception", default="oracle", choices=("oracle", "camera", "noisy"),
                        help="Where the predictive interface's people come from: the simulator's states (oracle), a "
                             "person detector and tracker on the head camera (camera), or the simulator's states "
                             "degraded as a 360 degree lidar tracker would report them (noisy).")
    parser.add_argument("--turn_moves", action="store_true",
                        help="vlmnav, vlmnav_rule: also offer turning in place (with the lidar's room for the arms); "
                             "the rule picker turns towards the goal's side when no arrow is clear (an analysis "
                             "variant).")
    parser.add_argument("--half_width", type=float, default=None,
                        help="vlmnav, vlmnav_rule: half width (m) of the corridor each direction must keep clear "
                             "(default 0.28, the torso; the swinging arms reach about 0.33).")
    parser.add_argument("--people360", action="store_true",
                        help="vlmnav: track people in every direction (as on a 360 degree lidar) for the arrows, check "
                             "the moves against them and warn when standing still lets someone walk into the robot "
                             "(analysis).")
    parser.add_argument("--latency_s", type=float, default=0.0,
                        help="Inference latency in the loop (analysis): each decision takes effect this long after its "
                             "observation; meanwhile the robot keeps its current command, and the decision period is "
                             "unchanged.")
    parser.add_argument("--latency_aware", action="store_true",
                        help="With --latency_s: the interface's speed rule (and its forecast) assume that a command lasts "
                             "the decision period plus the latency (analysis).")
    parser.add_argument("--planner_json", default=None, help="route_orca: keyword arguments of the planner (JSON).")
    parser.add_argument("--route_heading", action="store_true",
                        help="dwa: on the language track, progress along the heading the robot started with (from "
                             "odometry) instead of its current heading")
    parser.add_argument("--camera_raise", type=float, default=0.0,
                        help="Analysis: raise the head camera by this much (m; e.g. 0.4 for a person's eye height).")
    parser.add_argument("--camera_pitch_deg", type=float, default=None,
                        help="Analysis: the head camera's downward pitch (deg; default the mount's 12).")
    parser.add_argument("--crowd_scale", type=float, default=1.0,
                        help="Factor on each tile's pedestrian budget (analysis: a denser crowd).")
    parser.add_argument("--no_people", action="store_true",
                        help="Sanity episodes: the same tiles, starts and goals without pedestrians (no slot takes "
                             "part, so nobody enters; the random draws are unchanged).")
    parser.add_argument("--static_people", action="store_true",
                        help="vlmnav, vlmnav_rule: give the interface the tracked people with zero velocity (where "
                             "they are, not where they are going), to separate the forecast from the tracking "
                             "(analysis).")
    parser.add_argument("--lidar_arrows", action="store_true",
                        help="vlmnav: end the arrows before the structures a 360 degree lidar sees (an analysis "
                             "variant).")
    parser.add_argument("--safe_evasive", action="store_true",
                        help="vlmnav with --evasive: offer each move only when a 360 degree lidar finds that side "
                             "clear.")
    parser.add_argument("--motion_arrows", type=float, default=0.0,
                        help="vlmnav: treat where the tracked people in view will be over the next S seconds as "
                             "obstacles for the arrows (an analysis variant; 0: off).")
    parser.add_argument("--game_name", default=None)
    parser.add_argument("--rules_file", default=None, help="GameScaling: rules text replacing the setup's.")
    parser.add_argument("--cosmos", nargs="+", default=None,
                        help="URLs of Cosmos frame servers: the model sees realistic transfers of the renders.")
    parser.add_argument("--cosmos_frames", type=int, default=17,
                        help="Renders per Cosmos clip (the server's --frames).")
    parser.add_argument("--transfer_stream", nargs="+", default=None,
                        help="Realism track, closed loop: URLs of streaming Cosmos3-Nano-Sim-Transfer servers "
                             "(scripts/bench/omni_ext/sim_transfer_stream.py; robot i on server i mod n). Each robot's "
                             "head camera is transferred by its own causal session, fed one control frame every "
                             "navigation step (10 Hz) and generating four frames per latent; the model sees the "
                             "generated frame at each decision. Decisions must fall on latent boundaries: every 0.4 s "
                             "(--plan_s 0.4 --full_stops).")
    parser.add_argument("--transfer_control", default="depth", choices=("depth", "edge", "blur"),
                        help="Control of the streaming transfer (depth: inverse depth; edge, blur: from the render "
                             "by the model's reference transforms).")
    parser.add_argument("--transfer_window", type=int, default=51,
                        help="Latent frames of history the transfer attends to (its training window).")
    parser.add_argument("--transfer_sink", type=int, default=1, help="Pinned first latent frames of that history.")
    parser.add_argument("--pose_every_step", action="store_true",
                        help="Pose the animated people at every navigation step, not only at decisions (implied by "
                             "--transfer_stream; for its render-condition runs).")
    parser.add_argument("--full_stops", action="store_true",
                        help="vlmnav, vlmnav_rule: a stop lasts plan_s, not half of it.")
    parser.add_argument("--decision_grid", type=int, default=0,
                        help="Pad each decision's plan with standing to a multiple of this many navigation steps, so "
                             "that a model whose actions take varying time decides on a fixed clock (the streaming "
                             "transfer's latent boundaries: 4).")
    parser.add_argument("--record", type=int, default=0,
                        help="Record the views of the first N robots. (Not named --video: the app launcher reads a "
                             "'video' argument as Kit video capture, which shows every environment's scene partition "
                             "to every camera, i.e. other robots and their pedestrians.)")
    parser.add_argument("--warmup", type=int, default=10, help="Navigation steps standing before the first decision.")
    parser.add_argument("--replay", default=None,
                        help="Replay a logged run (its directory, run with the same arguments): each model request "
                             "is answered with that run's answer for the robot's same decision, so the run repeats "
                             "exactly (checked against its log at the end). For films of benchmark episodes.")
    parser.add_argument("--trace", type=int, nargs="*", default=[],
                        help="Robots whose episodes to trace for films (scripts/bench/film.py): their state at every "
                             "rendered frame, the pedestrians' at every step, and the model's annotated views.")
    parser.add_argument("--out", required=True)
    add_launcher_args(parser)
    args, remaining = setup_preset_cli(parser, argv)
    sys.argv = [sys.argv[0], *remaining]  # Hydra overrides only

    from g1_patrol.bench.protocol import SETUPS, summarize
    from g1_patrol.tasks.navigation.nyc.terrain_cfg import nyc_terrain_generator_cfg

    env_cfg, _ = resolve_task_config(args.task, "rsl_rl_cfg_entry_point", play_mode=True)
    env_cfg.scene.terrain.max_init_terrain_level = None  # difficulty levels drawn uniformly
    env_cfg.curriculum.levels = None
    env_cfg.scene.num_envs = args.num_envs
    if args.camera_raise or args.camera_pitch_deg is not None:  # (analysis: a camera at another height or pitch)
        cam = env_cfg.scene.head_rgb
        cam.offset.pos = (cam.offset.pos[0], cam.offset.pos[1], cam.offset.pos[2] + args.camera_raise)
        if args.camera_pitch_deg is not None:
            p_ = math.radians(args.camera_pitch_deg)
            cam.offset.rot = (0.0, math.sin(p_ / 2), 0.0, math.cos(p_ / 2))  # (x, y, z, w) about y, as the mount's
    env_cfg.scene.terrain.terrain_generator = nyc_terrain_generator_cfg(
        kinds=["sidewalk"] if args.norms else list(SETUPS[args.setup].kinds), civic=args.norms)
    if args.norms:  # (analysis setup: walking groups and lines of people waiting, no other special people or incidents)
        nyc = env_cfg.commands.nyc
        nyc.social, nyc.signals = True, False
        for name in ("wheelchair_ratio", "cane_ratio", "cyclist_ratio", "dog_ratio", "attack_ratio", "block_ratio",
                     "fallen_ratio"):
            setattr(nyc, name, (0.0, 0.0))
        nyc.queue_ratio, nyc.groups = (1.0, 1.0), (2.0, 4.0)
        nyc.group_spacing, nyc.queue_spacing = 1.8, 1.6  # (passable gaps of 1.1-1.3 m: only the norm forbids)
    env_cfg.commands.nyc.spawn_heading_noise = args.heading_noise
    if args.all_aware:
        env_cfg.commands.nyc.aware_easy = env_cfg.commands.nyc.aware_hard = 1.0
    env_cfg.commands.nyc.crowd_scale = args.crowd_scale
    env_cfg.seed = args.seed
    os.makedirs(args.out, exist_ok=True)

    with launch_simulation(env_cfg, args), contextlib.ExitStack() as cleanup:
        import gymnasium as gym
        import numpy as np
        import torch
        from PIL import Image, ImageDraw

        from g1_patrol.bench.controllers import STEP_S, Observation
        from g1_patrol.bench.tracker import EpisodeTracker
        from g1_patrol.bench.views import draw_marker, pixel, project
        from g1_patrol.tasks.navigation.config.b2w import camera_look
        from g1_patrol.tasks.navigation.config.g1.gameview_env_cfg import (HEAD_CAMERA_HFOV, HEAD_CAMERA_PITCH,
                                                                           HEAD_CAMERA_POS, HEAD_CAMERA_SIZE)
        from g1_patrol.tasks.navigation.nyc.kinds import ALL_KINDS

        import carb

        # every camera must see its own environment only (RTX scene partitions): other robots on the same tile and
        # their pedestrians are not in this robot's episode
        assert not carb.settings.get_settings().get("/rtx/scenePartitioning/showAllPartitionsByDefault"), \
            "scene partitions are shown to every camera (was Kit video capture enabled?)"
        if args.no_people:  # (sanity episodes: no pedestrian slot takes part in any episode)
            from g1_patrol.tasks.navigation.mdp.nyc_scenario import NycScenarioCommand

            NycScenarioCommand.active_pedestrians = lambda self, env_ids, budget: torch.zeros(
                len(env_ids), self.num_peds, dtype=torch.bool, device=self.device)
        env = gym.make(args.task, cfg=env_cfg)
        cleanup.callback(env.close)
        base = env.unwrapped
        n, dev = base.num_envs, base.device
        assert abs(base.step_dt - STEP_S) < 1e-6, base.step_dt
        controller = make_controller(args, n)
        if args.replay:  # (the logged run's answers, in order, per robot; nothing is sent to a server)
            from g1_patrol.bench import controllers as controllers_module

            logged = [json.loads(line) for line in open(os.path.join(args.replay, "decisions.jsonl"))]
            answers = [deque() for _ in range(n)]
            for d in logged:
                answers[d["env"]].append(d.get("text") or (d.get("action") or "0").split(" (")[0])
            robot_of = {id(sess): i for i, sess in enumerate(controller.sessions)}

            def replayed(session, url, body, timeout):
                i = robot_of[id(session)]
                return {"choices": [{"message": {"content": answers[i].popleft() if answers[i] else "0"}}]}

            controllers_module.post_json = replayed
        if args.trace:
            controller.dump_dir = os.path.join(args.out, "views")
            controller.dump_envs = frozenset(args.trace)
            os.makedirs(controller.dump_dir, exist_ok=True)
        if args.latency_aware:  # (analysis: the interface knows the latency and plans for the longer hold)
            controller.latency_s = args.latency_s
        scenario = base.command_manager.get_term("nyc")
        terms = base.termination_manager
        camera = base.scene["head_rgb"]
        robot = base.scene["robot"]
        torso = robot.find_bodies("torso_link")[0][0]
        # the camera's pose from its body's (the sensor's own pose data is not refreshed while it renders lazily)
        width, height = HEAD_CAMERA_SIZE
        f = width / (2 * math.tan(math.radians(HEAD_CAMERA_HFOV) / 2))
        intrinsics = np.array([[f, 0.0, width / 2], [0.0, f, height / 2], [0.0, 0.0, 1.0]])
        mount_pos = np.array(HEAD_CAMERA_POS) + np.array([0.0, 0.0, args.camera_raise])
        pitch = HEAD_CAMERA_PITCH if args.camera_pitch_deg is None else math.radians(args.camera_pitch_deg)
        c, s_ = math.cos(pitch / 2), math.sin(pitch / 2)
        mount_rot = _rotation(np.array([0.0, s_, 0.0, c]))  # (x, y, z, w): pitched down about y
        optical = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])  # optical axes in the mount frame
        pool = ThreadPoolExecutor(max_workers=n)
        writers = {}
        if args.record:
            import imageio.v2 as imageio

            for i in range(min(args.record, n)):
                writers[i] = imageio.get_writer(os.path.join(args.out, f"robot_{i}.mp4"), fps=5, quality=8,
                                                macro_block_size=8)
                cleanup.callback(writers[i].close)
        log = open(os.path.join(args.out, "decisions.jsonl"), "w")
        cleanup.callback(log.close)
        if args.dump_views and hasattr(controller, "dump_dir"):  # (the model's annotated views, for figures)
            controller.dump_dir = os.path.join(args.out, "views")
            controller.dump_robots = args.dump_views
            os.makedirs(controller.dump_dir, exist_ok=True)
        people_tracker, noise_rngs = None, None
        if args.perception == "camera" and getattr(controller, "needs_people", False):
            from g1_patrol.bench.onboard import CameraPeopleTracker

            people_tracker = CameraPeopleTracker(n, args.device if args.device.startswith("cuda") else "cuda:0",
                                                 hfov_deg=HEAD_CAMERA_HFOV)
            perception_log = open(os.path.join(args.out, "perception.jsonl"), "w")  # (the tracker against the truth)
            cleanup.callback(perception_log.close)
        elif args.perception == "noisy":
            noise_rngs = [np.random.default_rng(args.seed * 1000 + i) for i in range(n)]
        label = args.label or args.model
        config = {"model": label, "controller": controller.describe(), "setup": args.setup, "track": args.track,
                  "num_envs": n, "seed": args.seed, "heading_noise": args.heading_noise, "cosmos": bool(args.cosmos),
                  "all_aware": bool(args.all_aware), "perception": args.perception, "norms": bool(args.norms),
                  "static_people": bool(args.static_people), "no_people": bool(args.no_people),
                  "crowd_scale": args.crowd_scale, "camera_raise": args.camera_raise,
                  "camera_pitch_deg": args.camera_pitch_deg,
                  "latency_s": args.latency_s,
                  "latency_aware": bool(args.latency_aware),
                  "transfer_stream": {"servers": len(args.transfer_stream), "control": args.transfer_control,
                                      "window": args.transfer_window, "sink": args.transfer_sink,
                                      "fps": 1.0 / STEP_S} if args.transfer_stream else None,
                  "pose_every_step": bool(args.pose_every_step or args.transfer_stream),
                  "decision_grid_s": round(args.decision_grid * STEP_S, 3) if args.decision_grid else None,
                  "kinds": list(SETUPS[args.setup].kinds),
                  "people": os.environ.get("G1_PATROL_PEOPLE", "v1"),  # (the animated characters drawn: v1 or v2)
                  "server": args.server, "argv": argv}
        with open(os.path.join(args.out, "config.json"), "w") as fh:
            json.dump(config, fh, indent=1)

        env.reset()
        actions = torch.zeros(n, 3, device=dev)
        stream = None
        if args.transfer_stream:  # one causal transfer session per robot (see _TransferStream)
            stream = _TransferStream(args, n, camera, base, camera_look)
            cleanup.callback(stream.close_all)
        for w in range(args.warmup):
            env.step(actions)
            if stream is not None and w >= args.warmup - 5:  # (frame 0 of every session 0.4 s before the first
                stream.capture(range(n), t=np.full(n, (w + 1) * STEP_S))  # decision, which ends the first latent)
        tracker = EpisodeTracker(scenario, terms, args.seed, args.warmup * STEP_S, ALL_KINDS)
        active, t_ep = tracker.active, tracker.t
        latencies, parsed, transfer_fail, request_errors = [], [], 0, 0
        traced = {e: {"frame_step": [], "root": [], "joints": [], "step": [], "t": [], "active": [], "ped_pos": [],
                      "ped_vel": [], "ped_mode": [], "ped_dir": []} for e in args.trace}
        steps_done = [0]

        def trace_frame(_):
            if not traced:
                return
            root, joints = _t(robot.data.root_link_pose_w).cpu().numpy(), _t(robot.data.joint_pos).cpu().numpy()
            for e, tr in traced.items():
                tr["frame_step"].append(steps_done[0])
                tr["root"].append(root[e])
                tr["joints"].append(joints[e])

        def trace_step():
            if not traced:
                return
            pos, vel = scenario.ped_pos.cpu().numpy(), scenario.ped_vel.cpu().numpy()
            mode, way = scenario.ped_mode.cpu().numpy(), scenario.walking_direction().cpu().numpy()
            for e, tr in traced.items():
                tr["step"].append(steps_done[0])
                tr["t"].append(float(t_ep[e]))
                tr["active"].append(bool(active[e]))
                tr["ped_pos"].append(pos[e])
                tr["ped_vel"].append(vel[e])
                tr["ped_mode"].append(mode[e])
                tr["ped_dir"].append(way[e])

        if traced:
            trace_step()
            base.sim.add_render_callback("bench_trace", trace_frame, order=200)

        def step_all():
            """One navigation step: every robot takes the next command of its plan (a robot whose episode has ended
            stands still until all have)."""
            for i in np.flatnonzero(active):
                actions[i] = torch.tensor(plans[i].popleft(), dtype=torch.float32, device=dev)
            _, _, terminated, truncated, _ = env.step(actions)
            steps_done[0] += 1
            for i in tracker.step((terminated | truncated).cpu().numpy(), STEP_S):
                actions[i] = 0.0
                plans[i].clear()
                if stream is not None:
                    stream.close(i)
            trace_step()
            if stream is not None:
                stream.capture(np.flatnonzero(active), t=t_ep)
            elif args.pose_every_step:
                camera_look.update(base)
        max_steps = int(round(env_cfg.episode_length_s / STEP_S)) + 5
        t0, k = time.time(), 0
        run_id = (int(t0) * 1000 + os.getpid() % 1000) % (2**30)  # with the robot, the Cosmos seed
        plans = [deque() for _ in range(n)]  # each robot's commands for the coming navigation steps
        clips = [deque(maxlen=args.cosmos_frames) for _ in range(n)]  # each robot's recent (render, depth in mm)
        while active.any() and t_ep[active].max() < env_cfg.episode_length_s + 1.0:
            ids = [i for i in np.flatnonzero(active).tolist() if not plans[i]]  # robots whose plan has run out
            if not ids:
                step_all()
                continue
            camera_look.update(base)  # pose the animated people for this frame
            rgb = _t(camera.data.output["rgb"])[..., :3].cpu().numpy()
            renders = rgb
            depth = None
            if args.cosmos or controller.needs_depth:
                depth = _t(camera.data.output["distance_to_image_plane"])[..., 0].cpu().numpy()
                depth = np.clip(np.nan_to_num(depth, nan=60.0, posinf=60.0), 0.0, 60.0)
            if stream is not None:  # the streamed transfer of this frame (marker drawn afterwards)
                rgb = rgb.copy()
                for i in ids:
                    frame = stream.view(i, t_ep[i])
                    if frame is not None:
                        rgb[i] = frame
            if args.cosmos:  # realistic transfers of the renders (marker drawn afterwards)
                rgb = rgb.copy()
                for i in ids:
                    clips[i].append((renders[i], (depth[i] * 1000).astype(np.uint16)))
                results = pool.map(lambda i: _cosmos(args.cosmos[i % len(args.cosmos)], (run_id * 100003 + i) % 2**31,
                                                     [c[0] for c in clips[i]], [c[1] for c in clips[i]]), ids)
                for i, (frame, ok) in zip(ids, results):
                    rgb[i] = frame
                    transfer_fail += not ok
            elif args.dump_clips and 0 in ids and depth is not None:  # (robot 0's render clips, for transfer studies)
                clips[0].append((renders[0], (depth[0] * 1000).astype(np.uint16)))
                if len(clips[0]) == clips[0].maxlen and k % args.dump_clips == 0:
                    os.makedirs(os.path.join(args.out, "clips"), exist_ok=True)
                    np.savez_compressed(os.path.join(args.out, "clips", f"clip_s{args.seed}_k{k:04d}.npz"),
                                        rgb=np.stack([c[0] for c in clips[0]]),
                                        depth=np.stack([c[1] for c in clips[0]]),
                                        seed=args.seed * 10000 + k)
            torso_pos = _t(robot.data.body_pos_w)[:, torso].cpu().numpy()
            torso_rot = [_rotation(q) for q in _t(robot.data.body_quat_w)[:, torso].cpu().numpy()]
            goal_xy = (scenario.goal + scenario.tile_center).cpu().numpy()
            goal_z = scenario.layout.ground_height(scenario.tile_row, scenario.tile_col, scenario.goal[:, None])[:, 0]
            goal_z = goal_z.cpu().numpy() + 1.0
            pos_xy = scenario.robot_pos().cpu().numpy()
            rel = scenario.goal.cpu().numpy() - pos_xy
            yaw = scenario.robot_yaw().cpu().numpy()
            goal_b = np.stack([np.cos(yaw) * rel[:, 0] + np.sin(yaw) * rel[:, 1],
                               -np.sin(yaw) * rel[:, 0] + np.cos(yaw) * rel[:, 1]], axis=1)  # (m forward, m left)
            dist = scenario.goal_distance().cpu().numpy()
            ped_gap = scenario.pedestrian_clearance().cpu().numpy()
            wall_gap = scenario.obstacle_clearance().cpu().numpy()
            cameras = {}
            if controller.needs_depth:  # the camera's pose in the robot's level frame and its height above the ground
                ground_z = scenario.layout.ground_height(scenario.tile_row, scenario.tile_col,
                                                         scenario.robot_pos()[:, None])[:, 0].cpu().numpy()
                for i in ids:
                    cam_pos = torso_pos[i] + torso_rot[i] @ mount_pos
                    heading = np.array([[np.cos(yaw[i]), -np.sin(yaw[i]), 0.0], [np.sin(yaw[i]), np.cos(yaw[i]), 0.0],
                                        [0.0, 0.0, 1.0]])
                    cameras[i] = (heading.T @ torso_rot[i] @ mount_rot @ optical, float(cam_pos[2] - ground_z[i]))
            roadways = {}
            if getattr(controller, "needs_roadway", False):  # (analysis variant: the roadway from a map)
                from g1_patrol.tasks.navigation.mdp.nyc_scenario import ray_box_hits

                f = scenario.forbidden
                boxes = torch.stack([(f[..., 0] + f[..., 1]) / 2, (f[..., 2] + f[..., 3]) / 2,
                                     torch.zeros_like(f[..., 0]), (f[..., 1] - f[..., 0]) / 2,
                                     (f[..., 3] - f[..., 2]) / 2, f[..., 0], f[..., 0]], dim=-1)
                boxes = torch.where(scenario.forbidden_valid[..., None], boxes, torch.full_like(boxes, 1e4))
                rays = torch.tensor([*controller.angles, math.pi / 2, -math.pi / 2, math.pi], device=boxes.device)
                ang = scenario.robot_yaw()[:, None] + rays[None]
                dirs = torch.stack([torch.cos(ang), torch.sin(ang)], dim=-1)
                d = ray_box_hits(scenario.robot_pos(), dirs, boxes, 10.0)
                d = d.cpu().numpy()
                for i in ids:
                    roadways[i] = [float(x) for x in d[i]]
            lidars = {}
            if getattr(controller, "needs_lidar", False):  # (analysis variant: a 360 degree lidar's structures)
                sec = scenario.obstacle_sectors(72, 5.0).cpu().numpy()  # (n, 144): tall then low, 5 deg from -180 deg
                for i in ids:
                    lidars[i] = [float(x) for x in np.minimum(sec[i, :72], sec[i, 72:])]
            scans = {}
            if getattr(controller, "needs_scan", False):  # (analysis variant: a 360 degree lidar's structure distances)
                sec = scenario.obstacle_sectors(24, 5.0).cpu().numpy()  # (n, 48): tall then low, 15 deg from -180 deg
                d = np.minimum(sec[:, :24], sec[:, 24:])
                centers = -180.0 + 7.5 + 15.0 * np.arange(24)
                for i in ids:
                    scans[i] = {"left": float(d[i][(centers > 60) & (centers < 120)].min()),
                                "right": float(d[i][(centers > -120) & (centers < -60)].min()),
                                "back": float(d[i][np.abs(centers) > 150].min())}
            people = {}
            if getattr(controller, "needs_people", False):  # (analysis variant: an ideal tracker of the people in view)
                rel_p = scenario.ped_pos.cpu().numpy() - pos_xy[:, None]
                vel_p = scenario.ped_vel.cpu().numpy()
                seen = scenario.visible_peds().cpu().numpy()
                fov360 = getattr(controller, "people360", False) or args.perception == "noisy"  # (360 degree lidar)
                for i in ids:
                    c_, s_ = np.cos(yaw[i]), np.sin(yaw[i])
                    f_ = c_ * rel_p[i, :, 0] + s_ * rel_p[i, :, 1]
                    l_ = -s_ * rel_p[i, :, 0] + c_ * rel_p[i, :, 1]
                    vf = c_ * vel_p[i, :, 0] + s_ * vel_p[i, :, 1]
                    vl = -s_ * vel_p[i, :, 0] + c_ * vel_p[i, :, 1]
                    in_view = (f_ > 0.2) & (np.abs(np.arctan2(l_, f_)) <= np.radians(45.0))
                    keep = seen[i] & (np.hypot(f_, l_) < 8.0) & (fov360 | in_view)
                    people[i] = [(float(f_[j]), float(l_[j]), float(vf[j]), float(vl[j])) for j in np.flatnonzero(keep)]
                    if noise_rngs is not None:  # (analysis variant: as a 360 degree lidar tracker reports them)
                        from g1_patrol.bench.onboard import noisy_people

                        people[i] = noisy_people(people[i], noise_rngs[i])
                    if args.static_people:  # (analysis variant: where people are, not where they are going)
                        people[i] = [(f, l, 0.0, 0.0) for f, l, _, _ in people[i]]
                if people_tracker is not None:  # (analysis variant: tracked from the head camera's images instead)
                    dets = people_tracker.detect([rgb[i] for i in ids], [depth[i] for i in ids],
                                                 [cameras[i] for i in ids])
                    root_w = _t(robot.data.root_pos_w).cpu().numpy()
                    for i, d in zip(ids, dets):
                        cam_w = torso_pos[i] + torso_rot[i] @ mount_pos
                        cy, sy = math.cos(yaw[i]), math.sin(yaw[i])
                        dx, dy = cam_w[0] - root_w[i, 0], cam_w[1] - root_w[i, 1]
                        off = (cy * dx + sy * dy, -sy * dx + cy * dy)  # (the camera ahead of the robot's center)
                        truth = people[i]
                        people[i] = people_tracker.update(i, float(t_ep[i]), (float(pos_xy[i, 0]), float(pos_xy[i, 1]),
                                                                              float(yaw[i])), off, d)
                        record = {"k": k, "env": i, "t": round(float(t_ep[i]), 2),
                                  "truth": [[round(v, 2) for v in q] for q in truth],
                                  "tracked": [[round(v, 2) for v in q] for q in people[i]]}
                        perception_log.write(json.dumps(record) + "\n")
            if args.dump_views and hasattr(controller, "dump_dir"):  # (for figures and offline probes: everyone
                rel_d = scenario.ped_pos.cpu().numpy() - pos_xy[:, None]  # within 8 m, as the dump records them)
                vel_d = scenario.ped_vel.cpu().numpy()
                seen_d = scenario.visible_peds().cpu().numpy()
                controller.dump_people = {}
                for i in ids:
                    c_, s_ = np.cos(yaw[i]), np.sin(yaw[i])
                    f_ = c_ * rel_d[i, :, 0] + s_ * rel_d[i, :, 1]
                    l_ = -s_ * rel_d[i, :, 0] + c_ * rel_d[i, :, 1]
                    vf = c_ * vel_d[i, :, 0] + s_ * vel_d[i, :, 1]
                    vl = -s_ * vel_d[i, :, 0] + c_ * vel_d[i, :, 1]
                    keep = seen_d[i] & (np.hypot(f_, l_) < 8.0)
                    controller.dump_people[i] = [[round(float(x[j]), 3) for x in (f_, l_, vf, vl)]
                                                 for j in np.flatnonzero(keep)]
            links = {}
            if getattr(controller, "needs_links", False):  # (analysis variant: who walks together or waits in line)
                lk, kd, md = (x.cpu().numpy() for x in (scenario.ped_link, scenario.ped_link_kind, scenario.ped_mode))
                pp = scenario.ped_pos.cpu().numpy()
                for i in ids:
                    cy, sy = math.cos(yaw[i]), math.sin(yaw[i])
                    to_robot = lambda q: (cy * q[0] + sy * q[1], -sy * q[0] + cy * q[1])  # noqa: E731
                    segs = []
                    for kk in np.flatnonzero((lk[i] >= 0) & (kd[i] >= 2) & (md[i] != 0)):  # (groups and lines, placed)
                        a, b = pp[i, kk] - pos_xy[i], pp[i, lk[i, kk]] - pos_xy[i]
                        if md[i, lk[i, kk]] != 0 and np.linalg.norm(b - a) <= 3.0 and min(np.linalg.norm(a),
                                                                                         np.linalg.norm(b)) < 8.0:
                            segs.append((to_robot(a), to_robot(b)))
                    links[i] = segs
            obs = {}
            for i in ids:
                image = Image.fromarray(rgb[i])
                if args.track == "marker":
                    cam_pos = torso_pos[i] + torso_rot[i] @ mount_pos
                    cam_rot = torso_rot[i] @ mount_rot @ optical  # optical frame in the world
                    p_cam, _ = project(np.array([*goal_xy[i], goal_z[i]]), cam_pos, cam_rot)
                    image = draw_marker(image, p_cam, pixel(p_cam, intrinsics), float(dist[i]))
                obs[i] = Observation(image, None if depth is None else depth[i],
                                     tuple(goal_b[i]) if args.track == "goal" else None, float(t_ep[i]),
                                     (float(pos_xy[i, 0]), float(pos_xy[i, 1]), float(yaw[i])), cameras.get(i),
                                     people.get(i), scans.get(i), roadways.get(i), lidars.get(i), links.get(i))
            decisions = dict(zip(ids, pool.map(lambda i: controller.act(i, obs[i]), ids)))
            lag = int(round(args.latency_s / STEP_S))
            for i, d in decisions.items():
                new = list(d.plan or [d.command] * controller.chunk_steps)
                if lag:  # (analysis: the decision arrives after the latency; until then the current command holds)
                    hold = tuple(float(v) for v in actions[i].tolist())
                    new = [hold] * lag + new[:max(len(new) - lag, 1)]  # (at least one step of the decision)
                if args.decision_grid:  # (stand until the next boundary of the clock)
                    new += [(0.0, 0.0, 0.0)] * (-len(new) % args.decision_grid)
                plans[i].extend(new)
                latencies.append(d.latency_s)
                parsed.append(d.parsed)
                request_errors += d.error is not None
                log.write(json.dumps({"k": k, "env": i, "t": round(float(t_ep[i]), 2), "dist": round(float(dist[i]), 2),
                                      "goal_b": [round(float(v), 2) for v in goal_b[i]],
                                      "ped_gap": round(float(ped_gap[i]), 2), "wall_gap": round(float(wall_gap[i]), 2),
                                      "cmd": [round(float(v), 3) for v in d.command], "parsed": d.parsed,
                                      "latency_s": round(d.latency_s, 3), "error": d.error, "text": d.text or None,
                                      **d.info}) + "\n")
                if i in writers:
                    view = obs[i].image.copy()
                    if args.cosmos or stream is not None:  # the render next to what the model saw
                        both = Image.new("RGB", (2 * view.width, view.height))
                        both.paste(Image.fromarray(renders[i]), (0, 0))
                        both.paste(view, (view.width, 0))
                        view = both
                    draw = ImageDraw.Draw(view)
                    vx, vy, wz = d.command
                    tag = d.info.get("action") or d.info.get("keys") or ""
                    draw.rectangle([0, view.height - 22, view.width, view.height], fill=(0, 0, 0))
                    draw.text((6, view.height - 18), f"t {t_ep[i]:5.1f} s  {tag}  ->  vx {vx:+.2f}  vy {vy:+.2f}  "
                              f"wz {wz:+.2f}", fill=(255, 255, 255))
                    writers[i].append_data(np.asarray(view))
            step_all()
            k += 1
            if k % 20 == 0:
                print(f"[bench] {label} {args.setup}/{args.track} seed {args.seed}: {k} decisions "
                      f"({time.time() - t0:.0f} s), {n - active.sum()}/{n} episodes done; latency "
                      f"{np.mean(latencies[-200:]):.2f} s", flush=True)
            if k > max_steps:
                break
        episodes = tracker.finish()
        with open(os.path.join(args.out, "episodes.jsonl"), "w") as fh:
            for e in episodes:
                fh.write(json.dumps(e) + "\n")
        if traced:
            base.sim.remove_render_callback("bench_trace")
            for e, tr in traced.items():
                np.savez_compressed(
                    os.path.join(args.out, f"trace_r{e}.npz"), **{key: np.asarray(v) for key, v in tr.items()},
                    tile_center=scenario.tile_center[e].cpu().numpy(), tile_row=int(scenario.tile_row[e]),
                    tile_col=int(scenario.tile_col[e]), goal=(scenario.goal[e] + scenario.tile_center[e]).cpu().numpy(),
                    joint_names=np.array(robot.joint_names), frame_dt=base.physics_dt * env_cfg.sim.render_interval,
                    step_dt=STEP_S, warmup=args.warmup, episode=json.dumps(episodes[e]))
        if args.replay:  # (the replay must repeat the logged run: every decision's action and every outcome)
            log.flush()
            now = [json.loads(line) for line in open(os.path.join(args.out, "decisions.jsonl"))]
            key = lambda d: (d["env"], d["k"], d.get("action"), d.get("free"))  # noqa: E731
            same_decisions = sorted(map(key, now)) == sorted(map(key, logged))
            before = {e["env"]: e for e in map(json.loads, open(os.path.join(args.replay, "episodes.jsonl")))}
            fields = ("outcome", "time", "path_len", "min_ped_gap")
            same_episodes = sum(all(before[e["env"]][f] == e[f] for f in fields) for e in episodes)
            print(f"[bench] replay of {args.replay}: decisions identical {same_decisions}, "
                  f"{same_episodes}/{len(episodes)} episodes identical", flush=True)
        metrics = {"model": label, "setup": args.setup, "track": args.track, "seed": args.seed,
                   "cosmos": bool(args.cosmos),
                   **(stream.stats() if stream is not None else {}),
                   **summarize(episodes), "decisions": len(latencies), "mean_latency_s": float(np.mean(latencies)),
                   "success_line": bool(getattr(env_cfg.commands.nyc, "success_line", False)),
                   "parsed_rate": float(np.mean(parsed)), "request_errors": request_errors,
                   "transfer_failures": transfer_fail, "wall_s": round(time.time() - t0, 1)}
        # a run in which the model server or the Cosmos server failed is not a result: no metrics.json (rerun it)
        if stream is not None:
            transfer_fail += stream.failures
        valid = max(request_errors, transfer_fail) <= MAX_FAILURES * max(len(latencies), 1)
        with open(os.path.join(args.out, "metrics.json" if valid else "metrics_invalid.json"), "w") as fh:
            json.dump(metrics, fh, indent=1)
        print(json.dumps(metrics), flush=True)
        if not valid:
            print(f"[bench] INVALID RUN: {request_errors} failed model requests, {transfer_fail} failed Cosmos "
                  f"transfers in {len(latencies)} decisions", flush=True)
            sys.exit(3)


if __name__ == "__main__":
    main(sys.argv[1:])
