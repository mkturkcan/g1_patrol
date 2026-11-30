"""Run a trained navigation policy (RSL-RL checkpoint) on Sidestep's episodes, for reference: the same setups,
seeds, warm-up and bookkeeping as ``scripts/bench/run.py`` (the same task, so the same episodes), but the policy reads
its own observations (the teacher: privileged perception and the goal) every 100 ms instead of an image.

Analysis conditions: ``--view_fov 90`` reports to the policy only the pedestrians within the head camera's horizontal
field of view (no occlusion), ``--hold_s 1.0`` holds each command for that long (as a model asked once per second).

Non-privileged references: ``--task G1Patrol-Navigate-NYC-GameView-Lidar`` (or ``-Camera``) with a student's checkpoint
runs the lidar (depth-camera) student in the same world. Building the student's observations and their sensor noise draw
on random streams of their own (:func:`isolate_rng`), so that the episodes, which the scenario draws on the global
stream, stay those of every other controller; ``--agent rsl_rl_teacher_cfg_entry_point`` with the teacher's checkpoint
checks this (the teacher then plays its game-view episodes exactly).

Writes ``episodes.jsonl``, ``metrics.json`` and ``config.json`` to ``--out``.

Usage:
    python scripts/bench/run_policy.py --setup sidewalk --seed 1 --num_envs 32 \\
        --checkpoint logs/rsl_rl/g1_nyc_teacher/release --label rl_teacher --out logs/bench/rl_teacher/sidewalk_s1 \\
        --device cuda:0 --kit_args=--/renderer/multiGpu/activeCudaGpus=0, physics=isaacsim_physx
"""

import argparse
import contextlib
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))  # scripts/: the evaluation helpers

from isaaclab.app import launch_simulation  # noqa: E402

from isaaclab_rl.entrypoints.common import close_env, create_isaaclab_env  # noqa: E402
from isaaclab_rl.rsl_rl import (  # noqa: E402
    RslRlVecEnvWrapper,
    check_rsl_rl_version,
    create_rsl_rl_runner,
    handle_deprecated_rsl_rl_cfg,
)

from isaaclab_tasks.utils import resolve_task_config  # noqa: E402

from evaluate import cli_args, parse_args, resolve_checkpoint  # noqa: E402


def isolate_rng(manager, groups: set[str], device: str, seed: int):
    """Keep the observation ``groups`` of ``manager`` (a student's: noise, dropout, delays, odometry drift) and its resets
    off the global random stream: they draw on a stream of their own, kept from call to call. (The privileged policy's
    group and the walking policy's own observations stay on the global stream, as in every other controller's run.)"""
    import torch

    dev = torch.device(device)
    cuda = [dev.index if dev.index is not None else torch.cuda.current_device()] if dev.type == "cuda" else []
    state = {}

    def own(fn):
        def run(*args, **kwargs):
            with torch.random.fork_rng(devices=cuda):
                if state:
                    torch.set_rng_state(state["cpu"])
                    if cuda:
                        torch.cuda.set_rng_state(state["cuda"], cuda[0])
                else:
                    torch.random.default_generator.manual_seed(seed)
                    if cuda:
                        with torch.cuda.device(cuda[0]):
                            torch.cuda.manual_seed(seed)
                out = fn(*args, **kwargs)
                state["cpu"] = torch.get_rng_state()
                if cuda:
                    state["cuda"] = torch.cuda.get_rng_state(cuda[0])
            return out

        return run

    compute_group, isolated = manager.compute_group, own(manager.compute_group)
    manager.compute_group = lambda name, *a, **k: (isolated if name in groups else compute_group)(name, *a, **k)
    manager.reset = own(manager.reset)


def main(argv):
    own = argparse.ArgumentParser(add_help=False)
    own.add_argument("--setup", required=True, choices=("sidewalk", "crossing"))
    own.add_argument("--label", default="rl_policy")
    own.add_argument("--heading_noise", type=float, default=0.2)
    own.add_argument("--all_aware", action="store_true", help="Every pedestrian perceives the robot (analysis condition).")
    own.add_argument("--crowd_scale", type=float, default=1.0,
                     help="Factor on each tile's pedestrian budget (analysis: a denser crowd than in training).")
    own.add_argument("--view_fov", type=float, default=None,
                     help="Analysis: observe pedestrians only within this horizontal angle (deg) around the heading.")
    own.add_argument("--hold_s", type=float, default=None, help="Analysis: hold each command for this long (s).")
    own.add_argument("--warmup", type=int, default=10)
    own.add_argument("--out", required=True)
    mine, rest = own.parse_known_args(argv)
    if not any(a == "--task" or a.startswith("--task=") for a in rest):
        rest = ["--task", "G1Patrol-Navigate-NYC-GameView", *rest]
    args_cli = parse_args(rest)
    installed_version = check_rsl_rl_version()

    from g1_patrol.bench.protocol import SETUPS, summarize
    from g1_patrol.tasks.navigation.nyc.terrain_cfg import nyc_terrain_generator_cfg

    env_cfg, agent_cfg = resolve_task_config(args_cli.task, args_cli.agent, play_mode=True)
    env_cfg.scene.terrain.max_init_terrain_level = None  # difficulty levels drawn uniformly
    env_cfg.curriculum.levels = None
    env_cfg.scene.terrain.terrain_generator = nyc_terrain_generator_cfg(kinds=list(SETUPS[mine.setup].kinds))
    env_cfg.commands.nyc.spawn_heading_noise = mine.heading_noise
    if mine.all_aware:
        env_cfg.commands.nyc.aware_easy = env_cfg.commands.nyc.aware_hard = 1.0
    env_cfg.commands.nyc.observed_fov_deg = mine.view_fov
    env_cfg.commands.nyc.crowd_scale = mine.crowd_scale
    env_cfg.actions.walker.squash = "tanh"  # the policy's own output mapping (the benchmark task clamps commands)
    os.makedirs(mine.out, exist_ok=True)
    with launch_simulation(env_cfg, args_cli), contextlib.ExitStack() as cleanup:
        import torch

        from g1_patrol.bench.controllers import STEP_S
        from g1_patrol.bench.tracker import EpisodeTracker
        from g1_patrol.tasks.navigation.nyc.kinds import ALL_KINDS

        agent_cfg = cli_args.update_rsl_rl_cfg(agent_cfg, args_cli)
        agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, installed_version)
        if args_cli.num_envs is not None:
            env_cfg.scene.num_envs = args_cli.num_envs
        env_cfg.seed = args_cli.seed
        log_root_path = os.path.abspath(os.path.join("logs", "rsl_rl", agent_cfg.experiment_name))
        checkpoint = resolve_checkpoint(args_cli, agent_cfg, log_root_path)
        student = hasattr(env_cfg.observations, "student")
        if student:  # (building a student's observations draws on the stream; the benchmark world's builds draw nothing)
            from isaaclab.managers import ObservationManager

            build = ObservationManager.__init__

            def neutral_build(self, cfg, env_):
                if isinstance(cfg, dict) or not hasattr(cfg, "student"):  # (the walking policy's own observations)
                    return build(self, cfg, env_)
                with torch.random.fork_rng(devices=[torch.device(env_.device).index or 0]):
                    return build(self, cfg, env_)

            ObservationManager.__init__ = neutral_build
        env = create_isaaclab_env(args_cli.task, env_cfg, args_cli, convert_marl_to_single_agent=False)
        cleanup.callback(lambda: close_env(env))
        if student:
            ObservationManager.__init__ = build
        groups = set(env.unwrapped.observation_manager.active_terms)
        if groups - {"policy"}:  # (a student's observations: their noise must not shift the episodes)
            isolate_rng(env.unwrapped.observation_manager, groups - {"policy"}, env.unwrapped.device, args_cli.seed + 7919)
        env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
        runner = create_rsl_rl_runner(env, agent_cfg)
        runner.load(checkpoint)
        policy = runner.get_inference_policy(device=env.unwrapped.device)
        base = env.unwrapped
        assert abs(base.step_dt - STEP_S) < 1e-6, base.step_dt
        scenario = base.command_manager.get_term("nyc")
        walker = base.action_manager.get_term("walker")
        n = base.num_envs
        with open(os.path.join(mine.out, "config.json"), "w") as fh:
            json.dump({"model": mine.label, "checkpoint": checkpoint, "task": args_cli.task, "agent": args_cli.agent,
                       "observation_groups": sorted(groups), "setup": mine.setup, "track": "goal",
                       "num_envs": n, "seed": args_cli.seed, "heading_noise": mine.heading_noise,
                       "all_aware": bool(mine.all_aware), "view_fov": mine.view_fov, "hold_s": mine.hold_s,
                       "crowd_scale": mine.crowd_scale, "kinds": list(SETUPS[mine.setup].kinds), "argv": argv}, fh,
                      indent=1)

        obs = env.get_observations()  # (the wrapper reset the environment once, as run.py does)
        # the warm-up of the benchmark: standing (zero commands) for the same time as the models
        walker.cfg.squash = "clamp"
        stand = torch.zeros(n, 3, device=base.device)
        with torch.inference_mode():
            for _ in range(mine.warmup):
                obs, _, dones, _ = env.step(stand)
                policy.reset(dones)
        walker.cfg.squash = "tanh"
        tracker = EpisodeTracker(scenario, base.termination_manager, args_cli.seed, mine.warmup * STEP_S, ALL_KINDS)
        t0 = time.time()
        log = open(os.path.join(mine.out, "decisions.jsonl"), "w")  # (the walker's command every 0.5 s, for comparison)
        cleanup.callback(log.close)
        k = 0
        hold = max(1, round(mine.hold_s / STEP_S)) if mine.hold_s else 1
        with torch.inference_mode():
            while tracker.active.any() and tracker.t[tracker.active].max() < env_cfg.episode_length_s + 1.0:
                if k % 5 == 0:
                    cmd = walker.command.cpu().numpy()
                    gap = scenario.pedestrian_clearance().cpu().numpy()
                    for i in tracker.active.nonzero()[0]:
                        log.write(json.dumps({"k": k, "env": int(i), "t": round(float(tracker.t[i]), 2),
                                              "ped_gap": round(float(gap[i]), 2),
                                              "cmd": [round(float(v), 3) for v in cmd[i]]}) + "\n")
                if k % hold == 0:
                    actions = policy(obs)
                else:  # (a robot that has just been reset keeps the held command; its episode has ended)
                    actions = actions.clone()
                obs, _, dones, _ = env.step(actions)
                policy.reset(dones)
                tracker.step(dones.bool().cpu().numpy(), STEP_S)
                k += 1
        episodes = tracker.finish()
        with open(os.path.join(mine.out, "episodes.jsonl"), "w") as fh:
            for e in episodes:
                fh.write(json.dumps(e) + "\n")
        metrics = {"model": mine.label, "setup": mine.setup, "track": "goal", "seed": args_cli.seed, "cosmos": False,
                   **summarize(episodes), "success_line": bool(getattr(env_cfg.commands.nyc, "success_line", False)),
                   "all_aware": bool(mine.all_aware), "view_fov": mine.view_fov, "hold_s": mine.hold_s,
                   "decisions": None, "mean_latency_s": None, "wall_s": round(time.time() - t0, 1)}
        with open(os.path.join(mine.out, "metrics.json"), "w") as fh:
            json.dump(metrics, fh, indent=1)
        print(json.dumps(metrics), flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
