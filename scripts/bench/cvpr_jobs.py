"""Job files for every run of the CVPR paper (paper/sidestep_bench), for ``scripts/bench/sched.py``. Each experiment
writes ``jobs_<name>.jsonl`` to ``--out``; run them with ``python scripts/bench/sched.py <jobs file> <slots per GPU>``
once the inference servers the jobs name are up (Qwen3.5-27B on port 8003 over GPUs 0-1, Gemma 4 31B on port 8031 over
GPUs 2-3; the E2 models as listed in E2_PHASES). Jobs whose ``metrics.json`` exists are skipped, so a crashed run is
re-run by running its file again.

Experiments:
    test        the full interface on the test seeds (labels <model>_stack-road-lidar-360-wide, logs/bench_test)
    testrule    the fixed rule with the full interface on the test seeds
    fact        E1: the 2^(6-2) factorial over the interface's components, goal track (logs/bench_fact)
    fact_lang   E1 on the language track
    rulefact    the full 2^4 factorial over the components the fixed rule can use
    e2a..e2d    E2: the full interface on the other open models with a VLMnav adapter (logs/bench_e2)
    e2hy        Hy-Embodied-VLM-1.0 with the full interface without steps (its negative lift; every GPU free)
    e2plain_a..d  plain VLMnav for the E2 models on the same servers as their interface runs (labels <model>_plain)
    e3          onboard perception: the head camera's tracker and a noisy 360 degree tracker (logs/bench_e3)
    e5seeds     seeds 4-6 of the headline configurations, with render clips for the facing check (logs/bench_seeds)
    anticip     what anticipation needs: the full interface with static people (no forecast) and with ideal tracks
                limited to the camera's view (logs/bench_anticip)
    e5aware     an attentive crowd (logs/bench_aware2)
    peopletext  plain VLMnav with the people in view listed in the prompt
    sens        the anticipation horizon and gap (logs/bench_sens)
    figviews    the views of one run with and without the interface, for the example figure (logs/bench_views2)
    thinkviews  the views of plain VLMnav runs for the reasoning probe (with figviews' plain run: both setups, seeds 1-3)
    dwa         a dynamic-window planner with the fixed rule's interface inputs, at 0.5 s and 0.1 s (logs/bench_test)
    dwaroute    the same with progress along the start heading on the language track (labels dwa-route*)
    dwaseeds    dwaroute on seeds 4-6, next to the models' and the rule's runs (logs/bench_seeds)
    students    the lidar and depth-camera students (non-privileged) and the privileged policy in their worlds
    latency     the full interface with 0.2 s and 0.3 s of inference latency in the loop (logs/bench_latency)

Usage:
    python scripts/bench/cvpr_jobs.py all --out logs/jobs
"""

import argparse
import itertools
import json
import os

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
LOGS = os.path.join(REPO, "logs")
P = "src/g1_patrol/bench/prompts/"
SEEDS, SETUPS = (1, 2, 3), ("sidewalk", "crossing")
MODELS = {"qwen3.5-27b-vlmnav": (["--server", "http://127.0.0.1:8003/v1", "--served_name", "vlm27"], (0, 1)),
          "gemma-4-31b-vlmnav": (["--server", "http://127.0.0.1:8031/v1", "--served_name", "vlm"], (2, 3))}
# the full interface: avoidance prompt, steps (lidar-checked), anticipation over 2 s, 0.5 s decisions, map, lidar, 360
# degree tracks, 0.40 m corridor (the same flags in two orders, as the runs were made)
FULL = ["--prompt_file", P + "vlmnav_avoid.txt", "--evasive", "--safe_evasive", "--motion_arrows", "2.0", "--plan_s", "0.5",
        "--roadway_arrows", "--lidar_arrows", "--people360", "--half_width", "0.40"]
RULE_FULL = ["--plan_s", "0.5", "--motion_arrows", "2.0", "--lidar_arrows", "--roadway_arrows", "--people360",
             "--half_width", "0.40"]
E2_PHASES = {  # model label -> (port, served name, [(gpu, slots), ...] cycled over the jobs); servers per phase
    "a": {"qwen3.5-9b-vlmnav": (8001, "vlm", [(0, 3)]), "mimo-embodied-7b-vlmnav": (8006, "vlm", [(1, 3)]),
          "embodied-r1.5-vlmnav": (8012, "vlm", [(2, 3)]), "unifolm-er-1-vlmnav": (8011, "vlm", [(3, 3)])},
    "b": {"qwen3.8-27b-vlmnav": (8005, "vlm38", [(0, 2), (1, 3), (1, 3)]),
          "hy-embodied-vlmnav": (8041, "vlm", [(3, 3), (3, 3), (2, 1)])},
    "c": {"qwen3.5-122b-vlmnav": (8007, "vlm122", [(0, 3), (1, 3)])},
    "d": {"qwen3.8-flash-vlmnav": (8051, "vlm", [(0, 2), (1, 2), (2, 2), (3, 2)])},
    "e": {"hy-embodied-vlmnav": (8041, "vlm", [(0, 3), (1, 3), (3, 3)])},  # (server on GPU 2)
}


def run_args(label, setup, track, seed, record="1"):
    return ["--label", label, "--track", track, "--setup", setup, "--seed", str(seed), "--num_envs", "32", "--record",
            record]


def job(name, gpu, args, out, slots=2):
    return {"name": name, "gpu": gpu, "slots": slots, "script": "run.py", "args": args, "out": out}


def drop(args, *names):
    return [a for a in args if a not in names]


# ---- the factorial designs

def design():
    """The 16 runs of the 2^(6-2) design (factors prompt, rate, anticipation, clearance, map, steps; E = ABC, F = BCD)."""
    runs = []
    for a, b, c, d in itertools.product((0, 1), repeat=4):
        s = lambda x: 1 if x else -1  # noqa: E731
        runs.append((a, b, c, d, int(s(a) * s(b) * s(c) > 0), int(s(b) * s(c) * s(d) > 0)))
    assert (0,) * 6 in runs and (1,) * 6 in runs
    # the cheap 1.0 s runs first, the slow ones last, so that the corners and half of the design land early
    return sorted(runs, key=lambda r: (r != (1,) * 6 and r != (0,) * 6, r[1], r))


def flags(a, b, c, d, e, f):
    out = ["--plan_s", "0.5" if b else "1.0"]
    if a:
        out += ["--prompt_file", P + "vlmnav_avoid.txt"]
    if c:
        out += ["--motion_arrows", "2.0", "--people360"]
    if d:
        out += ["--half_width", "0.40", "--lidar_arrows"] + (["--safe_evasive"] if f else [])
    if e:
        out += ["--roadway_arrows"]
    if f:
        out += ["--evasive"]
    return out


def fact(track="goal"):
    jobs, k = [], 0
    for run in design():
        code = "".join(map(str, run))
        for seed in SEEDS:
            for setup in SETUPS:
                for m, (margs, gpus) in MODELS.items():
                    label = f"{m}_f{code}"
                    name = f"{label}/{setup}-s{seed}" if track == "goal" else f"{label}/lang-{setup}-s{seed}"
                    jobs.append(job(name, gpus[k % 2], ["--model", "vlmnav", *margs, *flags(*run),
                                                       *run_args(label, setup, track, seed)],
                                    f"{LOGS}/bench_fact/{label}/{setup}-{track}-s{seed}"))
                k += 1
    return jobs


def rulefact():
    jobs, k = [], 0
    for b, c, d, e in itertools.product((0, 1), repeat=4):
        label = f"vlmnav-rule_f0{b}{c}{d}{e}0"
        args = drop(flags(0, b, c, d, e, 0), "--safe_evasive")
        for seed in SEEDS:
            for setup in SETUPS:
                jobs.append(job(f"{label}/{setup}-s{seed}", k % 4, ["--model", "vlmnav_rule", *args,
                                                                    *run_args(label, setup, "goal", seed)],
                                f"{LOGS}/bench_fact/{label}/{setup}-goal-s{seed}"))
                k += 1
    return jobs


def per_model(root, conds, track="goal"):
    """Both models under each condition (label suffix -> run.py args), goal track, factorial-style names."""
    jobs, k = [], 0
    for seed in SEEDS:
        for setup in SETUPS:
            for cond, cargs in conds.items():
                for m, (margs, gpus) in MODELS.items():
                    label = f"{m}_{cond}"
                    jobs.append(job(f"{label}/{setup}-s{seed}", gpus[k % 2], ["--model", "vlmnav", *margs, *cargs,
                                                                             *run_args(label, setup, track, seed)],
                                    f"{LOGS}/{root}/{label}/{setup}-{track}-s{seed}"))
                k += 1
    return jobs


def sens():
    base = drop(FULL, "--motion_arrows", "2.0")
    conds = {"full-h1": base + ["--motion_arrows", "1.0"], "full-h3": base + ["--motion_arrows", "3.0"],
             "full-g04": base + ["--motion_arrows", "2.0", "--anticipation_gap", "0.4"],
             "full-g08": base + ["--motion_arrows", "2.0", "--anticipation_gap", "0.8"]}
    return per_model("bench_sens", conds)


# ---- per-cell experiments (names <label>/<setup>-<track>-s<seed>)

def jobs_for(root, conds, setups, tracks, seeds, rule_conds=None, extra=(), record="1", tail=()):
    jobs, k = [], 0
    for seed in seeds:
        for setup in setups:
            for track in tracks:
                for cond, cargs in conds.items():
                    for m, (margs, gpus) in MODELS.items():
                        label = f"{m}_{cond}"
                        jobs.append(job(f"{label}/{setup}-{track}-s{seed}", gpus[k % 2],
                                        ["--model", "vlmnav", *margs, *cargs, *extra,
                                         *run_args(label, setup, track, seed, record), *tail],
                                        f"{LOGS}/{root}/{label}/{setup}-{track}-s{seed}"))
                    k += 1
                for cond, cargs in (rule_conds or {}).items():
                    label = f"vlmnav-rule_{cond}"
                    jobs.append(job(f"{label}/{setup}-{track}-s{seed}", k % 4,
                                    ["--model", "vlmnav_rule", *cargs, *extra, *run_args(label, setup, track, seed), *tail],
                                    f"{LOGS}/{root}/{label}/{setup}-{track}-s{seed}"))
                    k += 1
    return jobs


def e2(phase, cond="full", cargs=FULL):
    jobs = []
    for m, (port, name, gpus) in E2_PHASES[phase].items():
        k = 0
        for seed in SEEDS:
            for setup in SETUPS:
                for track in ("goal", "language"):
                    gpu, slots = gpus[k % len(gpus)]
                    k += 1
                    label = f"{m}_{cond}"
                    jobs.append(job(f"{label}/{setup}-{track}-s{seed}", gpu,
                                    ["--model", "vlmnav", "--server", f"http://127.0.0.1:{port}/v1", "--served_name", name,
                                     *cargs, *run_args(label, setup, track, seed)],
                                    f"{LOGS}/bench_e2/{label}/{setup}-{track}-s{seed}", slots))
    jobs.sort(key=lambda j: (j["name"].split("/")[1], j["name"]))  # (every server busy from the start)
    return jobs


def testrule():
    """The fixed rule with the full interface on the test seeds (no server)."""
    jobs, k = [], 0
    for seed in SEEDS:
        for setup in SETUPS:
            for track in ("goal", "language"):
                label = "vlmnav-rule_full"
                jobs.append(job(f"{label}/{setup}-{track}-s{seed}", k % 3,
                                ["--model", "vlmnav_rule", *RULE_FULL, *run_args(label, setup, track, seed, "2")],
                                f"{LOGS}/bench_test/{label}/{setup}-{track}-s{seed}"))
                k += 1
    return jobs


def figviews():
    srv = MODELS["qwen3.5-27b-vlmnav"][0]
    jobs = []
    for k, (label, extra) in enumerate((("qwen3.5-27b-vlmnav_figplain", []), ("qwen3.5-27b-vlmnav_figfull", FULL))):
        args = ["--model", "vlmnav", *srv, *extra, *run_args(label, "sidewalk", "goal", 1), "--dump_views", "32"]
        jobs.append(job(f"{label}/sidewalk-goal-s1", k, args, f"{LOGS}/bench_views2/{label}/sidewalk-goal-s1"))
    return jobs


def thinkviews():
    """Plain VLMnav runs with dumped views for the reasoning probe (think_probe.py); figviews' plain run is sidewalk s1."""
    srv, label, jobs = MODELS["qwen3.5-27b-vlmnav"][0], "qwen3.5-27b-vlmnav_thinkplain", []
    for seed in SEEDS:
        for setup in SETUPS:
            if (setup, seed) != ("sidewalk", 1):
                args = ["--model", "vlmnav", *srv, *run_args(label, setup, "goal", seed), "--dump_views", "32"]
                jobs.append(job(f"{label}/{setup}-goal-s{seed}", len(jobs) % 2, args,
                                f"{LOGS}/bench_views2/{label}/{setup}-goal-s{seed}"))
    return jobs


def dwa(route=False, seeds=SEEDS, root="bench_test"):
    """The dynamic-window planner (run.py --model dwa) with the inputs of the fixed rule's full interface, deciding every
    0.5 s like the interface and every 0.1 s like the privileged policy; no server. With ``route``, on the language
    track it measures progress along the heading it started with (from odometry) instead of its current heading, which
    keeps it on its route (labels dwa-route*; the goal track is unchanged). ``seeds``/``root``: seeds 4-6 next to the
    models' and the rule's runs in logs/bench_seeds (a replication on episodes the planner analysis did not use)."""
    jobs = []
    for label, plan in (("dwa-route_full", "0.5"), ("dwa-route-fast_full", "0.1")) if route else (("dwa_full", "0.5"),
                                                                                                ("dwa-fast_full", "0.1")):
        for seed in seeds:
            for setup in SETUPS:
                for track in ("goal", "language"):
                    args = ["--model", "dwa", "--plan_s", plan, *RULE_FULL[2:], *(["--route_heading"] if route else []),
                            *run_args(label, setup, track, seed)]
                    jobs.append(job(f"{label}/{setup}-{track}-s{seed}", len(jobs) % 4, args,
                                    f"{LOGS}/{root}/{label}/{setup}-{track}-s{seed}"))
    return jobs


def students():
    """The non-privileged policies (the released lidar and depth-camera students, distilled from the privileged policy)
    in the benchmark's world with their own sensors (scripts/bench/run_policy.py), goal track, test seeds; and the
    privileged policy in the same worlds, which must play its game-view episodes exactly (logs/bench_students)."""
    jobs = []
    for world, tag in (("Lidar", "lidar"), ("Camera", "camera")):
        task = f"G1Patrol-Navigate-NYC-GameView-{world}"
        for label, checkpoint, agent in ((f"rl_{tag}_student", f"logs/rsl_rl/g1_nyc_{tag}_student/release", []),
                                         (f"rl_teacher_{tag}world", "logs/rsl_rl/g1_nyc_teacher/release",
                                          ["--agent", "rsl_rl_teacher_cfg_entry_point"])):
            for seed in SEEDS:
                for setup in SETUPS:
                    args = ["--task", task, *agent, "--checkpoint", checkpoint, "--label", label, "--setup", setup,
                            "--seed", str(seed), "--num_envs", "32"]
                    jobs.append({**job(f"{label}/{setup}-goal-s{seed}", len(jobs) % 4, args,
                                       f"{LOGS}/bench_students/{label}/{setup}-goal-s{seed}"), "script": "run_policy.py"})
    return jobs


EXPERIMENTS = {
    "test": lambda: jobs_for("bench_test", {"stack-road-lidar-360-wide": FULL}, SETUPS, ("goal", "language"), SEEDS,
                             record="2"),
    "testrule": testrule,
    "fact": fact,
    "fact_lang": lambda: fact("language"),
    "rulefact": rulefact,
    "e2a": lambda: e2("a"), "e2b": lambda: e2("b"), "e2c": lambda: e2("c"), "e2d": lambda: e2("d"),
    "e2hy": lambda: e2("e", "nosteps", drop(FULL, "--evasive", "--safe_evasive")),
    "e2plain_a": lambda: e2("a", "plain", []), "e2plain_b": lambda: e2("b", "plain", []),
    "e2plain_c": lambda: e2("c", "plain", []), "e2plain_d": lambda: e2("d", "plain", []),
    "e3": lambda: jobs_for("bench_e3", {"full-camera": drop(FULL, "--people360") + ["--perception", "camera"],
                                        "full-noisy": FULL + ["--perception", "noisy"]}, SETUPS, ("goal",), SEEDS,
                           {"full-camera": drop(RULE_FULL, "--people360") + ["--perception", "camera"]}),
    "e5seeds": lambda: jobs_for("bench_seeds", {"base": [], "stack-road-lidar-360-wide": FULL}, SETUPS,
                                ("goal", "language"), (4, 5, 6), {"full": RULE_FULL}, tail=("--dump_clips", "16")),
    "anticip": lambda: jobs_for("bench_anticip", {"full-static": FULL + ["--static_people"],
                                                  "full-fov": drop(FULL, "--people360")}, SETUPS, ("goal",), SEEDS,
                                {"full-static": RULE_FULL + ["--static_people"], "full-fov": drop(RULE_FULL, "--people360")}),
    "latency": lambda: jobs_for("bench_latency", {"full-lat02": FULL + ["--latency_s", "0.2"],
                                                  "full-lat03": FULL + ["--latency_s", "0.3"]}, SETUPS, ("goal",), SEEDS,
                                {"full-lat02": RULE_FULL + ["--latency_s", "0.2"],
                                 "full-lat03": RULE_FULL + ["--latency_s", "0.3"]}),
    "e5aware": lambda: jobs_for("bench_aware2", {"base": [], "full": FULL}, SETUPS, ("goal",), SEEDS, {"full": RULE_FULL},
                                extra=("--all_aware",)),
    "peopletext": lambda: per_model("bench_fact", {"peopletext": ["--plan_s", "1.0", "--people_text"]}),
    "sens": sens,
    "figviews": figviews,
    "thinkviews": thinkviews,
    "dwa": dwa,
    "dwaroute": lambda: dwa(route=True),
    "dwaseeds": lambda: dwa(route=True, seeds=(4, 5, 6), root="bench_seeds"),
    "students": students,
}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("experiment", choices=["all", *EXPERIMENTS])
    parser.add_argument("--out", default=os.path.join(LOGS, "jobs"))
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)
    for name in EXPERIMENTS if args.experiment == "all" else [args.experiment]:
        jobs = EXPERIMENTS[name]()
        with open(os.path.join(args.out, f"jobs_{name}.jsonl"), "w") as fh:
            fh.write("".join(json.dumps(j) + "\n" for j in jobs))
        print(f"{name}: {len(jobs)} jobs")


if __name__ == "__main__":
    main()
