"""Job lines for planner runs on the goal track (ORCA's inputs), for ``sched.py``: both setups for each seed, GPUs
round robin.

    python scripts/bench/route_orca_jobs.py <out root> <seeds csv> <label>=<model>[:planner json] ... > jobs.jsonl
    python scripts/bench/route_orca_jobs.py logs/bench_planner/test 1,2,3 'route_orca=route_orca:{"responsibility": 1.0}'
"""
import json, sys
root, seeds = sys.argv[1], [int(s) for s in sys.argv[2].split(",")]
k = 0
for spec in sys.argv[3:]:
    name, rest = spec.split("=", 1)
    model, _, pj = rest.partition(":")
    for seed in seeds:
        for setup in ("sidewalk", "crossing"):
            args = ["--model", model, "--label", name, "--setup", setup, "--track", "goal", "--seed", str(seed), "--plan_s", "0.1",
                    "--motion_arrows", "2.0", "--lidar_arrows", "--roadway_arrows", "--people360", "--half_width", "0.40"]
            if pj: args += ["--planner_json", pj]
            print(json.dumps({"name": f"{name}/{setup}-goal-s{seed}", "gpu": k % 4, "args": args, "out": f"{root}/{name}/{setup}-goal-s{seed}"}))
            k += 1
