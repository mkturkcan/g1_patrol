"""The closed-loop realism track: the same model on the same episodes, seeing rendered frames or their streamed
Cosmos3-Nano-Sim-Transfer transfers (``run.py --transfer_stream``), compared episode by episode.

Episodes are paired by setup, seed and robot; their initial conditions (tile kind, difficulty level, start distance)
are checked to be identical. Per setup and pooled over setups: the rate of each outcome under each condition (Wilson
95% intervals), the paired difference (transfer - render) with a 95% bootstrap interval that resamples episodes within
setups, and an exact McNemar test. Also the transfer's health: ticks, seconds per tick, decisions that saw a lagged or
no transferred frame, failed sessions.

Usage:
    python scripts/bench/realism_cl.py --root logs/bench_realism_cl --render qwen3.5-27b-vlmnav_pai04_render \\
        --transfer qwen3.5-27b-vlmnav_pai04_transfer-edge [--out <json>]
"""

import argparse
import glob
import json
import os
from math import comb

import numpy as np

OUTCOMES = {"success": "goal_reached", "pedestrian": "pedestrian_collision", "structure": "obstacle_collision",
            "roadway": "roadway", "time_out": "time_out", "fall": "fall"}


def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p, d = k / n, 1 + z * z / n
    c, h = (p + z * z / (2 * n)) / d, z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (c - h, c + h)


def mcnemar_exact(b, c):
    n = b + c
    return 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


def load(root, label):
    """{(setup, seed, env): episode} of a label's complete runs, and their metrics."""
    episodes, metrics = {}, []
    for path in sorted(glob.glob(os.path.join(root, label, "*-s*", "metrics.json"))):
        run = os.path.dirname(path)
        setup, seed = os.path.basename(run).split("-")[0], int(os.path.basename(run).rsplit("-s", 1)[1])
        metrics.append(json.load(open(path)))
        for line in open(os.path.join(run, "episodes.jsonl")):
            e = json.loads(line)
            episodes[(setup, seed, e["env"])] = e
    return episodes, metrics


def compare(render, transfer, keys, rng, boots=4000):
    out = {}
    setups = sorted({k[0] for k in keys})
    for name, outcome in OUTCOMES.items():
        r = np.array([render[k]["outcome"] == outcome for k in keys], dtype=float)
        t = np.array([transfer[k]["outcome"] == outcome for k in keys], dtype=float)
        strata = [np.flatnonzero([k[0] == s for k in keys]) for s in setups]
        diffs = []
        for _ in range(boots):  # (episodes resampled within setups)
            idx = np.concatenate([rng.choice(s, len(s)) for s in strata])
            diffs.append(t[idx].mean() - r[idx].mean())
        b, c = int(((r == 1) & (t == 0)).sum()), int(((r == 0) & (t == 1)).sum())
        out[name] = {"render": int(r.sum()), "transfer": int(t.sum()), "n": len(keys),
                     "render_ci": wilson(int(r.sum()), len(keys)), "transfer_ci": wilson(int(t.sum()), len(keys)),
                     "diff": float(t.mean() - r.mean()), "diff_ci": (float(np.percentile(diffs, 2.5)),
                                                                     float(np.percentile(diffs, 97.5))),
                     "diff_ci90": (float(np.percentile(diffs, 5)), float(np.percentile(diffs, 95))),  # (TOST)
                     "render_only": b, "transfer_only": c, "p_mcnemar": mcnemar_exact(b, c)}
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", default="logs/bench_realism_cl")
    parser.add_argument("--render", required=True)
    parser.add_argument("--transfer", required=True)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    render, render_metrics = load(args.root, args.render)
    transfer, transfer_metrics = load(args.root, args.transfer)
    keys = sorted(set(render) & set(transfer))
    same = [k for k in keys if all(render[k][f] == transfer[k][f] for f in ("kind", "level", "start_dist"))]
    if len(same) != len(keys):
        raise SystemExit(f"{len(keys) - len(same)} paired episodes differ in their initial conditions")
    rng = np.random.default_rng(0)
    result = {"render": args.render, "transfer": args.transfer, "episodes": len(keys),
              "pooled": compare(render, transfer, keys, rng)}
    for setup in sorted({k[0] for k in keys}):
        result[setup] = compare(render, transfer, [k for k in keys if k[0] == setup], rng)
    health = {f: sum(m.get(f, 0) or 0 for m in transfer_metrics) for f in
              ("transfer_ticks", "transfer_lagged_views", "transfer_missing_views", "transfer_session_failures",
               "decisions")}
    health["transfer_tick_s"] = float(np.mean([m["transfer_tick_s"] for m in transfer_metrics
                                               if m.get("transfer_tick_s")] or [0]))
    health["parsed_rate"] = {"render": float(np.mean([m["parsed_rate"] for m in render_metrics] or [0])),
                             "transfer": float(np.mean([m["parsed_rate"] for m in transfer_metrics] or [0]))}
    result["transfer_health"] = health
    for scope in ["pooled"] + sorted({k[0] for k in keys}):
        print(f"{scope} ({sum(1 for k in keys if scope == 'pooled' or k[0] == scope)} paired episodes)")
        for name, v in result[scope].items():
            print(f"  {name:10s} render {100 * v['render'] / v['n']:5.1f}%  transfer {100 * v['transfer'] / v['n']:5.1f}%"
                  f"  diff {100 * v['diff']:+5.1f} [{100 * v['diff_ci'][0]:+5.1f}, {100 * v['diff_ci'][1]:+5.1f}]"
                  f"  McNemar p {v['p_mcnemar']:.3f}  90% [{100 * v['diff_ci90'][0]:+5.1f}, {100 * v['diff_ci90'][1]:+5.1f}]")
    print("transfer health:", json.dumps(health))
    if args.out:
        json.dump(result, open(args.out, "w"), indent=1)


if __name__ == "__main__":
    main()
