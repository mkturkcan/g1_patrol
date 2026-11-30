"""How models move: from the decisions of benchmark runs (``decisions.jsonl``), the mean commanded forward speed by the
distance to the nearest pedestrian, the share of decisions that stop, turn or sidestep, and the action vocabulary used.
Decisions that set a multi-step plan (EgoActor) count with the plan's mean command, weighted by its duration. Each
statistic has a 95% bootstrap interval over episodes (``<name>_ci``).

Usage:
    python scripts/bench/behavior.py --root logs/bench --out logs/bench/report/behavior.json
"""

import argparse
import glob
import json
import os
from collections import Counter, defaultdict

import numpy as np

BINS = ((0.0, 1.0), (1.0, 2.0), (2.0, 4.0), (4.0, 1e9))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", default="logs/bench")
    parser.add_argument("--out", default="logs/bench/report/behavior.json")
    parser.add_argument("--frames", default="render", choices=("render", "cosmos"))
    args = parser.parse_args()
    rows = defaultdict(list)
    vocab = defaultdict(Counter)
    for cfg_path in glob.glob(os.path.join(args.root, "*", "*", "config.json")):
        run = os.path.dirname(cfg_path)
        if not (os.path.exists(os.path.join(run, "metrics.json")) and os.path.exists(os.path.join(run, "decisions.jsonl"))):
            continue  # (unfinished runs, and policies that log no decisions)
        cfg = json.load(open(cfg_path))
        if bool(cfg.get("cosmos")) != (args.frames == "cosmos"):
            continue
        key = (cfg["model"], cfg["setup"], cfg["track"])
        for line in open(os.path.join(os.path.dirname(cfg_path), "decisions.jsonl")):
            d = json.loads(line)
            rows[key].append((d.get("plan_mean", d["cmd"]), d["ped_gap"], d.get("plan_s", 1.0), (cfg["seed"], d["env"])))
            tag = d.get("action") or d.get("keys")
            if tag:
                vocab[key][tag if len(tag) < 40 else tag[:40]] += 1
    out = {}
    rng = np.random.default_rng(0)
    for key, rs in sorted(rows.items()):
        cmd = np.array([r[0] for r in rs], dtype=float)
        gap = np.array([r[1] for r in rs], dtype=float)
        w = np.array([r[2] for r in rs], dtype=float)
        episodes = sorted({r[3] for r in rs})
        ep = np.array([episodes.index(r[3]) for r in rs])
        stats = {"mean_vx": (cmd[:, 0], np.ones(len(rs), bool)),  # name -> (value, decisions that count)
                 "stop_share": ((np.abs(cmd).sum(axis=1) < 1e-3).astype(float), np.ones(len(rs), bool)),
                 "turn_share": ((np.abs(cmd[:, 2]) > 0.2).astype(float), np.ones(len(rs), bool)),
                 "sidestep_share": ((np.abs(cmd[:, 1]) > 0.05).astype(float), np.ones(len(rs), bool)),
                 "backward_share": ((cmd[:, 0] < -0.05).astype(float), np.ones(len(rs), bool))}
        for lo, hi in BINS:
            stats[f"vx_ped_{lo:g}-{hi:g}m" if hi < 1e8 else f"vx_ped_{lo:g}m+"] = (cmd[:, 0], (gap >= lo) & (gap < hi))
        m = {"decisions": len(rs), "episodes": len(episodes)}
        boot = rng.integers(0, len(episodes), (2000, len(episodes)))
        for name, (value, sel) in stats.items():
            num = np.bincount(ep, weights=w * value * sel, minlength=len(episodes))  # per episode
            den = np.bincount(ep, weights=w * sel, minlength=len(episodes))
            if den.sum() <= 0:
                m[name], m[f"{name}_ci"] = None, None
                continue
            m[name] = float(num.sum() / den.sum())
            b = num[boot].sum(1) / np.maximum(den[boot].sum(1), 1e-9)
            m[f"{name}_ci"] = [float(x) for x in np.percentile(b, [2.5, 97.5])]
        m["top_actions"] = vocab[key].most_common(6)
        out["|".join(key)] = m
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as fh:
        json.dump(out, fh, indent=1)
    for k, m in out.items():
        bins = " ".join(f"{(m[f'vx_ped_{lo:g}-{hi:g}m' if hi < 1e8 else f'vx_ped_{lo:g}m+'] or float('nan')):.2f}"
                        for lo, hi in BINS)
        print(f"{k:42s} n {m['decisions']:6d} vx {m['mean_vx']:.2f} | vx by ped gap <1/1-2/2-4/4+ m: {bins} | stop "
              f"{m['stop_share']:.0%} turn {m['turn_share']:.0%} side {m['sidestep_share']:.0%} back {m['backward_share']:.0%}")


if __name__ == "__main__":
    main()
