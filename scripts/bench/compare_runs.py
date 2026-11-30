"""Outcomes by tile type of goal-track runs and paired tests against a reference on the same episodes (difference in
success and in pedestrian contact, 95% bootstrap interval, exact McNemar test).

    python scripts/bench/compare_runs.py <root> <reference label> <label> ... [--seeds=7,8]
    python scripts/bench/compare_runs.py logs/bench_planner/test logs/bench_test:orca_full route_orca

A label may be given as <other root>:<label>.
"""
import collections, glob, json, math, sys
import numpy as np
import os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "src"))
from g1_patrol.bench.protocol import bootstrap, wilson
args = [a for a in sys.argv[1:] if not a.startswith("--")]
seeds = None
for a in sys.argv[1:]:
    if a.startswith("--seeds="): seeds = set(int(s) for s in a.split("=")[1].split(","))
root, labels = args[0], args[1:]
def load(spec):
    r, label = (spec.split(":", 1) if ":" in spec else (root, spec))
    out = {}
    for f in sorted(glob.glob(f"{r}/{label}/*-goal-s*/episodes.jsonl")):
        cell = f.split("/")[-2]
        for line in open(f):
            e = json.loads(line)
            if seeds is None or e["seed"] in seeds: out[(cell, e["env"])] = e
    return out
def mcnemar(b, c):
    n = b + c
    if n == 0: return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)
data = {l: load(l) for l in labels}
kinds = ("sidewalk", "scaffold", "construction", "bottleneck", "crosswalk", "plaza")
for l, d in data.items():
    n = len(d); c = collections.Counter(e["outcome"] for e in d.values())
    lo, hi = wilson(c["goal_reached"], n) if n else (0, 0)
    by = {k: f"{sum(e['outcome']=='goal_reached' for e in d.values() if e['kind']==k)}/{sum(e['kind']==k for e in d.values())}" for k in kinds}
    print(f"{l:34s} n {n:3d} success {100*c['goal_reached']/max(n,1):5.1f} [{100*lo:.0f},{100*hi:.0f}] ped {100*c['pedestrian_collision']/max(n,1):4.1f} struct {100*c['obstacle_collision']/max(n,1):4.1f} road {100*c['roadway']/max(n,1):4.1f} timeout {100*c['time_out']/max(n,1):4.1f} fall {c['fall']} | {by}")
ref = data[labels[0]]
for l in labels[1:]:
    keys = sorted(set(ref) & set(data[l]))
    if not keys: continue
    for name, fn in (("success", lambda e: e["outcome"] == "goal_reached"), ("ped contact", lambda e: e["outcome"] == "pedestrian_collision")):
        a = np.array([fn(data[l][k]) for k in keys], float); b = np.array([fn(ref[k]) for k in keys], float)
        lo, hi = bootstrap(a - b)
        print(f"   {l} - {labels[0]} {name}: {100*(a-b).mean():+.1f} [{100*lo:+.1f}, {100*hi:+.1f}] points, n {len(keys)}, McNemar p {mcnemar(int(((a==1)&(b==0)).sum()), int(((a==0)&(b==1)).sum())):.4f}")
