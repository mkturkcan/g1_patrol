"""Macros and the page's row for Route-ORCA (g1_patrol.bench.planners) from logs/bench_planner and the references' logs:
writes paper/sidestep_bench/numbers/route_orca.tex and docs/sidestep/route_orca.json.

    python scripts/bench/route_orca_numbers.py
"""
import glob
import json
import math
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "src"))
from g1_patrol.bench.protocol import bootstrap, wilson  # noqa: E402

LOGS = os.path.join(ROOT, "logs")


def load(path):
    out = {}
    for f in sorted(glob.glob(os.path.join(LOGS, path, "*-goal-s*", "episodes.jsonl"))):
        cell = f.split(os.sep)[-2]
        for line in open(f):
            e = json.loads(line)
            out[(cell, e["env"])] = e
    return out


def mcnemar(a, b):
    n01, n10 = int(((a == 1) & (b == 0)).sum()), int(((a == 0) & (b == 1)).sum())
    n = n01 + n10
    return 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(min(n01, n10) + 1)) / 2 ** n)


def rate(d, outcome="goal_reached", kind=None, setup=None):
    sel = [e for (cell, _), e in d.items() if (kind is None or e["kind"] == kind) and (setup is None or cell.startswith(setup))]
    k = sum(e["outcome"] == outcome for e in sel)
    return k, len(sel)


def paired(a, b, outcome="goal_reached"):
    keys = sorted(set(a) & set(b))
    x = np.array([a[k]["outcome"] == outcome for k in keys], float)
    y = np.array([b[k]["outcome"] == outcome for k in keys], float)
    lo, hi = bootstrap(x - y)
    return 100 * (x - y).mean(), 100 * lo, 100 * hi, mcnemar(x, y)


def sgn(v):
    return ("+" if v > 0 else "$-$" if v < 0 else "") + f"{abs(v):.1f}"


def pval(p):
    return "p < 0.001" if p < 0.001 else f"p = {p:.3f}" if p < 0.01 else f"p = {p:.2f}"


def main():
    route, orca = load("bench_planner/test/route_orca"), load("bench_test/orca_full")
    dwa, teacher = load("bench_test/dwa_full"), load("bench_students/rl_teacher_lidarworld")
    rep_route, rep_orca = load("bench_planner/rep/route_orca"), load("bench_planner/rep/orca")
    macros = {}

    def pct(name, d, outcome="goal_reached"):
        k, n = rate(d, outcome)
        lo, hi = wilson(k, n)
        macros[name] = f"{100 * k / n:.0f}\\%"
        macros[name + "CI"] = f"[{100 * lo:.0f}, {100 * hi:.0f}]"

    pct("roSucc", route); pct("roPed", route, "pedestrian_collision"); pct("roTimeout", route, "time_out")
    pct("roOrcaTimeout", orca, "time_out"); pct("roOrcaPed", orca, "pedestrian_collision")
    pct("roRepSucc", rep_route); pct("roRepOrcaSucc", rep_orca)
    pct("roRepPed", rep_route, "pedestrian_collision"); pct("roRepOrcaPed", rep_orca, "pedestrian_collision")
    comps = {"Orca": orca, "Dwa": dwa, "Teacher": teacher}
    ps = {k: paired(route, v)[3] for k, v in comps.items()}
    order = sorted(ps, key=ps.get)
    holm, run = {}, 0.0
    for r, k in enumerate(order):
        run = max(run, min(1.0, ps[k] * (len(order) - r)))
        holm[k] = run
    for k, v in comps.items():
        d, lo, hi, _ = paired(route, v)
        macros[f"roVs{k}"] = sgn(d)
        macros[f"roVs{k}CI"] = f"[{sgn(lo)}, {sgn(hi)}]"
        macros[f"roVs{k}PHolm"] = pval(holm[k]).replace("p", "$p$", 1) + " (Holm)"
    for name, a, b in (("roPedVsOrca", route, orca), ("roRepVsOrca", rep_route, rep_orca), ("roRepPedVsOrca", rep_route, rep_orca)):
        d, lo, hi, p = paired(a, b, "pedestrian_collision" if "Ped" in name else "goal_reached")
        macros[name] = sgn(d)
        macros[name + "CI"] = f"[{sgn(lo)}, {sgn(hi)}]"
        macros[name + "P"] = pval(p).replace("p", "$p$", 1)
    for kind, tag in (("construction", "Construction"), ("bottleneck", "Doorway")):
        for lab, d in (("ro", route), ("roOrca", orca)):
            k, n = rate(d, kind=kind)
            macros[f"{lab}{tag}"] = f"{k} of {n}"
    out = os.path.join(ROOT, "paper", "sidestep_bench", "numbers", "route_orca.tex")
    with open(out, "w") as f:
        f.write("% written by scripts/bench/route_orca_numbers.py\n")
        for k, v in macros.items():
            f.write(f"\\newcommand{{\\{k}}}{{{v}\\xspace}}\n")
    row = {"name": "Route-ORCA", "iface": "PAI inputs", "family": "ref"}
    for key, outcome in (("succ", "goal_reached"), ("ped", "pedestrian_collision")):
        k, n = rate(route, outcome)
        lo, hi = wilson(k, n)
        row[key] = [round(100 * k / n), round(100 * lo), round(100 * hi)]
    for setup in ("sidewalk", "crossing"):
        k, n = rate(route, setup=setup)
        row[setup] = round(100 * k / n)
    sp_k = sum(e["outcome"] == "goal_reached" and (e.get("min_ped_gap") is None or e["min_ped_gap"] >= 0.5)
               for e in route.values())
    sp_lo, sp_hi = wilson(sp_k, len(route))
    row.update({"clear": [round(100 * sp_k / len(route)), round(100 * sp_lo), round(100 * sp_hi)],
                "lang_sidewalk": None, "lang_crossing": None, "lang_ped": None})
    json.dump(row, open(os.path.join(ROOT, "docs", "sidestep", "route_orca.json"), "w"))
    print(open(out).read())
    print(row)


if __name__ == "__main__":
    main()
