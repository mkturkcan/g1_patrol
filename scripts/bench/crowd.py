"""Paired comparison of two conditions on the same episodes: runs under ``--root`` (e.g. every pedestrian perceives the
robot, ``run.py --all_aware``) against the runs of the same model, or of ``--base_model``, under ``--base`` (the
benchmark's crowd), pooled over seeds. Per model, setup and track: success and pedestrian contacts in each condition
(95% Wilson intervals) and their paired differences (95% bootstrap intervals; exact McNemar tests, Holm-adjusted over
the table's rows, separately for success and contacts).

Writes ``crowd_rows.tex`` (or ``--name``; rows: model, setup, track, episodes, then success in the base condition, in
the other and the difference with its adjusted p, then the same for pedestrian contacts) to ``--out``.

The same pairing compares any two roots run on the same episodes, e.g. VLMnav with the arrows numbered from right to
left (``--root logs/bench_vlmnav_r2l --name numbering_rows.tex``) against the default numbering, or the RL teacher's
perception and decision-rate ablations (``--root logs/bench_teacher --base_model rl_teacher``).

Usage:
    python scripts/bench/crowd.py --root logs/bench_crowd --base logs/bench --out logs/bench/report
"""

import argparse
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from report import holm, mcnemar, tex_signed  # noqa: E402

from g1_patrol.bench.protocol import DISPLAY_NAMES, bootstrap, wilson  # noqa: E402

ORDER = ["idle", "forward", "rl_teacher", "rl_teacher_fov90", "rl_teacher_hold1", "rl_teacher_fov90_hold1",
         "vlmnav_rule_p0.3", "qwen3.8-27b", "qwen3.8-27b-vlmnav", "qwen3.5-27b-vlmnav", "qwen3.5-27b-vlmnav_p0.5",
         "qwen3.5-27b-vlmnav_prev"]


def episodes(run):
    return [json.loads(line) for line in open(os.path.join(run, "episodes.jsonl")) if line.strip()]


def rate(x: np.ndarray) -> str:
    lo, hi = wilson(int(x.sum()), len(x))
    return f"{100 * x.mean():.0f} [{100 * lo:.0f}, {100 * hi:.0f}]"


def pvalue(p: float) -> str:
    """Two decimals, or three below 0.01 and where two would hide the side of 0.05 (as report.fmt_pvalue)."""
    if p < 0.001:
        return "$<$0.001"
    return f"{p:.3f}" if p < 0.01 or 0.045 <= p < 0.055 else f"{p:.2f}"


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", default="logs/bench_crowd")
    parser.add_argument("--base", default="logs/bench")
    parser.add_argument("--base_model", default=None,
                        help="Model of the base runs (default: the same model), or a map 'model=base,model2=base2'.")
    parser.add_argument("--out", default="logs/bench/report")
    parser.add_argument("--name", default="crowd_rows.tex", help="File name of the table rows in --out.")
    parser.add_argument("--models", nargs="*", default=None, help="Only these models of --root.")
    args = parser.parse_args()
    base_of = lambda m: args.base_model or m
    if args.base_model and "=" in args.base_model:
        mapping = dict(kv.split("=") for kv in args.base_model.split(","))
        base_of = lambda m: mapping.get(m, m)
    cells = {}  # (model, setup, track) -> run names (seeds), pooled
    for path in glob.glob(os.path.join(args.root, "*", "*", "metrics.json")):
        model, name = os.path.dirname(path).split(os.sep)[-2:]
        if args.models and model not in args.models:
            continue
        setup, track = name.split("-")[:2]
        cells.setdefault((model, setup, track), []).append(name)
    stats = []
    for (model, setup, track), names in sorted(
            cells.items(), key=lambda kv: (ORDER.index(kv[0][0]) if kv[0][0] in ORDER else len(ORDER), kv[0])):
        ia, ib = {}, {}
        for name in sorted(names):
            base = os.path.join(args.base, base_of(model), name)
            if not os.path.exists(os.path.join(base, "metrics.json")):
                print(f"[crowd] no base run for {model}/{name}; skipped")
                continue
            ia.update({(e["seed"], e["env"]): e for e in episodes(base)})
            ib.update({(e["seed"], e["env"]): e for e in episodes(os.path.join(args.root, model, name))})
        keys = sorted(set(ia) & set(ib))
        if not keys:
            continue
        sa, sb = (np.array([d[k]["outcome"] == "goal_reached" for k in keys]) for d in (ia, ib))
        pa, pb = (np.array([d[k]["outcome"] == "pedestrian_collision" for k in keys]) for d in (ia, ib))
        stats.append({"model": model, "setup": setup, "track": track, "n": len(keys), "sa": sa, "sb": sb, "pa": pa,
                      "pb": pb, "ps": mcnemar(sa, sb), "pp": mcnemar(pa, pb)})
    ps_adj, pp_adj = holm([s["ps"] for s in stats]), holm([s["pp"] for s in stats])
    rows = []
    for s, ps, pp in zip(stats, ps_adj, pp_adj):
        ds, dp = (s["sb"].astype(float) - s["sa"]), (s["pb"].astype(float) - s["pa"])
        ci_s, ci_p = bootstrap(ds), bootstrap(dp)
        rows.append(f"{DISPLAY_NAMES.get(s['model'], s['model'])} & {s['setup']} & {s['track']} & {s['n']} & "
                    f"{rate(s['sa'])} & {rate(s['sb'])} & {tex_signed(ds.mean())} [{tex_signed(ci_s[0])}, "
                    f"{tex_signed(ci_s[1])}] & {pvalue(ps)} & "
                    f"{rate(s['pa'])} & {rate(s['pb'])} & {tex_signed(dp.mean())} [{tex_signed(ci_p[0])}, "
                    f"{tex_signed(ci_p[1])}] & {pvalue(pp)} \\\\")
        print(rows[-1])
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, args.name), "w") as fh:
        fh.write("\n".join(rows) + "\n")


if __name__ == "__main__":
    main()
