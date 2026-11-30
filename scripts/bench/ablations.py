"""Ablations of Sidestep models: every variant run (``--root``, labels ``"<model> (<variant>)"``) against the same model's
main run on the same episodes (``--base``), with the paired difference in progress.

Writes ``ablations.json`` and ``paper_ablations.tex`` (rows: model, variant, success, pedestrian / structure / roadway
contacts, progress, its paired difference with a 95% bootstrap interval, mean decision latency) to ``--out``.

Usage:
    python scripts/bench/ablations.py --root logs/bench_ablations --base logs/bench --out logs/bench/report
"""

import argparse
import glob
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from report import cell_stats, paired, tex_signed  # noqa: E402

from g1_patrol.bench.protocol import DISPLAY_NAMES, wilson  # noqa: E402


VARIANTS = {"main": "main", "thinking": "reasoning", "no-history": "no history", "temperature-0.3": "$T=0.3$",
            "dodge-rules": "dodge rules", "chunk-0.8s": "0.8\\,s chunks"}


def runs(root):
    """(label, setup, track, seed) -> (episodes, metrics) of every finished run under ``root``."""
    out = {}
    for path in glob.glob(os.path.join(root, "*", "*", "metrics.json")):
        run = os.path.dirname(path)
        m = json.load(open(path))
        eps = [json.loads(line) for line in open(os.path.join(run, "episodes.jsonl")) if line.strip()]
        out[(m["model"], m["setup"], m["track"], m["seed"])] = (eps, m)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", default="logs/bench_ablations")
    parser.add_argument("--base", default="logs/bench")
    parser.add_argument("--out", default="logs/bench/report")
    parser.add_argument("--names", default=None, help="JSON file mapping model labels to display names.")
    args = parser.parse_args()
    names = json.load(open(args.names)) if args.names else DISPLAY_NAMES
    variants, base = runs(args.root), runs(args.base)
    results, rows = {}, []
    for (label, setup, track, seed), (eps, m) in sorted(variants.items()):
        model, variant = label.split(" (", 1)
        variant = variant.rstrip(")")
        ref = base.get((model, setup, track, seed))
        if ref is None:
            print(f"[ablations] no main run of {model} {setup}/{track} seed {seed}; skipped")
            continue
        for tag, (e, mm) in ((("main", ref)), (variant, (eps, m))):
            key = f"{model}|{tag}|{setup}|{track}|s{seed}"
            if key in results:
                continue
            s = cell_stats(e)
            s["mean_latency_s"] = mm["mean_latency_s"]
            s["paired_vs_main"] = None if tag == "main" else paired(ref[0], e)
            results[key] = s
            d = s["paired_vs_main"]
            diff = "--" if d is None else (f"{tex_signed(d['progress_diff'], 2, 1.0)} "
                                           f"[{tex_signed(d['progress_diff_ci'][0], 2, 1.0)}, "
                                           f"{tex_signed(d['progress_diff_ci'][1], 2, 1.0)}]")
            if tag == "main":
                rows.append(f"\\multicolumn{{8}}{{@{{}}l}}{{\\emph{{{names.get(model, model)}}}}} \\\\")
            ci = lambda o: "{\\tiny\\,[%.0f,\\,%.0f]}" % tuple(100 * x for x in wilson(round(s[f"{o}_rate"] * s["episodes"]),
                                                                                       s["episodes"]))
            rows.append(f"\\quad {VARIANTS.get(tag, tag)} & "
                        f"{100 * s['goal_reached_rate']:.0f}" + ci("goal_reached") + " & "
                        f"{100 * s['pedestrian_collision_rate']:.0f}" + ci("pedestrian_collision") + " & "
                        f"{100 * s['obstacle_collision_rate']:.0f} & {100 * s['roadway_rate']:.0f} & "
                        f"{s['progress']:.2f} & {diff} & {s['mean_latency_s']:.1f} \\\\")
            print(f"{model:20s} {tag:18s} {setup}/{track} s{seed}: n {s['episodes']} SR {s['goal_reached_rate']:.2f} "
                  f"ped {s['pedestrian_collision_rate']:.2f} str {s['obstacle_collision_rate']:.2f} "
                  f"road {s['roadway_rate']:.2f} prog {s['progress']:.2f} d_prog {diff} lat {s['mean_latency_s']:.1f} s")
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "ablations.json"), "w") as fh:
        json.dump(results, fh, indent=1)
    with open(os.path.join(args.out, "paper_ablations.tex"), "w") as fh:
        fh.write("\n".join(rows) + "\n")


if __name__ == "__main__":
    main()
