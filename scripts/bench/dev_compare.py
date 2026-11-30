"""Development rounds: each condition of a model against the same model's baseline condition on the same episodes
(labels ``<model>_<condition>`` under ``--root``). Prints the success rate and the rates of the chosen failure outcomes
with 95% Wilson intervals, pedestrian contacts per 10 m, and the paired differences (95% bootstrap intervals) with the
exact McNemar test, Holm-adjusted over each model's conditions.

With ``--pairs A:B ...`` (labels), instead compares B against A on their shared episodes in each setup, Holm-adjusted
over the pairs (e.g. a model against the rule picker with the same arrows).

Usage:
    python scripts/bench/dev_compare.py --root logs/bench_dev [--base base] [--outcomes pedestrian_collision roadway]
    python scripts/bench/dev_compare.py --root logs/bench_dev --pairs vlmnav-rule_motion-fast:gemma-4-31b-vlmnav_stack-safe
"""

import argparse
import os
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from report import bootstrap, holm, load, mcnemar, ped_per10m  # noqa: E402

SHORT = {"goal_reached": "SR", "pedestrian_collision": "ped", "obstacle_collision": "struct", "roadway": "road",
         "fall": "fall", "time_out": "tout"}


def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p, d = k / n, 1 + z * z / n
    c, h = (p + z * z / (2 * n)) / d, z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (c - h, c + h)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", default="logs/bench_dev")
    parser.add_argument("--base", default="base", help="The baseline condition's name.")
    parser.add_argument("--outcomes", nargs="+", default=["pedestrian_collision"],
                        help="Failure outcomes reported besides success (protocol.OUTCOMES names).")
    parser.add_argument("--only", default=None, help="Only the model-cells whose setup is this (sidewalk, crossing).")
    parser.add_argument("--pairs", nargs="+", default=None, help="Label pairs A:B: B compared against A.")
    args = parser.parse_args()
    metrics = ["goal_reached", *args.outcomes]
    cells = load(args.root)  # (label, setup, track, frames) -> episodes
    if args.pairs:
        compare_pairs(cells, args.pairs, metrics, args.only)
        return
    groups = defaultdict(dict)  # (model, setup, track) -> condition -> episodes
    for (label, setup, track, frames), eps in cells.items():
        model, _, cond = label.rpartition("_")
        groups[(model, setup, track)][cond] = eps
    for (model, setup, track), conds in sorted(groups.items()):
        if args.only and setup != args.only:
            continue
        print(f"\n== {model} | {setup} {track}")
        base = conds.get(args.base)
        rows, pvals = [], defaultdict(list)
        for cond in sorted(conds, key=lambda c: (c != args.base, c)):
            eps = conds[cond]
            n = len(eps)
            row = f"{cond:26s} n {n:3d}"
            for m in metrics:
                k = sum(e["outcome"] == m for e in eps)
                lo, hi = wilson(k, n)
                row += f"  {SHORT[m]} {100 * k / n:3.0f} [{100 * lo:.0f}, {100 * hi:.0f}]"
            r10, r10_ci = ped_per10m(eps)
            row += f"  ped/10m {r10:.2f} [{r10_ci[0]:.2f}, {r10_ci[1]:.2f}]"
            diffs = []
            if base is not None and cond != args.base:
                ia = {(e["seed"], e["env"]): e for e in base}
                ib = {(e["seed"], e["env"]): e for e in eps}
                keys = sorted(set(ia) & set(ib))
                for m in metrics:
                    a = np.array([ia[q]["outcome"] == m for q in keys])
                    b = np.array([ib[q]["outcome"] == m for q in keys])
                    d = b.astype(float) - a
                    lo, hi = bootstrap(d)
                    pvals[m].append(mcnemar(a, b))
                    diffs.append(f"d{SHORT[m]} {100 * d.mean():+3.0f} [{100 * lo:+.0f}, {100 * hi:+.0f}]")
            rows.append((row, diffs))
        adj = {m: holm(p) for m, p in pvals.items()}
        j = 0
        for row, diffs in rows:
            print(row)
            if diffs:
                print(" " * 34 + "  ".join(f"{d} p {adj[m][j]:.3f}" for d, m in zip(diffs, metrics)))
                j += 1


def rates(eps, metrics):
    n = len(eps)
    out = ""
    for m in metrics:
        k = sum(e["outcome"] == m for e in eps)
        lo, hi = wilson(k, n)
        out += f"  {SHORT[m]} {100 * k / n:3.0f} [{100 * lo:.0f}, {100 * hi:.0f}]"
    return out


def compare_pairs(cells, pairs, metrics, only=None):
    by = defaultdict(dict)  # setup -> label -> episodes (goal track)
    for (label, setup, track, frames), eps in cells.items():
        by[(setup, track)][label] = eps
    for (setup, track), labels in sorted(by.items()):
        if only and setup != only:
            continue
        rows, pvals = [], defaultdict(list)
        for pair in pairs:
            a_label, b_label = pair.split(":")
            if a_label not in labels or b_label not in labels:
                continue
            ia = {(e["seed"], e["env"]): e for e in labels[a_label]}
            ib = {(e["seed"], e["env"]): e for e in labels[b_label]}
            keys = sorted(set(ia) & set(ib))
            diffs = []
            for m in metrics:
                a = np.array([ia[q]["outcome"] == m for q in keys])
                b = np.array([ib[q]["outcome"] == m for q in keys])
                d = b.astype(float) - a
                lo, hi = bootstrap(d)
                pvals[m].append(mcnemar(a, b))
                diffs.append(f"d{SHORT[m]} {100 * d.mean():+3.0f} [{100 * lo:+.0f}, {100 * hi:+.0f}]")
            rows.append((a_label, b_label, len(keys), rates([ia[q] for q in keys], metrics),
                         rates([ib[q] for q in keys], metrics), diffs))
        if not rows:
            continue
        print(f"\n== {setup} {track}")
        adj = {m: holm(p) for m, p in pvals.items()}
        for j, (a_label, b_label, n, ra, rb, diffs) in enumerate(rows):
            print(f"{b_label} vs {a_label} (n {n})\n  A{ra}\n  B{rb}\n  " +
                  "  ".join(f"{d} p {adj[m][j]:.3f}" for d, m in zip(diffs, metrics)))


if __name__ == "__main__":
    main()
