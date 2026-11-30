"""Realism track under two Cosmos transfer settings: the paired difference in progress between transfers and renders
on the same episodes, with the default setting of ``logs/bench_realism`` (8 steps, no guidance) and with 12 guided
steps (``logs/bench_realism_base``), for the models run with both.

Writes ``transfer_rows.tex`` (rows: model, setup, render progress, then success, progress and the paired difference for
each setting) to ``--out``.

Usage:
    python scripts/bench/transfer_settings.py --fast logs/bench_realism --guided logs/bench_realism_base \\
        --out logs/bench_realism/report
"""

import argparse
import glob
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from report import paired, progress_of, tex_signed  # noqa: E402

from g1_patrol.bench.protocol import DISPLAY_NAMES  # noqa: E402


def episodes(run):
    return [json.loads(line) for line in open(os.path.join(run, "episodes.jsonl")) if line.strip()]


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--fast", default="logs/bench_realism")
    parser.add_argument("--guided", default="logs/bench_realism_base")
    parser.add_argument("--out", default="logs/bench_realism/report")
    args = parser.parse_args()
    rows = []
    for guided in sorted(glob.glob(os.path.join(args.guided, "*", "*-cosmos-s*"))):
        if not os.path.exists(os.path.join(guided, "metrics.json")):
            continue
        model, run = guided.split(os.sep)[-2:]
        fast = os.path.join(args.fast, model, run)
        render = os.path.join(args.fast, model, run.replace("-cosmos-", "-render-"))
        if not all(os.path.exists(os.path.join(r, "metrics.json")) for r in (fast, render)):
            continue
        r = episodes(render)
        cols = [f"{sum(progress_of(e) for e in r) / len(r):.2f}"]
        for arm in (guided, fast):
            e = episodes(arm)
            d = paired(r, e)
            cols += [f"{100 * sum(x['outcome'] == 'goal_reached' for x in e) / len(e):.0f}",
                     f"{sum(progress_of(x) for x in e) / len(e):.2f}",
                     f"{tex_signed(d['progress_diff'], 2, 1.0)} [{tex_signed(d['progress_diff_ci'][0], 2, 1.0)}, "
                     f"{tex_signed(d['progress_diff_ci'][1], 2, 1.0)}]"]
        rows.append(f"{DISPLAY_NAMES.get(model, model)} & {run.split('-')[0]} & " + " & ".join(cols) + " \\\\")
        print(rows[-1])
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "transfer_rows.tex"), "w") as fh:
        fh.write("\n".join(rows) + "\n")


if __name__ == "__main__":
    main()
