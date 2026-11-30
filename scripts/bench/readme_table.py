"""The repository README's Sidestep table from ``report.py``'s ``results.json``: success rate per model and track,
Sidewalk / Crossing, with 95% Wilson intervals (rendered frames).

Usage:
    python scripts/bench/readme_table.py --results logs/bench/report/results.json
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from g1_patrol.bench.protocol import DISPLAY_NAMES  # noqa: E402

ORDER = ["rl_teacher", "goal_seeker", "forward", "idle", "vlmnav_rule", "gamescaling-9b-s3", "egoactor-8b",
         "internvla-n1-s2", "internvla-n1-dual", "lightnav-0", "citywalker", "qwen3.5-9b", "qwen3.5-27b", "qwen3.5-122b",
         "qwen3.8-27b", "qwen3.8-flash", "gemma-4-31b", "mimo-embodied-7b", "qwen3.5-9b-vlmnav", "qwen3.5-27b-vlmnav",
         "qwen3.5-122b-vlmnav", "qwen3.8-27b-vlmnav", "qwen3.8-flash-vlmnav", "gemma-4-31b-vlmnav",
         "mimo-embodied-7b-vlmnav", "unifolm-er-1-vlmnav", "embodied-r1.5-vlmnav", "hy-embodied-vlmnav"]


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--results", default="logs/bench/report/results.json")
    args = parser.parse_args()
    stats = json.load(open(args.results))
    models = {k.split("|")[0] for k in stats}
    print("| Model | Language | Marker | Goal |")
    print("|---|---|---|---|")
    for model in sorted(models, key=lambda m: (ORDER.index(m) if m in ORDER else len(ORDER), m)):
        cols = []
        for track in ("language", "marker", "goal"):
            cells = []
            for setup in ("sidewalk", "crossing"):
                m = stats.get(f"{model}|{setup}|{track}|render")
                if m is None:
                    break
                lo, hi = m["goal_reached_ci"]
                cells.append(f"{100 * m['goal_reached_rate']:.0f} [{100 * lo:.0f}, {100 * hi:.0f}]")
            cols.append(" / ".join(cells) if len(cells) == 2 else "")
        print(f"| {DISPLAY_NAMES.get(model, model)} | " + " | ".join(cols) + " |")


if __name__ == "__main__":
    main()
