"""Who is involved in Sidestep's pedestrian contacts: per model and setup (tracks pooled), the share of contacts in which
the pedestrian had noticed the robot, the robot closed the gap faster than the pedestrian, the robot was standing
(under 0.1 m/s), and the pedestrian was within the head camera's horizontal field of view (|bearing| <= 45 deg, no
occlusion) when the robot last decided before the contact, each with a 95% Wilson interval. Reads the runs whose
episodes carry ``contact`` records (:class:`g1_patrol.bench.tracker.EpisodeTracker`).

Writes ``contacts_rows.tex`` (rows: model, setup, contacts, then the shares attentive, robot closed the gap and in
view) and ``contacts.json`` (also the share standing) to ``--out``.

Usage:
    python scripts/bench/contacts.py --roots logs/bench_contacts logs/bench --out logs/bench/report
"""

import argparse
import bisect
import glob
import json
import math
import os
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from report import MAX_FAILURES, failures, sort_key  # noqa: E402

from g1_patrol.bench.protocol import DISPLAY_NAMES, wilson  # noqa: E402

HALF_FOV = 45.0
"""Half the head camera's horizontal field of view (deg)."""
STEP_S = 0.1


def decision_times(run, cfg) -> dict | float:
    """Per robot, the sorted times at which it was asked (run.py); for a policy (run_policy.py), the interval between its
    decisions."""
    if "checkpoint" in cfg:
        return float(cfg.get("hold_s") or STEP_S)
    times = defaultdict(list)
    for line in open(os.path.join(run, "decisions.jsonl")):
        d = json.loads(line)
        times[d["env"]].append(d["t"])
    return {k: sorted(v) for k, v in times.items()}


def last_decision_lag(e, times, t0: float) -> float:
    """Time (s) from the robot's last decision before the contact to the contact."""
    if isinstance(times, float):  # a policy deciding every ``times`` seconds from the start of the episodes
        return max(STEP_S, round(((e["time"] - t0) % times) / STEP_S) * STEP_S or times)
    ts = times.get(e["env"], [])
    k = bisect.bisect_right(ts, e["time"] - 1e-6)
    return e["time"] - ts[k - 1] if k else e["time"] - t0


def position(track: list, lag: float):
    """The pedestrian's (bearing, distance) ``lag`` seconds before the contact (its track entry nearest that time), or
    None if it was not on the tile then."""
    if not track:
        return None
    entry = min(track, key=lambda r: abs(r[0] - lag))
    return (entry[1], entry[2]) if abs(entry[0] - lag) <= 0.15 else None


def in_view(track: list, lag: float) -> bool:
    """Whether the pedestrian was within the field of view ``lag`` seconds before the contact (a pedestrian not yet on
    the tile was not in view)."""
    p = position(track, lag)
    return p is not None and abs(p[0]) <= HALF_FOV


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--roots", nargs="+", default=["logs/bench_contacts", "logs/bench"])
    parser.add_argument("--out", default="logs/bench/report")
    parser.add_argument("--body_models", nargs="*", default=None,
                        help="Models of the paper's body table (contacts_rows.tex); every model goes to contacts_all_rows.tex.")
    args = parser.parse_args()
    groups = defaultdict(list)  # (model, setup) -> contact records with the lag of the last decision
    seen = set()
    for root in args.roots:
        for cfg_path in sorted(glob.glob(os.path.join(root, "*", "*", "config.json"))):
            run = os.path.dirname(cfg_path)
            if not os.path.exists(os.path.join(run, "metrics.json")):
                continue
            cfg = json.load(open(cfg_path))
            if cfg.get("all_aware") or cfg.get("cosmos"):
                continue
            if os.path.exists(os.path.join(run, "decisions.jsonl")) and "checkpoint" not in cfg \
                    and failures(run) > MAX_FAILURES:
                continue
            key = (cfg["model"], cfg["setup"], cfg["track"], cfg["seed"])
            if key in seen:  # (a model's runs from the first root that has them)
                continue
            eps = [json.loads(line) for line in open(os.path.join(run, "episodes.jsonl")) if line.strip()]
            hits = [e for e in eps if e["outcome"] == "pedestrian_collision"]
            if not hits or "contact" not in hits[0]:
                continue
            seen.add(key)
            times = decision_times(run, cfg)
            t0 = 1.0  # (the warm-up: 10 steps of 0.1 s)
            for e in hits:
                c = e["contact"]
                lag = last_decision_lag(e, times, t0)
                groups[(cfg["model"], cfg["setup"])].append({
                    "aware": c["aware"], "robot_closed": c["robot_approach"] > c["ped_approach"],
                    "standing": c["robot_speed"] < 0.1, "in_view": in_view(c["track"], lag),
                    "in_view_1s": in_view(c["track"], 1.0), "lag": lag, "at_decision": position(c["track"], lag)})
    rows, body, out = [], [], {}
    for (model, setup), recs in sorted(groups.items(), key=lambda kv: (sort_key(kv[0][0]), kv[0][1])):
        n = len(recs)
        cols, stats = [], {"contacts": n}
        for k in ("aware", "robot_closed", "in_view"):
            x = sum(r[k] for r in recs)
            lo, hi = wilson(x, n)
            stats[k] = [x / n, lo, hi]
            cols.append(f"{100 * x / n:.0f} [{100 * lo:.0f}, {100 * hi:.0f}]")
        stats["standing"] = sum(r["standing"] for r in recs) / n
        stats["in_view_1s"] = sum(r["in_view_1s"] for r in recs) / n
        stats["median_lag_s"] = sorted(r["lag"] for r in recs)[n // 2]
        stats["points"] = [[round(r["at_decision"][1] * math.cos(math.radians(r["at_decision"][0])), 2),
                            round(r["at_decision"][1] * math.sin(math.radians(r["at_decision"][0])), 2),
                            int(r["aware"]), int(r["robot_closed"])] for r in recs if r["at_decision"] is not None]
        out[f"{model}|{setup}"] = stats
        rows.append(f"{DISPLAY_NAMES.get(model, model)} & {setup[0].upper()} & {n} & " + " & ".join(cols) + " \\\\")
        if args.body_models is None or model in args.body_models:
            body.append(rows[-1])
        print(rows[-1], f"(median lag {stats['median_lag_s']:.1f} s)")
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "contacts_rows.tex"), "w") as fh:
        fh.write("\n".join(body) + "\n")
    with open(os.path.join(args.out, "contacts_all_rows.tex"), "w") as fh:
        fh.write("\n".join(rows) + "\n")
    with open(os.path.join(args.out, "contacts.json"), "w") as fh:
        json.dump(out, fh, indent=1)


if __name__ == "__main__":
    main()
