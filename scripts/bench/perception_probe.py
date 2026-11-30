"""Do the models see people, and can they tell from one image where people are going? An offline probe on the views
of plain VLMnav runs made with ``--dump_views`` (each decision's image as the model received it and everyone within
8 m with their velocities). For every view we ask the model, with the same image, (1) where the nearest person within
5 m is (left, ahead, right, or none) and, when someone is within 5 m in view, (2) which way that person walks (toward
the camera, away from it, across, or standing), and score the answers against the simulator's state.

Ground truth: a person is in view when ahead of the robot and within 45 degrees of its heading (the camera's 90 degree
view); left/ahead/right split that view in thirds; "toward" and "away" mean the person's own velocity points within
53 degrees of the line to or from the robot, "across" otherwise, and "standing" below 0.2 m/s.

Usage:
    python scripts/bench/perception_probe.py --run logs/bench_views2/qwen3.5-27b-vlmnav_figplain/sidewalk-goal-s1 \\
        logs/bench_views2/qwen3.5-27b-vlmnav_thinkplain/*-goal-s[0-9] \\
        --server http://127.0.0.1:8003/v1 --served_name vlm27 --out logs/bench_perceive/qwen3.5-27b
"""

import argparse
import base64
import glob
import json
import math
import os
import time
import zlib
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import requests

SYSTEM = "You see an image from the head camera of a humanoid robot walking in a city."
WHERE = ("Where is the nearest person within about 5 m of the robot? Answer with one word: left, ahead, right, or none.",
         ["left", "ahead", "right", "none"])
MOTION = ("Look at the nearest person within about 5 m. Which way is this person walking? Answer with one word: toward "
          "(toward the camera), away (away from the camera), across (from one side to the other), or standing.",
          ["toward", "away", "across", "standing"])


def truth(people):
    """(side of the nearest person within 5 m in view or "none", that person's motion or None)."""
    view = [(math.hypot(f, l), f, l, vf, vl) for f, l, vf, vl in people
            if f > 0.2 and abs(math.degrees(math.atan2(l, f))) <= 45.0 and math.hypot(f, l) < 5.0]
    if not view:
        return "none", None
    d, f, l, vf, vl = min(view)
    bearing = math.degrees(math.atan2(l, f))
    side = "left" if bearing > 15.0 else "right" if bearing < -15.0 else "ahead"
    speed = math.hypot(vf, vl)
    if speed < 0.2:
        return side, "standing"
    toward = -(vf * f + vl * l) / (d * speed)  # (cosine between the person's velocity and the line to the robot)
    return side, "toward" if toward > 0.6 else "away" if toward < -0.6 else "across"


def ask(server, name, image_path, question, seed):
    text, valid = question
    url = "data:image/jpeg;base64," + base64.b64encode(open(image_path, "rb").read()).decode()
    body = {"model": name, "temperature": 0.0, "seed": seed, "max_tokens": 4,
            "messages": [{"role": "system", "content": SYSTEM},
                         {"role": "user", "content": [{"type": "text", "text": text},
                                                      {"type": "image_url", "image_url": {"url": url}}]}],
            "chat_template_kwargs": {"enable_thinking": False}, "structured_outputs": {"choice": valid}}
    t0 = time.time()
    try:
        r = requests.post(f"{server}/chat/completions", json=body, timeout=600)
        r.raise_for_status()
        reply = (r.json()["choices"][0]["message"].get("content") or "").strip().lower()
    except Exception as exc:  # noqa: BLE001 -- recorded as no answer
        return None, time.time() - t0, str(exc)[:200]
    return (reply if reply in valid else None), time.time() - t0, None


def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"), float("nan"))
    p, d = k / n, 1 + z * z / n
    c, h = (p + z * z / (2 * n)) / d, z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (c - h, c + h)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", required=True, nargs="+", help="Run directories made with --dump_views (pooled).")
    parser.add_argument("--server", default="http://127.0.0.1:8003/v1")
    parser.add_argument("--served_name", default="vlm27")
    parser.add_argument("--out", required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--per_run", type=int, default=150, help="Views drawn per run (a fixed random sample).")
    parser.add_argument("--precontact", action="store_true",
                        help="Instead, each robot's last view before its pedestrian contact (the people it walks into).")
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)
    items = []
    for run in args.run:
        tag = os.sep.join(run.rstrip(os.sep).split(os.sep)[-2:])
        paths = sorted(glob.glob(os.path.join(run, "views", "r*_t*.json")))
        rng = np.random.default_rng(zlib.crc32(tag.encode()))
        chosen = rng.permutation(paths)[:args.per_run]
        if args.precontact:  # (the last view before each pedestrian contact)
            ends = {e["env"]: e["time"] for e in map(json.loads, open(os.path.join(run, "episodes.jsonl")))
                    if e["outcome"] == "pedestrian_collision"}
            last = {}
            for path in paths:
                stem = os.path.basename(path)[:-5]
                env, t = int(stem[1:stem.index("_t")]), float(stem[stem.index("_t") + 2:])
                if env in ends and t < ends[env] and t > last.get(env, (-1.0, ""))[0]:
                    last[env] = (t, path)
            chosen = [p_ for _, p_ in sorted(last.values())]
        for path in chosen:
            j = json.load(open(path))
            if j.get("people") is None:
                continue
            side, motion = truth(j["people"])
            items.append({"run": tag, "stem": os.path.basename(path)[:-5], "image": path[:-5] + ".jpg", "side": side,
                          "motion": motion})
    print(len(items), "views", sum(it["motion"] is not None for it in items), "with a person within 5 m", flush=True)

    def run_one(job):
        item, key, question = job
        seed = zlib.crc32(f"{item['run']}|{item['stem']}|{key}".encode()) % 2**31
        return ask(args.server, args.served_name, item["image"], question, seed)

    jobs = [(it, "where", WHERE) for it in items] + [(it, "motion", MOTION) for it in items if it["motion"]]
    with ThreadPoolExecutor(args.workers) as pool:
        for (item, key, _), (answer, sec, err) in zip(jobs, pool.map(run_one, jobs)):
            item[f"{key}_answer"], item[f"{key}_s"], item[f"{key}_error"] = answer, round(sec, 2), err
    json.dump(items, open(os.path.join(args.out, "probe.json"), "w"), indent=1)

    summary = {"views": len(items), "runs": len(args.run), "server": args.served_name}
    for key, gt_key, labels in (("where", "side", WHERE[1]), ("motion", "motion", MOTION[1])):
        sel = [it for it in items if it[gt_key] is not None]
        ok = np.array([it.get(f"{key}_answer") == it[gt_key] for it in sel])
        lo, hi = wilson(int(ok.sum()), len(ok))
        counts = {g: sum(it[gt_key] == g for it in sel) for g in labels}
        confusion = {g: {a: sum(it[gt_key] == g and it.get(f"{key}_answer") == a for it in sel) for a in labels}
                     for g in labels}
        summary[key] = {"n": len(sel), "accuracy": float(ok.mean()) if len(ok) else None, "lo": lo, "hi": hi,
                        "majority": max(counts.values()) / max(len(sel), 1), "uniform": 1.0 / len(labels),
                        "truth_counts": counts, "confusion": confusion,
                        "no_answer": float(np.mean([it.get(f"{key}_answer") is None for it in sel])) if sel else None}
        # per class recall (balanced accuracy, against 1/len(labels) for a model that ignores the image)
        rec = [confusion[g][g] / counts[g] for g in labels if counts[g]]
        summary[key]["balanced_accuracy"] = float(np.mean(rec)) if rec else None
    # where, given someone within 5 m in view: is the person found at all (any side), and on the right side?
    seen = [it for it in items if it["side"] != "none"]
    if seen:
        found = np.array([it.get("where_answer") not in (None, "none") for it in seen])
        summary["where"]["found"] = float(found.mean())
        summary["where"]["found_lo"], summary["where"]["found_hi"] = wilson(int(found.sum()), len(found))
    json.dump(summary, open(os.path.join(args.out, "summary.json"), "w"), indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
