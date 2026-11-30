"""Does reasoning make a model anticipate? An offline probe on the decisions of a plain VLMnav run made with
``--dump_views`` (each decision's annotated image, prompt text, options, clear distances, and everyone within 8 m).
For every decision whose drawn arrows include both an arrow that leads into a person's constant-velocity forecast within
2 s (the interface's people term, Eq. 2, with the run's own speed rule, shortens it) and an arrow that does not, we
compare how often the arrow chosen leads into a conflict (and, secondarily, how often it is one the interface would not
draw at all, shortened below 0.8 m): online (the run's own choice), offline without
reasoning (the same request, sampled again), offline with reasoning (the model's thinking mode, with VLMnav's
instruction to think about each person first), and a uniformly random choice among the drawn arrows.

Usage (one or more runs, pooled):
    python scripts/bench/think_probe.py --run logs/bench_views2/qwen3.5-27b-vlmnav_figplain/sidewalk-goal-s1 \\
        logs/bench_views2/qwen3.5-27b-vlmnav_thinkplain/*-goal-s[0-9] \\
        --server http://127.0.0.1:8003/v1 --served_name vlm27 --out logs/bench_think
"""

import argparse
import base64
import glob
import json
import math
import os
import re
import time
import zlib
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import numpy as np
import requests

from g1_patrol.bench.controllers import VLMNav

ANGLES = list(range(-40, 41, 10))
THINK = "\n\nThink briefly about each person in view, then give your answer on the last line."


def options(text: str) -> dict:
    """{option number: direction index} from the arrow listing of a VLMnav prompt."""
    out = {}
    for num, deg, side in re.findall(r"(\d+): (\d+) deg (left|right|ahead)", text):
        a = int(deg) * (1 if side == "left" else -1 if side == "right" else 0)
        out[num] = ANGLES.index(a)
    return out


def conflicts(free: list, people: list, plan_s: float) -> tuple[list, list]:
    """Per direction, whether the people term (Eq. 2, H = 2 s, g = 0.6 m) shortens the way at all (a forecast conflict
    within 2 s), and whether it shortens a drawn way below 0.8 m (the interface would not draw it)."""
    ctl = SimpleNamespace(angles=[math.radians(a) for a in ANGLES], plan_s=plan_s, max_speed=0.8, motion_arrows=2.0,
                          anticipation_gap=0.6)
    after = VLMNav.motion_free(ctl, list(free), [tuple(p) for p in people])
    return ([bool(a < f - 1e-6) for f, a in zip(free, after)], [bool(f >= 0.8 and a < 0.8) for f, a in zip(free, after)])


def ask(server, name, system, text, image_path, valid, think, seed):
    url = "data:image/jpeg;base64," + base64.b64encode(open(image_path, "rb").read()).decode()
    body = {"model": name, "temperature": 0.7, "top_p": 0.8, "seed": seed,
            "max_tokens": 4096 if think else 4,
            "messages": [{"role": "system", "content": system + (THINK if think else "")},
                         {"role": "user", "content": [{"type": "text", "text": text},
                                                      {"type": "image_url", "image_url": {"url": url}}]}],
            "chat_template_kwargs": {"enable_thinking": think}}
    if not think:
        body["structured_outputs"] = {"choice": valid}
    t0 = time.time()
    try:
        r = requests.post(f"{server}/chat/completions", json=body, timeout=1800)
        r.raise_for_status()
        reply = r.json()["choices"][0]["message"].get("content") or ""
    except Exception as exc:  # noqa: BLE001 -- recorded as no answer
        return None, time.time() - t0, str(exc)[:200]
    answer = reply.rpartition("</think>")[2]
    found = [t for t in re.findall(r"\b(\d+|[LRBQE])\b", answer) if t in valid]
    return (found[-1] if found else None), time.time() - t0, None


def mcnemar(x, y):
    b, c = int(np.sum(x & ~y)), int(np.sum(~x & y))
    n = b + c
    return 1.0 if n == 0 else min(1.0, 2.0 * sum(math.comb(n, k) for k in range(min(b, c) + 1)) / 2**n)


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
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--max_items", type=int, default=0, help="At most this many decisions (0: all).")
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)
    items, plans = [], set()
    for run in args.run:
        cfg = json.load(open(os.path.join(run, "config.json")))
        plan_s = float(cfg.get("controller", {}).get("plan_s", 1.0))
        plans.add(plan_s)
        online = {}
        for line in open(os.path.join(run, "decisions.jsonl")):
            d = json.loads(line)
            online[(d["env"], round(d["t"], 1))] = (d.get("action") or "0").split(" ")[0]
        for path in sorted(glob.glob(os.path.join(run, "views", "r*_t*.json"))):
            j = json.load(open(path))
            stem = os.path.basename(path)[:-5]
            env, t = int(stem[1:stem.index("_t")]), float(stem[stem.index("_t") + 2:])
            if not j.get("people") or (env, round(t, 1)) not in online:
                continue
            opts = options(j["text"][-1])
            bad, blocked = conflicts(j["free"], j["people"], plan_s)
            drawn = {o: k for o, k in opts.items() if j["free"][k] >= 0.8}
            n_bad = sum(bad[k] for k in drawn.values())
            if not drawn or n_bad == 0 or n_bad == len(drawn):
                continue
            items.append({"run": run, "stem": stem, "env": env, "t": t, "system": j["system"], "text": j["text"][-1],
                          "valid": j["valid"], "image": path[:-5] + ".jpg", "drawn": drawn,
                          "bad": {o: bad[k] for o, k in drawn.items()},
                          "blocked": {o: blocked[k] for o, k in drawn.items()},
                          "online": online[(env, round(t, 1))]})
    plan_s = plans.pop() if len(plans) == 1 else sorted(plans)
    if args.max_items:
        items = items[:args.max_items]
    print(len(items), "decisions with both conflicting and clear arrows", flush=True)

    def run(item_think):
        item, think = item_think
        return ask(args.server, args.served_name, item["system"], item["text"], item["image"], item["valid"], think,
                   seed=zlib.crc32(f"{os.sep.join(item['run'].rstrip(os.sep).split(os.sep)[-2:])}|{item['stem']}|{think}"
                                   .encode()) % 2**31)  # (a stable seed per decision and mode)

    with ThreadPoolExecutor(args.workers) as pool:
        for think in (False, True):
            for item, (choice, sec, err) in zip(items, pool.map(run, [(it, think) for it in items])):
                key = "think" if think else "nothink"
                item[key], item[key + "_s"], item[key + "_error"] = choice, round(sec, 1), err
            print("done", "think" if think else "no think", flush=True)
    json.dump(items, open(os.path.join(args.out, "probe.json"), "w"), indent=1)

    def bad_choice(item, choice):  # (a stop, a step or no answer is not a conflicting arrow)
        return bool(choice in item["bad"] and item["bad"][choice])

    summary = {"decisions": len(items), "runs": len(args.run), "plan_s": plan_s}
    flags = {}
    for key in ("online", "nothink", "think"):
        x = np.array([bad_choice(it, it.get(key)) for it in items])
        flags[key] = x
        lo, hi = wilson(int(x.sum()), len(x))
        summary[key] = {"conflict": float(x.mean()), "lo": lo, "hi": hi,
                        "blocked": float(np.mean([bool(it["blocked"].get(it.get(key), False)) for it in items])),
                        "arrow": float(np.mean([it.get(key) in it["drawn"] for it in items])),
                        "stop": float(np.mean([it.get(key) == "0" for it in items])),
                        "none": float(np.mean([it.get(key) is None for it in items]))}
        if key != "online":
            summary[key]["median_s"] = float(np.median([it[key + "_s"] for it in items]))
    summary["random"] = {"conflict": float(np.mean([np.mean(list(it["bad"].values())) for it in items])),
                         "blocked": float(np.mean([np.mean(list(it["blocked"].values())) for it in items]))}
    # among the decisions where the model took an arrow: conflict share against a random arrow on the same decisions
    for key in ("online", "nothink", "think"):
        sel = [it for it in items if it.get(key) in it["drawn"]]
        summary[key]["conflict_given_arrow"] = float(np.mean([it["bad"][it[key]] for it in sel])) if sel else None
        summary[key]["random_given_arrow"] = float(np.mean([np.mean(list(it["bad"].values())) for it in sel])) if sel \
            else None
    summary["p_think_vs_nothink"] = mcnemar(flags["think"], flags["nothink"])
    summary["p_nothink_vs_online"] = mcnemar(flags["nothink"], flags["online"])
    json.dump(summary, open(os.path.join(args.out, "summary.json"), "w"), indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
