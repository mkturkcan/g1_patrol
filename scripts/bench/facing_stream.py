"""Which control keeps which way people face? For the closed-loop realism track's choice of control: at each moment
(``film.py --camera head``: the robot's head views before one of its decisions, replayed exactly), people are found in
the render and judged as in ``facing_check.py`` (COCO person detector; a vision-language judge says whether each person
faces the camera or away). Cosmos3-Nano-Sim-Transfer (the streaming server, ``omni_ext/sim_transfer_stream.py``)
transfers the last 8 s of the view at 12.5 frames per second under each control, as one causal pass: the output a
streaming session would give at that moment for the same controls, had it started 8 s before. People in the last
generated frame are matched to the render's by box overlap and judged again.

Controls (``stream_transfer.py``): depth as inverse depth over a fixed range (near bright, as Cosmos' depth controls);
edge and blur made from the render by the model's reference transforms.

Writes every judged person (``facing.json``) and, per control, how often the transfer keeps the render's answer, overall
and for people facing the camera in the render, with Wilson intervals, and exact McNemar tests between controls on the
same people with intervals that resample whole episodes (``summary.json``).

Usage:
    python scripts/bench/facing_stream.py --views logs/bench_realism_v2/heads --out logs/bench_realism_v2/facing \\
        --transfer http://127.0.0.1:8110 http://127.0.0.1:8111 --judge http://127.0.0.1:8003/v1 --judge_name vlm27
"""

import argparse
import glob
import json
import os
import queue
import sys
import tempfile
import threading
import zlib
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from facing_check import detect, iou, judge, wilson  # noqa: E402
from stream_transfer import SIZE, Session, depth_control, rgb_control  # noqa: E402

FPS = 12.5  # (every second frame of the 25 fps head views)
SECONDS = 8.0


def mcnemar_exact(b, c):
    from math import comb

    n = b + c
    return 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


def main():
    import torch
    from torchvision.models.detection import FasterRCNN_ResNet50_FPN_V2_Weights, fasterrcnn_resnet50_fpn_v2

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--views", required=True, help="Directory of film.py --camera head outputs (one per run).")
    parser.add_argument("--out", required=True)
    parser.add_argument("--transfer", nargs="+", default=["http://127.0.0.1:8110"])
    parser.add_argument("--judge", default="http://127.0.0.1:8003/v1")
    parser.add_argument("--judge_name", default="vlm27")
    parser.add_argument("--prompt", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "cosmos_prompts",
                                                         "street.json"))
    parser.add_argument("--controls", nargs="+", default=["depth", "edge", "blur"])
    parser.add_argument("--min_height", type=int, default=80, help="Smallest person (px, 832x480) judged.")
    parser.add_argument("--depth_near", type=float, default=0.3,
                        help="Depth control: the distance (m) at and below which inverse depth is brightest.")
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)
    prompt = json.dumps(json.load(open(args.prompt)))
    model = fasterrcnn_resnet50_fpn_v2(weights=FasterRCNN_ResNet50_FPN_V2_Weights.DEFAULT).eval().cuda()
    lock = threading.Lock()  # (the detector, from the worker threads)
    tmp = tempfile.mkdtemp(prefix="facing_stream_")
    servers = queue.Queue()
    for s in args.transfer:
        servers.put(s)
    records_path = os.path.join(args.out, "facing.json")
    records = json.load(open(records_path)) if os.path.exists(records_path) else []  # (resumable)
    done = {(r["moment"], r["control"]) for r in records}

    def transfer(job):
        mid, ctrl, frames, seed, people, ref = job
        server = servers.get()
        try:
            session = Session(server, prompt, ctrl, seed, FPS, tmp, nominal_frames=len(frames))
            out = session.full_clip(frames)[-1]
        except Exception as exc:  # noqa: BLE001 -- a failed transfer is reported and left out
            print(mid, ctrl, "transfer failed:", str(exc)[:200], flush=True)
            return []
        finally:
            servers.put(server)
        with lock:
            found = detect(model, out, torch, args.min_height * 0.6)
        rows = []
        for j, (b, label) in enumerate(zip(people, ref)):
            match = max(found, key=lambda f: iou(b, f), default=None)
            rec = {"moment": mid, "person": j, "control": ctrl, "box": [round(float(v), 1) for v in b], "render": label}
            if match is not None and iou(b, match) > 0.3:
                rec["transfer"] = judge(args.judge, args.judge_name, out, match)
            rows.append(rec)
        Image.fromarray(out).save(os.path.join(args.out, f"{mid}_{ctrl}.jpg"), quality=90)
        return rows

    paths = sorted(glob.glob(os.path.join(args.views, "*", "moment_t*.npz")))
    n = int(round(SECONDS * FPS)) + 1
    print(f"[facing_stream] {len(paths)} moments, {n} frames at {FPS} fps per transfer", flush=True)
    with ThreadPoolExecutor(len(args.transfer)) as pool:
        for path in paths:
            mid = f"{os.path.basename(os.path.dirname(path))}_{os.path.basename(path)[:-4]}"
            d = np.load(path)
            rgb, depth = d["rgb"][::-2][::-1], d["depth"][::-2][::-1]  # (12.5 fps, ending at the decision)
            if len(rgb) < n:
                continue
            rgb, depth = rgb[-n:], depth[-n:]
            render = np.asarray(Image.fromarray(rgb[-1]).resize(SIZE, Image.BILINEAR))
            people = detect(model, render, torch, args.min_height)
            if not people:
                continue
            ref = [judge(args.judge, args.judge_name, render, b) for b in people]
            Image.fromarray(render).save(os.path.join(args.out, f"{mid}_render.jpg"), quality=90)
            seed = zlib.crc32(mid.encode()) % 2**31  # (the same noise seed for every control)
            controls = {"depth": lambda: depth_control(depth, near_m=args.depth_near), "edge": lambda: rgb_control(rgb),
                        "blur": lambda: rgb_control(rgb)}
            jobs = [(mid, c, controls[c](), seed, people, ref) for c in args.controls if (mid, c) not in done]
            for rows in pool.map(transfer, jobs):
                records.extend(rows)
            print(mid, len(people), "people", flush=True)
            json.dump(records, open(records_path, "w"), indent=1)  # (kept up to date)
    json.dump(records, open(records_path, "w"), indent=1)

    summary = {}
    episode = lambda moment: moment.split("_moment_")[0]  # noqa: E731 (robot 0 of one run: one episode)
    rng = np.random.default_rng(0)
    for ctrl in args.controls:
        rs = [r for r in records if r["control"] == ctrl and "transfer" in r]
        for subset, sel in (("all", rs), ("toward", [r for r in rs if r["render"] == "toward"])):
            k = sum(r["transfer"] == r["render"] for r in sel)
            lo, hi = wilson(k, len(sel))
            summary[f"{ctrl}_{subset}"] = {"kept": k, "n": len(sel), "rate": k / max(len(sel), 1), "lo": lo, "hi": hi,
                                           "episodes": len({episode(r["moment"]) for r in sel})}
        summary[f"{ctrl}_unmatched"] = sum(1 for r in records if r["control"] == ctrl and "transfer" not in r)
    for a, b in combinations(args.controls, 2):
        for subset in ("all", "toward"):
            by = {}
            for r in records:
                if r["control"] in (a, b) and "transfer" in r and (subset == "all" or r["render"] == "toward"):
                    by.setdefault((r["moment"], r["person"]), {})[r["control"]] = r["transfer"] == r["render"]
            pairs = [(key, v[a], v[b]) for key, v in by.items() if len(v) == 2]
            eps = sorted({episode(key[0]) for key, _, _ in pairs})
            diffs = []
            for _ in range(2000):  # (episode-level bootstrap of the difference in keep rate, b - a)
                sel = [p for i in rng.choice(len(eps), len(eps)) for p in pairs if episode(p[0][0]) == eps[i]]
                if sel:
                    diffs.append(np.mean([y for _, _, y in sel]) - np.mean([x for _, x, _ in sel]))
            only_a = sum(1 for _, x, y in pairs if x and not y)
            only_b = sum(1 for _, x, y in pairs if y and not x)
            summary[f"paired_{a}_{b}_{subset}"] = {
                "n": len(pairs), "episodes": len(eps), a: sum(x for _, x, _ in pairs), b: sum(y for _, _, y in pairs),
                "p_mcnemar": mcnemar_exact(only_a, only_b),
                "diff": float(np.mean([y for _, _, y in pairs]) - np.mean([x for _, x, _ in pairs])) if pairs else 0.0,
                "diff_lo": float(np.percentile(diffs, 2.5)) if diffs else 0.0,
                "diff_hi": float(np.percentile(diffs, 97.5)) if diffs else 0.0}
    json.dump(summary, open(os.path.join(args.out, "summary.json"), "w"), indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
