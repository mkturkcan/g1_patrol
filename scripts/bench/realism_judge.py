"""How photographic do the streamed transfers look? A vision-language judge (an OpenAI-compatible server, greedy
decoding, the answer constrained to "photo" or "render") is shown, one at a time, the render and the streamed transfer
that the model received at the same decisions (the transfer runs' ``robot_<i>.mp4``: render beside the model's view,
an info bar below), and asked whether the image is a photograph or a computer rendering. Reports the share judged a
photograph per kind, with Wilson intervals, and an exact McNemar test on the pairs.

Usage:
    python scripts/bench/realism_judge.py --runs logs/bench_realism_cl/*transfer*/* --per_video 25 \\
        --judge http://127.0.0.1:8003/v1 --judge_name vlm27 --out logs/bench_realism_cl/judge.json
"""

import argparse
import base64
import glob
import io
import json
import os
import sys
from math import comb

import numpy as np
import requests
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from facing_check import wilson  # noqa: E402

QUESTION = ("Is this image a photograph taken with a real camera, or a computer-generated rendering? "
            "Answer photo or render.")


def ask(server, name, image):
    buf = io.BytesIO()
    Image.fromarray(image).save(buf, format="JPEG", quality=92)
    url = "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()
    body = {"model": name, "temperature": 0.0, "max_tokens": 4, "structured_outputs": {"choice": ["photo", "render"]},
            "messages": [{"role": "user", "content": [{"type": "text", "text": QUESTION},
                                                      {"type": "image_url", "image_url": {"url": url}}]}],
            "chat_template_kwargs": {"enable_thinking": False}}
    r = requests.post(f"{server}/chat/completions", json=body, timeout=600)
    r.raise_for_status()
    return r.json()["choices"][0]["message"]["content"].strip()


def main():
    import imageio.v2 as iio

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs", nargs="+", required=True, help="Transfer run directories (with metrics.json).")
    parser.add_argument("--per_video", type=int, default=25)
    parser.add_argument("--judge", default="http://127.0.0.1:8003/v1")
    parser.add_argument("--judge_name", default="vlm27")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    pairs = []
    for run in args.runs:
        if not os.path.exists(os.path.join(run, "metrics.json")):
            continue
        for video in sorted(glob.glob(os.path.join(run, "robot_*.mp4"))):
            frames = [np.asarray(f) for f in iio.get_reader(video)]
            for k in np.linspace(0, len(frames) - 1, args.per_video).round().astype(int):
                frame = frames[k]
                h, half = frame.shape[0] - 22, frame.shape[1] // 2  # (an info bar below; render | model's view)
                render, transfer = frame[:h, :half], frame[:h, half:]
                pairs.append({"video": video, "frame": int(k), "render": ask(args.judge, args.judge_name, render),
                              "transfer": ask(args.judge, args.judge_name, transfer)})
    summary = {"pairs": len(pairs)}
    for kind in ("render", "transfer"):
        k = sum(p[kind] == "photo" for p in pairs)
        lo, hi = wilson(k, len(pairs))
        summary[kind] = {"photo": k, "rate": k / max(len(pairs), 1), "lo": lo, "hi": hi}
    b = sum(p["render"] == "photo" and p["transfer"] != "photo" for p in pairs)
    c = sum(p["render"] != "photo" and p["transfer"] == "photo" for p in pairs)
    n = b + c
    summary["p_mcnemar"] = 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)
    json.dump({"summary": summary, "pairs": pairs}, open(args.out, "w"), indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
