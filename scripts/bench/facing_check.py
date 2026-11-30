"""Does realism transfer keep which way people face? For each dumped render clip (``cosmos_frame_server.py
--dump_dir``: 17 renders with depth), Cosmos3-Nano-Sim-Transfer (a vLLM-Omni server) transfers the clip under each
control; a COCO person detector finds the people in the last render and in each transfer's last frame, people are
matched by box overlap, and a vision-language judge (an OpenAI-compatible server, greedy decoding) says for each crop
whether the person faces the camera or away from it. Reports, per control, how often the transfer keeps the render's
answer, with a 95% Wilson interval, overall and for the people facing the camera in the render.

Usage:
    python scripts/bench/facing_check.py --clips logs/bench_realism_sim/clips --out logs/bench_realism_sim/facing \\
        --transfer http://127.0.0.1:8100 --judge http://127.0.0.1:8003/v1 --judge_name vlm27
"""

import argparse
import base64
import glob
import io
import json
import os
import time
import uuid

import numpy as np
import requests
from PIL import Image

SIZE = (832, 480)  # Sim-Transfer's 16:9 bucket at 480p
QUESTION = ("Look at the person in this image. Is the person facing the camera (you see the face or the front of the "
            "body) or facing away from it (you see the back of the head or the back of the body)?")


def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p, d = k / n, 1 + z * z / n
    c, h = (p + z * z / (2 * n)) / d, z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (c - h, c + h)


def controls(rgb, depth_mm):
    import cv2

    dep = np.stack([np.asarray(Image.fromarray(x.astype(np.float32) / 1000.0).resize(SIZE, Image.NEAREST))
                    for x in depth_mm])
    lo, hi = np.percentile(dep, [1, 99])
    dep = np.clip((dep - lo) / max(hi - lo, 1e-3), 0, 1)
    rgb = [np.asarray(Image.fromarray(f).resize(SIZE, Image.BILINEAR)) for f in rgb]
    return {"depth": [np.repeat((255 * x).astype(np.uint8)[..., None], 3, axis=-1) for x in dep],
            "edge": [np.repeat(cv2.Canny(cv2.GaussianBlur(cv2.cvtColor(f, cv2.COLOR_RGB2GRAY), (5, 5), 0), 100,
                                         200)[..., None], 3, axis=-1) for f in rgb],
            "blur": [cv2.GaussianBlur(f, (0, 0), 6) for f in rgb]}


def write_control(frames, tmp):
    import imageio.v2 as iio

    name = os.path.join(tmp, uuid.uuid4().hex + "_ctrl.mp4")
    iio.mimsave(name, frames, fps=5, codec="libx264", quality=9, macro_block_size=8)
    return name


def run_transfer(server, ctrl, path, prompt, seed, tmp):
    import imageio.v2 as iio

    extra = {"session_id": uuid.uuid4().hex, "reset": True, "close_session": True, "resolution": "480",
             "max_prompt_tokens": 4096, "emphasize_control_in_prompt": False, ctrl: {"control_path": path}}
    r = requests.post(f"{server}/v1/videos/sync", data={
        "model": "Cosmos3-Nano-Sim-Transfer", "prompt": prompt, "size": f"{SIZE[0]}x{SIZE[1]}", "num_frames": "17",
        "fps": "5", "seed": str(seed), "extra_params": json.dumps(extra)}, headers={"Accept": "video/mp4"}, timeout=3600)
    r.raise_for_status()
    out = os.path.join(tmp, uuid.uuid4().hex + ".mp4")
    open(out, "wb").write(r.content)
    return np.asarray(iio.mimread(out, memtest=False)[-1])[..., :3]


def detect(model, image, torch, min_h):
    with torch.no_grad():
        o = model([torch.from_numpy(np.ascontiguousarray(image)).cuda().permute(2, 0, 1).float() / 255])[0]
    keep = (o["labels"] == 1) & (o["scores"] > 0.7)
    boxes = o["boxes"][keep].cpu().numpy()
    return [b for b in boxes if b[3] - b[1] >= min_h]


def iou(a, b):
    x0, y0, x1, y1 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x1 - x0) * max(0, y1 - y0)
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter + 1e-9)


def judge(server, name, image, box):
    x0, y0, x1, y1 = box
    pad_x, pad_y = 0.25 * (x1 - x0), 0.1 * (y1 - y0)
    crop = Image.fromarray(image).crop((max(0, x0 - pad_x), max(0, y0 - pad_y), min(image.shape[1], x1 + pad_x),
                                        min(image.shape[0], y1 + pad_y)))
    buf = io.BytesIO()
    crop.save(buf, format="JPEG", quality=92)
    url = "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()
    body = {"model": name, "temperature": 0.0, "max_tokens": 4, "structured_outputs": {"choice": ["toward", "away"]},
            "messages": [{"role": "user", "content": [{"type": "text", "text": QUESTION + " Answer toward or away."},
                                                      {"type": "image_url", "image_url": {"url": url}}]}],
            "chat_template_kwargs": {"enable_thinking": False}}
    r = requests.post(f"{server}/chat/completions", json=body, timeout=600)
    r.raise_for_status()
    return r.json()["choices"][0]["message"]["content"].strip()


def main():
    import tempfile

    import torch
    from torchvision.models.detection import FasterRCNN_ResNet50_FPN_V2_Weights, fasterrcnn_resnet50_fpn_v2

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--clips", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--transfer", default="http://127.0.0.1:8100")
    parser.add_argument("--judge", default="http://127.0.0.1:8003/v1")
    parser.add_argument("--judge_name", default="vlm27")
    parser.add_argument("--prompt", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "cosmos_prompts",
                                                         "street.json"))
    parser.add_argument("--min_height", type=int, default=80, help="Smallest person (px, 832x480) judged.")
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)
    prompt = json.dumps(json.load(open(args.prompt)))
    model = fasterrcnn_resnet50_fpn_v2(weights=FasterRCNN_ResNet50_FPN_V2_Weights.DEFAULT).eval().cuda()
    tmp = tempfile.mkdtemp(prefix="facing_")
    records = []
    for path in sorted(glob.glob(os.path.join(args.clips, "*.npz"))):
        d = np.load(path)
        if len(d["rgb"]) < 17:  # (the transfer needs a control video as long as the clip it generates)
            continue
        rgb, depth = d["rgb"][-17:], d["depth"][-17:]
        render = np.asarray(Image.fromarray(rgb[-1]).resize(SIZE, Image.BILINEAR))
        people = detect(model, render, torch, args.min_height)
        if not people:
            continue
        ref = [judge(args.judge, args.judge_name, render, b) for b in people]
        for ctrl, frames in controls(rgb, depth).items():
            t0 = time.time()
            try:
                out = run_transfer(args.transfer, ctrl, write_control(frames, tmp), prompt, int(d["seed"]), tmp)
            except requests.RequestException as exc:  # (a failed transfer is skipped and reported)
                print(os.path.basename(path), ctrl, "transfer failed:", str(exc)[:120], flush=True)
                continue
            found = detect(model, out, torch, args.min_height * 0.6)
            for b, label in zip(people, ref):
                match = max(found, key=lambda f: iou(b, f), default=None)
                rec = {"clip": os.path.basename(path), "control": ctrl, "box": [round(float(v), 1) for v in b],
                       "render": label, "seconds": round(time.time() - t0, 1)}
                if match is not None and iou(b, match) > 0.3:
                    rec["transfer"] = judge(args.judge, args.judge_name, out, match)
                records.append(rec)
            Image.fromarray(out).save(os.path.join(args.out, f"{os.path.basename(path)[:-4]}_{ctrl}.jpg"), quality=90)
        print(os.path.basename(path), len(people), "people", flush=True)
        json.dump(records, open(os.path.join(args.out, "facing.json"), "w"), indent=1)  # (kept up to date)
    json.dump(records, open(os.path.join(args.out, "facing.json"), "w"), indent=1)
    summary = {}
    for ctrl in ("depth", "edge", "blur"):
        rs = [r for r in records if r["control"] == ctrl and "transfer" in r]
        for subset, sel in (("all", rs), ("toward", [r for r in rs if r["render"] == "toward"])):
            k = sum(r["transfer"] == r["render"] for r in sel)
            lo, hi = wilson(k, len(sel))
            summary[f"{ctrl}_{subset}"] = {"kept": k, "n": len(sel), "rate": k / max(len(sel), 1), "lo": lo, "hi": hi}
        summary[f"{ctrl}_unmatched"] = sum(1 for r in records if r["control"] == ctrl and "transfer" not in r)
    json.dump(summary, open(os.path.join(args.out, "summary.json"), "w"), indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
