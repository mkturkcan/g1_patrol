"""A server that turns robot camera renders into realistic frames with NVIDIA Cosmos 3 Nano, for models that should
see realistic images in the simulation loop (``scripts/bench/run.py --cosmos``).

Cosmos 3 Nano is a video model: transferring single frames gives smeared images, so each request carries a robot's
last ``--frames`` renders and depths (the client keeps them), the server transfers that clip with the renders' Canny
edges and depth as controls (as ``scripts/b2w/camera_transfer.py``), and returns the clip's last frame. Clips from the
start of an episode are padded with their first frame. The client fixes the seed per run and robot, so that the
overlapping clips of a robot look alike from one decision to the next.

Requests are stateless, so the server holds one pipeline per GPU in ``--devices`` and each GPU's worker takes the next
waiting request: every GPU stays busy whichever robots are asking. By default the transfer runs 8 denoising steps
without classifier-free guidance (text or control), which looks like the 12-step guided transfer at 3.5 times less
compute (3.6 s against 12.4 s per 17-frame clip at 368x640 on an RTX PRO 6000).

Runs in the environment with diffusers' Cosmos 3 pipelines (see ``camera_transfer.py``).

Usage:
    python scripts/bench/cosmos_frame_server.py --model <Cosmos3-Nano dir> --port 9100 --devices cuda:0 cuda:1
    POST /clip  body: .npz with rgb [T, H, W, 3] uint8, depth [T, H, W] uint16 (mm), seed (int)
      -> image/png, the transferred last frame (header X-Seconds: time in the pipeline)
"""

import argparse
import io
import json
import os
import queue
import sys
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import torch
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "b2w"))
from camera_transfer import edges, local_index, to_frames  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", required=True)
    parser.add_argument("--prompt", default=os.path.join(HERE, "cosmos_prompts", "street.json"))
    parser.add_argument("--port", type=int, default=9100)
    parser.add_argument("--devices", nargs="+", default=["cuda:0"], help="One pipeline (and worker) per device.")
    parser.add_argument("--frames", type=int, default=17, help="Clip length (4 k + 1).")
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--guidance", type=float, default=1.0, help="Text classifier-free guidance (1: off).")
    parser.add_argument("--control_guidance", type=float, default=1.0, help="Control guidance (1: off).")
    parser.add_argument("--height", type=int, default=368)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--dump_dir", default=None, help="Also save every received clip and its transfer (.npz).")
    args = parser.parse_args()

    from diffusers import ModularPipeline

    negative = json.dumps(json.load(open(os.path.join(args.model, "assets", "negative_prompt.json"))))
    prompt = json.dumps(json.load(open(args.prompt)))
    size = (args.width, args.height)
    jobs = queue.Queue()

    def transfer(pipe, device, rgb, depth_mm, seed):
        rgb = [np.asarray(Image.fromarray(f).resize(size, Image.BILINEAR)) for f in rgb[-args.frames:]]
        depth = [np.asarray(Image.fromarray(d.astype(np.float32) / 1000.0).resize(size, Image.NEAREST))
                 for d in depth_mm[-args.frames:]]
        rgb = [rgb[0]] * (args.frames - len(rgb)) + rgb
        depth = [depth[0]] * (args.frames - len(depth)) + depth
        video, d = np.stack(rgb), np.stack(depth)
        lo, hi = np.percentile(d, [1, 99])
        d = np.clip((d - lo) / max(hi - lo, 1e-3), 0, 1)
        controls = {"edge": edges(video),
                    "depth": [Image.fromarray(np.repeat((255 * x).astype(np.uint8)[..., None], 3, axis=-1)) for x in d]}
        result = pipe(prompt=prompt, negative_prompt=negative, control_videos=controls, num_frames=args.frames,
                      height=args.height, width=args.width, fps=5, num_inference_steps=args.steps,
                      guidance_scale=args.guidance, control_guidance=args.control_guidance,
                      generator=torch.Generator(device=device).manual_seed(seed), output="videos")
        return to_frames(result)[-1]

    def load(device):
        pipe = ModularPipeline.from_pretrained(local_index(args.model, tempfile.mkdtemp(prefix="cosmos_index_")))
        pipe.load_components(torch_dtype=torch.bfloat16)
        pipe.to(device)
        pipe.disable_safety_checker()  # simulation renders only
        return pipe

    def worker(pipe, device):
        while True:
            request, done = jobs.get()
            try:
                t0 = time.time()
                done["image"] = transfer(pipe, device, *request)
                done["seconds"] = time.time() - t0
            except Exception as exc:  # noqa: BLE001 -- reported to the client
                done["error"] = repr(exc)[:500]
            done["event"].set()

    for device in args.devices:  # (loaded one after the other, then served in parallel)
        threading.Thread(target=worker, args=(load(device), device), daemon=True).start()

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            try:
                data = np.load(io.BytesIO(self.rfile.read(int(self.headers["Content-Length"]))))
                done = {"event": threading.Event()}
                jobs.put(((data["rgb"], data["depth"], int(data["seed"])), done))
                done["event"].wait()
                if "error" in done:
                    raise RuntimeError(done["error"])
                if args.dump_dir:
                    os.makedirs(args.dump_dir, exist_ok=True)
                    np.savez_compressed(os.path.join(args.dump_dir, f"clip_{int(data['seed'])}_{time.time_ns()}.npz"),
                                        rgb=data["rgb"], depth=data["depth"], seed=int(data["seed"]),
                                        transfer=done["image"], seconds=done["seconds"])
                buf = io.BytesIO()
                Image.fromarray(done["image"]).save(buf, format="PNG")
                body, code, kind = buf.getvalue(), 200, "image/png"
            except Exception as exc:  # noqa: BLE001 -- report to the client
                body, code, kind = json.dumps({"error": repr(exc)[:500]}).encode(), 500, "application/json"
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            if code == 200:
                self.send_header("X-Seconds", f"{done['seconds']:.2f}")
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *a):
            pass

    print(f"[cosmos_frame_server] serving on port {args.port} ({args.frames} frames, {args.steps} steps, guidance "
          f"{args.guidance}/{args.control_guidance}, {len(args.devices)} devices)", flush=True)
    ThreadingHTTPServer(("127.0.0.1", args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
