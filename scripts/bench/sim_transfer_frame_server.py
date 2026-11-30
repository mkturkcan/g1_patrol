"""Realism-track frame server backed by NVIDIA Cosmos3-Nano-Sim-Transfer: the API of ``cosmos_frame_server.py``
(``POST /clip`` with a robot's last renders and depths, answered with the realistic version of the last render) in front
of vLLM-Omni servers that run Sim-Transfer (``vllm serve <Cosmos3-Nano-Sim-Transfer> --omni ...``, one per GPU, each
serving one request at a time). The model takes exactly one control and fixed resolution buckets: the clip's depth,
normalized between its 1st and 99th percentiles as in ``cosmos_frame_server.py``, at 832 x 480 (its 16:9 bucket at
480p), 5 fps, with the realism track's prompt; the last frame of the generated clip is returned.

Usage: python scripts/bench/sim_transfer_frame_server.py --backends http://127.0.0.1:8100 http://127.0.0.1:8101 \\
           --port 9200
"""

import argparse
import io
import json
import os
import queue
import tempfile
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import imageio.v2 as iio
import numpy as np
import requests
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
SIZE = (832, 480)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--backends", nargs="+", required=True)
    parser.add_argument("--model", default="Cosmos3-Nano-Sim-Transfer", help="Served model name of the backends.")
    parser.add_argument("--prompt", default=os.path.join(HERE, "cosmos_prompts", "street.json"))
    parser.add_argument("--port", type=int, default=9200)
    parser.add_argument("--frames", type=int, default=17)
    args = parser.parse_args()
    prompt = json.dumps(json.load(open(args.prompt)))
    tmp = tempfile.mkdtemp(prefix="sim_transfer_")
    free = queue.Queue()
    for b in args.backends:
        free.put(b)

    def transfer(rgb, depth_mm, seed):
        depth = [np.asarray(Image.fromarray(d.astype(np.float32) / 1000.0).resize(SIZE, Image.NEAREST))
                 for d in depth_mm[-args.frames:]]
        depth = np.stack([depth[0]] * (args.frames - len(depth)) + depth)
        lo, hi = np.percentile(depth, [1, 99])
        depth = np.clip((depth - lo) / max(hi - lo, 1e-3), 0, 1)
        frames = [np.repeat((255 * x).astype(np.uint8)[..., None], 3, axis=-1) for x in depth]
        name = os.path.join(tmp, uuid.uuid4().hex)
        iio.mimsave(name + "_depth.mp4", frames, fps=5, codec="libx264", quality=9, macro_block_size=8)
        extra = {"session_id": uuid.uuid4().hex, "reset": True, "close_session": True, "resolution": "480",
                 "max_prompt_tokens": 4096, "emphasize_control_in_prompt": False,
                 "depth": {"control_path": name + "_depth.mp4"}}
        backend = free.get()
        try:
            r = requests.post(f"{backend}/v1/videos/sync", data={
                "model": args.model, "prompt": prompt, "size": f"{SIZE[0]}x{SIZE[1]}", "num_frames": str(args.frames),
                "fps": "5", "seed": str(seed), "extra_params": json.dumps(extra)}, headers={"Accept": "video/mp4"},
                timeout=1800)
        finally:
            free.put(backend)
        r.raise_for_status()
        with open(name + "_out.mp4", "wb") as fh:
            fh.write(r.content)
        out = np.asarray(iio.mimread(name + "_out.mp4", memtest=False)[-1])[..., :3]
        for suffix in ("_depth.mp4", "_out.mp4"):
            os.remove(name + suffix)
        return out

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            t0 = time.time()
            try:
                data = np.load(io.BytesIO(self.rfile.read(int(self.headers["Content-Length"]))))
                image = transfer(data["rgb"], data["depth"], int(data["seed"]))
                buf = io.BytesIO()
                Image.fromarray(image).save(buf, format="PNG")
                body, code, kind = buf.getvalue(), 200, "image/png"
            except Exception as exc:  # noqa: BLE001 -- reported to the client
                body, code, kind = json.dumps({"error": repr(exc)[:500]}).encode(), 500, "application/json"
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("X-Seconds", f"{time.time() - t0:.2f}")
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *a):
            pass

    print(f"[sim_transfer_frame_server] serving on port {args.port} ({len(args.backends)} backends)", flush=True)
    ThreadingHTTPServer(("127.0.0.1", args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
