"""HTTP server for the full InternVLA-N1 dual model (``InternRobotics/InternVLA-N1-DualVLN``) behind the benchmark's
``internvla_n1_dual`` adapter (:class:`g1_patrol.bench.controllers.InternVLAN1Dual`). It runs in a conda env with the
InternNav package (``internnav``) and makes the two calls of the reference evaluator
(``internnav/habitat_extensions/vln/habitat_vln_evaluator.py``, ``_run_eval_dual_system``):

* ``POST /s2`` ``{"client", "messages"}``: System 2 on a chat whose image parts are base64 PNGs (``{"type": "image",
  "image": ...}``); greedy decoding, at most 128 new tokens. When the answer holds a pixel goal, the latent plan
  (``generate_latents``) is kept for the client.
* ``POST /s1`` ``{"client", "goal_image", "image", "seed"}``: System 1 (``generate_traj``, 32 sampled trajectories) from
  the client's latent plan, the frame of the pixel goal and the current frame (224 x 224), converted to discrete actions
  (``traj_to_actions``: 0 STOP, 1 forward 0.25 m, 2 / 3 turn 15 degrees left / right). The seed fixes the sampling.

The model is loaded with PyTorch attention (sdpa) instead of flash-attn. With several devices the server holds one
replica per device; a client's requests always go to the same replica (its latent plan lives there), and each replica
serves one request at a time.

Usage: python scripts/bench/internvla_dual_server.py --model_path <DualVLN dir> --devices cuda:0 cuda:1 --port 8020
"""

import argparse
import base64
import io
import json
import threading
import zlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import torch
from PIL import Image
from transformers import AutoProcessor

from internnav.model.basemodel.internvla_n1.internvla_n1 import InternVLAN1ForCausalLM
from internnav.model.utils.vln_utils import traj_to_actions


def decode(b64: str) -> Image.Image:
    return Image.open(io.BytesIO(base64.b64decode(b64))).convert("RGB")


class DualModel:
    def __init__(self, path: str, device: str):
        self.device = torch.device(device)
        self.model = InternVLAN1ForCausalLM.from_pretrained(path, torch_dtype=torch.bfloat16, attn_implementation="sdpa",
                                                            device_map={"": self.device})
        self.model.eval()
        self.processor = AutoProcessor.from_pretrained(path)
        self.processor.tokenizer.padding_side = "left"
        self.lock = threading.Lock()
        self.latents = {}

    def s2(self, client: str, messages: list) -> dict:
        images, chat = [], []
        for m in messages:
            content = []
            for part in m["content"]:
                if part["type"] == "image":
                    images.append(decode(part["image"]))
                    content.append({"type": "image", "image": images[-1]})
                else:
                    content.append({"type": "text", "text": part["text"]})
            chat.append({"role": m["role"], "content": content})
        with self.lock, torch.no_grad():
            text = self.processor.apply_chat_template(chat, tokenize=False, add_generation_prompt=True)
            inputs = self.processor(text=[text], images=images, return_tensors="pt").to(self.device)
            output_ids = self.model.generate(**inputs, max_new_tokens=128, do_sample=False, use_cache=True,
                                             past_key_values=None, return_dict_in_generate=True).sequences
            answer = self.processor.tokenizer.decode(output_ids[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)
            if any(c.isdigit() for c in answer):  # a pixel goal: keep the latent plan for System 1
                grid = torch.cat([thw.unsqueeze(0) for thw in inputs.image_grid_thw], dim=0)
                self.latents[client] = self.model.generate_latents(output_ids, inputs.pixel_values, grid)
            else:
                self.latents.pop(client, None)
        return {"text": answer}

    def s1(self, client: str, goal_image: Image.Image, image: Image.Image, seed: int) -> dict:
        with self.lock, torch.no_grad():
            frames = [torch.tensor(np.array(im.resize((224, 224)))).to(torch.bfloat16) / 255 for im in (goal_image, image)]
            images_dp = torch.stack(frames).unsqueeze(0).to(self.device)
            torch.manual_seed(seed)
            dp_actions = self.model.generate_traj(self.latents[client], images_dp, None)
            actions = traj_to_actions(dp_actions)
        return {"actions": [int(a) for a in actions]}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", required=True)
    parser.add_argument("--devices", nargs="+", default=["cuda:0"])
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8020)
    args = parser.parse_args()
    replicas = [DualModel(args.model_path, d) for d in args.devices]

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            try:
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                model = replicas[zlib.crc32(body["client"].encode()) % len(replicas)]
                if self.path == "/s2":
                    out = model.s2(body["client"], body["messages"])
                elif self.path == "/s1":
                    out = model.s1(body["client"], decode(body["goal_image"]), decode(body["image"]), int(body["seed"]))
                else:
                    raise ValueError(f"unknown path {self.path}")
                code = 200
            except Exception as exc:  # noqa: BLE001 -- reported to the client, which counts it as a failed request
                out, code = {"error": f"{type(exc).__name__}: {exc}"[:500]}, 500
            data = json.dumps(out).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"InternVLA-N1 dual server ready on {args.host}:{args.port} ({len(replicas)} replicas)", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
