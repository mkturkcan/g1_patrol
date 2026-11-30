"""Client of the streaming Sim-Transfer server (``omni_ext/sim_transfer_stream.py``): control images from the
simulator's renders, one session per robot and episode, and the check that a stream of ticks reproduces the full-clip
request.

Controls (at the model's 16:9 480p size, 832 x 480):
- depth: inverse depth over a fixed range (the polarity of Cosmos' depth controls: near bright, far and sky dark;
  a stream cannot normalize by the clip's own range, which later frames would change), ``depth_control``;
- edge, blur: the RGB render, from which the server makes the control with the model's reference transforms.

Usage (the check; a server as in the pipeline module's docstring):
    python scripts/bench/stream_transfer.py --check logs/bench_realism_v2/heads/<run>/moment_t....npz \\
        --server http://127.0.0.1:8110 --frames 41 --out <dir>
"""

import argparse
import json
import os
import time
import uuid

import numpy as np
import requests
from PIL import Image

SIZE = (832, 480)  # (width, height): Sim-Transfer's 16:9 bucket at 480p
NEAR_M, FAR_M = 0.3, 60.0  # default depth range of the inverse-depth control (the head camera clips at 0.05 and 60 m)
NOMINAL_FRAMES = 601  # declared clip length of every session (enters the prompt and the session fingerprint)


def depth_control(depth_mm: np.ndarray, near_m: float = NEAR_M, far_m: float = FAR_M) -> np.ndarray:
    """Depth images (mm, [T, H, W]) as Cosmos depth controls: uint8 [T, 480, 832, 3], inverse depth normalized
    over [near_m, far_m] (255 at near_m and nearer, 0 at far_m and beyond: sky and no return)."""
    d = np.clip(np.asarray(depth_mm, dtype=np.float32) / 1000.0, near_m, far_m)
    x = (1.0 / d - 1.0 / far_m) / (1.0 / near_m - 1.0 / far_m)
    frames = [np.asarray(Image.fromarray(f.astype(np.float32)).resize(SIZE, Image.BILINEAR)) for f in x]
    return np.repeat((255 * np.clip(np.stack(frames), 0, 1)).round().astype(np.uint8)[..., None], 3, axis=-1)


def rgb_control(rgb: np.ndarray) -> np.ndarray:
    """Renders [T, H, W, 3] at the model's size (for the server's edge and blur transforms)."""
    return np.stack([np.asarray(Image.fromarray(f).resize(SIZE, Image.BICUBIC)) for f in rgb])


class Session:
    """One streaming session: ``tick(frames)`` sends the control frames of the next latent frames (5 for the first
    tick: frame 0 and one latent; then 4 per latent) and returns the generated frames, uint8 [T, 480, 832, 3]."""

    def __init__(self, server: str, prompt: str, control: str, seed: int, fps: float, tmp: str, window: int = 51,
                 sink: int = 1, export_float: bool = False, nominal_frames: int = NOMINAL_FRAMES):
        self.server, self.prompt, self.control, self.seed, self.fps = server.rstrip("/"), prompt, control, seed, fps
        self.tmp, self.window, self.sink, self.export_float = tmp, window, sink, export_float
        self.nominal = nominal_frames  # (the declared clip length, in the prompt: the same for every tick)
        self.id, self.frame, self.seconds = uuid.uuid4().hex, 0, []

    def _post(self, frames: np.ndarray, extra: dict, num_frames: int) -> np.ndarray:
        name = os.path.join(self.tmp, f"{self.id}_{self.frame:05d}")
        np.save(name + "_in.npy", np.ascontiguousarray(frames))
        extra.update({"resolution": "480", "aspect_ratio": "16,9", "max_prompt_tokens": 4096,
                      "emphasize_control_in_prompt": False, "kv_cache_inference_size": self.window,
                      "attention_sink_size": self.sink, self.control: {"control_path": name + "_in.npy"},
                      "control_npy": name + "_in.npy", "export_npy": name + "_out.npy",
                      "export_float": self.export_float})
        t0 = time.time()
        r = requests.post(f"{self.server}/v1/videos/sync", data={
            "model": "Cosmos3-Nano-Sim-Transfer", "prompt": self.prompt, "size": f"{SIZE[0]}x{SIZE[1]}",
            "num_frames": str(num_frames), "fps": str(self.fps), "seed": str(self.seed),
            "extra_params": json.dumps(extra)}, headers={"Accept": "video/mp4"}, timeout=3600)
        if r.status_code != 200:
            raise RuntimeError(f"transfer failed ({r.status_code}): {r.text[:500]}")
        self.seconds.append(time.time() - t0)
        out = np.load(name + "_out.npy")
        for suffix in ("_in.npy", "_out.npy"):
            os.remove(name + suffix)
        return out

    def tick(self, frames: np.ndarray, close: bool = False) -> np.ndarray:
        first = self.frame == 0
        latents = (len(frames) - 1) // 4 if first else len(frames) // 4
        if len(frames) != (1 + 4 * latents if first else 4 * latents) or latents < 1:
            raise ValueError(f"a tick takes 5, 9, ... frames first and 4, 8, ... after; got {len(frames)}")
        extra = {"session_id": self.id, "reset": first, "close_session": close, "chunk_only": True,
                 "num_latent_frames": latents}
        out = self._post(frames, extra, self.nominal)
        self.frame += len(frames)
        return out

    def close(self) -> None:
        """End the session on the server (frees its caches); a session never started has nothing to close."""
        if self.frame == 0:
            return
        extra = {"session_id": self.id, "close_only": True, "resolution": "480", "aspect_ratio": "16,9"}
        try:
            requests.post(f"{self.server}/v1/videos/sync", data={
                "model": "Cosmos3-Nano-Sim-Transfer", "prompt": self.prompt, "size": f"{SIZE[0]}x{SIZE[1]}",
                "num_frames": "1", "fps": str(self.fps), "seed": str(self.seed), "extra_params": json.dumps(extra)},
                headers={"Accept": "video/mp4"}, timeout=600)
        except requests.RequestException as exc:  # (the server drops sessions of a stopped client only on restart)
            print(f"[stream_transfer] closing session {self.id} failed: {exc}", flush=True)
        self.frame = 0

    def full_clip(self, frames: np.ndarray) -> np.ndarray:
        """The offline request for the same session parameters (the base pipeline's encode and rollout)."""
        if len(frames) != self.nominal:
            raise ValueError("a full clip covers the session's declared length")
        extra = {"session_id": self.id + "_full", "reset": True, "close_session": True}
        return self._post(frames, extra, len(frames))


def check(args):
    """Stream vs full clip on the same controls: one session alone, then two sessions interleaved tick by tick."""
    import tempfile

    tmp = tempfile.mkdtemp(prefix="stream_check_", dir=args.out)
    prompt = json.dumps(json.load(open(args.prompt)))
    d = np.load(args.check)
    n = args.frames
    clips = {"depth": depth_control(d["depth"][-n:]), "edge": rgb_control(d["rgb"][-n:])}
    report = {}
    for name, ctrl, seeds in (("single", "depth", (11,)), ("interleaved", "depth", (12, 13)),
                              ("edge", "edge", (14,))):
        frames = clips[ctrl]
        sessions = [Session(args.server, prompt, ctrl, s, args.fps, tmp, export_float=True, nominal_frames=n)
                    for s in seeds]
        offsets = [0] * len(sessions)
        streamed = [[] for _ in sessions]
        while offsets[0] < n:  # (the sessions take turns)
            for i, s in enumerate(sessions):
                size = 5 if offsets[i] == 0 else 4
                streamed[i].append(s.tick(frames[offsets[i]:offsets[i] + size], close=offsets[i] + size >= n))
                offsets[i] += size
        for i, s in enumerate(sessions):
            full = Session(args.server, prompt, ctrl, s.seed, args.fps, tmp, export_float=True,
                           nominal_frames=n).full_clip(frames)
            stream = np.concatenate(streamed[i]).astype(np.float32)
            diff = np.abs(stream - full.astype(np.float32))
            report[f"{name}_{i}"] = {"frames": [len(stream), len(full)], "max_abs": float(diff.max()),
                                     "mean_abs": float(diff.mean()), "tick_s": float(np.mean(s.seconds[1:]))}
            print(name, i, report[f"{name}_{i}"], flush=True)
            np.save(os.path.join(args.out, f"check_{name}_{i}_stream.npy"),
                    ((np.clip(stream, -1, 1) + 1) * 127.5).round().astype(np.uint8))
            np.save(os.path.join(args.out, f"check_{name}_{i}_full.npy"),
                    ((np.clip(full.astype(np.float32), -1, 1) + 1) * 127.5).round().astype(np.uint8))
    json.dump(report, open(os.path.join(args.out, "check.json"), "w"), indent=1)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", required=True, help="A film.py --camera head moment (.npz).")
    parser.add_argument("--server", default="http://127.0.0.1:8110")
    parser.add_argument("--frames", type=int, default=41, help="Frames of the check clip (1 + 4k).")
    parser.add_argument("--fps", type=float, default=25.0)
    parser.add_argument("--prompt", default=os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                         "cosmos_prompts", "street.json"))
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)
    check(args)


if __name__ == "__main__":
    main()
