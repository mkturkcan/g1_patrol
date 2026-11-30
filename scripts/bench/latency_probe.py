"""Single-robot decision latency of the VLMnav stack on an idle server: one request at a time, a real head-camera frame,
a ground-plane depth image with a wall to the right, two tracked people and a lidar scan (the stack's full request).
usage: python latency_probe.py <server url> <served name> <label> <out json> [n] [video of a head camera]"""
import json
import math
import sys
import time

import imageio.v3 as iio
import numpy as np
from PIL import Image

from g1_patrol.bench.controllers import VLMNav, Observation

server, name, label, out = sys.argv[1:5]
n = int(sys.argv[5]) if len(sys.argv) > 5 else 30
video = sys.argv[6] if len(sys.argv) > 6 else ("logs/bench_dev/qwen3.5-27b-vlmnav_avoid-fast-evasive-motion/"
                                               "sidewalk-goal-s7/robot_0.mp4")
frames = list(iio.imiter(video))
frames = [frames[k % len(frames)] for k in range(n)]
h, w = 360, 640
# depth: the ground seen from 1.2 m at 12 degrees pitch, capped at 30 m, with a wall 1.5 m to the right
v = np.arange(h)[:, None] - h / 2
fpx = (w / 2) / math.tan(math.radians(45))
ang = math.radians(12) + np.arctan(v / fpx)
depth = np.where(ang > 0.01, 1.2 / np.sin(np.clip(ang, 0.01, None)) * np.cos(np.arctan(v / fpx)), 30.0)
depth = np.repeat(np.minimum(depth, 30.0), w, axis=1).astype(np.float32)
u = np.arange(w)[None, :] - w / 2
xr = u / fpx  # lateral per unit depth, right positive
depth = np.where(xr > 0, np.minimum(depth, 1.5 / np.maximum(xr, 1e-3)), depth).astype(np.float32)
ctl = VLMNav(1, "sidewalk", "goal", server, model=name, temperature=0.7, top_p=0.8, plan_s=0.5,
             prompt_file="src/g1_patrol/bench/prompts/vlmnav_avoid.txt", evasive=True, safe_evasive=True,
             motion_arrows=2.0, lidar_arrows=True)
ctl.reset(0)
lat = []
for k, fr in enumerate(frames):
    image = Image.fromarray(fr).resize((w, h))
    obs = Observation(image, depth, (8.0, -0.5), 0.5 * k, (0.0, 0.0, 0.0), None,
                      [(4.0, 0.5, -1.2, 0.0), (6.0, -1.0, 0.0, 0.3)], {"left": 2.0, "right": 1.5, "back": 3.0}, None,
                      [5.0] * 72)
    t0 = time.perf_counter()
    d = ctl.act(0, obs)
    lat.append(time.perf_counter() - t0)
    if d.error:
        print("error:", d.error)
lat = np.array(lat[2:])  # (the first requests warm the prefix cache)
res = {"label": label, "n": int(len(lat)), "median_s": float(np.median(lat)), "p90_s": float(np.percentile(lat, 90)),
       "mean_s": float(lat.mean()), "max_s": float(lat.max())}
print(json.dumps(res))
json.dump(res, open(out, "w"))
