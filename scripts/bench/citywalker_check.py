"""Numerical check of our CityWalker re-implementation (g1_patrol.bench.citywalker.CityWalkerNet) against the authors'
Hugging Face port (modeling_citywalker.CityWalkerModel) with the same weights, on identical inputs: real head-camera
frames from a benchmark run and random inputs.
usage: python -I scripts/bench/citywalker_check.py <port package dir> <repo src> <weights> <port config.json> <video> <out json>"""
import json
import sys

port_dir, repo_src, weights, config_path, video, out = sys.argv[1:7]
sys.path.insert(0, port_dir)
sys.path.insert(0, repo_src)
import numpy as np  # noqa: E402
import torch  # noqa: E402
from safetensors.torch import load_file  # noqa: E402

from citywalker_port.configuration_citywalker import CityWalkerConfig  # noqa: E402
from citywalker_port.modeling_citywalker import CityWalkerModel  # noqa: E402
from g1_patrol.bench.citywalker import CityWalkerNet  # noqa: E402

skip = ("architectures", "auto_map", "model_type", "transformers_version", "dtype")
cfg = CityWalkerConfig(**{k: v for k, v in json.load(open(config_path)).items() if k not in skip})
port = CityWalkerModel(cfg)  # (outside a meta context: DINOv2 from facebook/dinov2-base, then overwritten below)
missing, unexpected = port.load_state_dict(load_file(weights), strict=False)
port.eval()
ours = CityWalkerNet.load(weights, "cpu")
report = {"port_missing": list(missing)[:10], "port_unexpected": list(unexpected)[:10], "trials": []}

import imageio.v2 as iio  # noqa: E402
from PIL import Image  # noqa: E402

frames = [np.asarray(f) for f in iio.get_reader(video)]
real = []
for f in frames[:10]:
    view = Image.fromarray(f[:f.shape[0] - 22, : f.shape[1] // 2])  # (the render; an info bar below)
    w, h = view.size
    real.append(np.asarray(view.resize((round(w * 400 / h), 400))))
torch.manual_seed(0)
inputs = []
for k in range(2):  # real frames: five consecutive decisions
    imgs = torch.from_numpy(np.stack(real[k * 5:(k + 1) * 5])).permute(0, 3, 1, 2).float()[None] / 255.0
    inputs.append(("real", imgs, torch.tensor([[[-4.0, 0.1], [-3.0, 0.05], [-2.0, 0.0], [-1.0, 0.0], [0.0, 0.0],
                                                [4.0, 0.5]]])))
for k in range(2):
    inputs.append(("random", torch.rand(2, 5, 3, 400, 711), torch.randn(2, 6, 2) * 2))
with torch.no_grad():
    for kind, images, coords in inputs:
        wp_p, ar_p = port(images, coords, return_dict=False)[:2]
        wp_o, ar_o = ours(images, coords)
        report["trials"].append({"kind": kind, "wp_max_abs_diff": float((wp_p - wp_o).abs().max()),
                                 "arrive_max_abs_diff": float((ar_p - ar_o).abs().max()),
                                 "wp_max_abs": float(wp_p.abs().max())})
json.dump(report, open(out, "w"), indent=1)
print(json.dumps(report, indent=1))
