#!/bin/bash
# Conda env `internnav` for the full InternVLA-N1 dual model (InternRobotics/InternVLA-N1-DualVLN): InternNav at a fixed
# commit with its Long-CLIP submodule, transformers 4.51.0 and diffusers 0.32.2 (as in InternNav's model and Habitat
# requirements; its InternVLA-N1 requirements say 0.33.1, which breaks the DualVLN System 1's gradient-checkpointing
# hook at construction), accelerate 1.4.0, diffusion_policy at InternNav's pinned commit, setuptools < 81 (Long-CLIP
# imports pkg_resources). PyTorch 2.7.1 (cu128) for Blackwell GPUs; no flash-attn (the server loads the model with
# PyTorch attention).
# Usage: bash setup_internnav.sh <dir for third-party code>
# Weights: hf download InternRobotics/InternVLA-N1-DualVLN --local-dir <weights dir>/InternVLA-N1-DualVLN
# The model's constructor reads checkpoints/depth_anything_v2_metric_hypersim_vits.pth from the working directory (its
# values are then replaced by the checkpoint's); the script puts it into <dir>/internvla_runtime/checkpoints.
# Server for the benchmark (adapter `internvla_n1_dual`), from <dir>/internvla_runtime:
#   python <repo>/scripts/bench/internvla_dual_server.py --model_path <weights dir>/InternVLA-N1-DualVLN --port 8020
set -eo pipefail
DIR=$(realpath "${1:?usage: setup_internnav.sh <dir for third-party code>}")
REPO=$DIR/InternNav
COMMIT=7a5c62400ac45b313d9b709c740b64191556a242
source ~/miniconda3/etc/profile.d/conda.sh
if conda env list | awk '{print $1}' | grep -qx internnav; then echo "conda env internnav already exists"; exit 1; fi
[ -d "$REPO" ] || git clone -q https://github.com/InternRobotics/InternNav "$REPO"
git -C "$REPO" checkout -q $COMMIT
git -C "$REPO" submodule update --init internnav/model/basemodel/LongCLIP
mkdir -p "$DIR/internvla_runtime/checkpoints"
curl -sfL -o "$DIR/internvla_runtime/checkpoints/depth_anything_v2_metric_hypersim_vits.pth" \
  https://huggingface.co/depth-anything/Depth-Anything-V2-Metric-Hypersim-Small/resolve/main/depth_anything_v2_metric_hypersim_vits.pth
conda create -y -n internnav python=3.10 > /dev/null
conda activate internnav
cd "$HOME"
pip install --no-cache-dir "torch==2.7.1" "torchvision==0.22.1" --index-url https://download.pytorch.org/whl/cu128
pip install --no-cache-dir -e "$REPO"
pip install --no-cache-dir "transformers==4.51.0" "diffusers==0.32.2" "accelerate==1.4.0" "ftfy==6.3.1" \
    "qwen-vl-utils==0.0.14" "setuptools<81"
pip install --no-cache-dir --no-deps \
    "diffusion_policy @ git+https://github.com/real-stanford/diffusion_policy.git@5ba07ac6661db573af695b419a7947ecb704690f"
pip install --no-cache-dir \
    "depth-camera-filtering @ git+https://github.com/naokiyokoyama/depth_camera_filtering.git@39d6e2f391c8b2198a67ad96f94bf6da0acd48a0"
python -I -c "import torch, transformers, diffusers
from internnav.model.basemodel.internvla_n1.internvla_n1 import InternVLAN1ForCausalLM
print('torch', torch.__version__, 'transformers', transformers.__version__, 'diffusers', diffusers.__version__)"
echo SETUP_DONE
