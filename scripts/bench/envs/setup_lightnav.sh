#!/bin/bash
# Conda env `lightnav` for LightNav-0 (LightOriginsHQ/LightNav-0, Apache-2.0): the authors' `lightnav` package at a fixed
# commit, installed as in their Quick Start (`pip install -e ".[vllm,video]"`: transformers 5.8.0, vLLM 0.19.1,
# nvidia-cutlass-dsl 4.5.2) with PyTorch 2.10.0, the versions they verified.
# Usage: bash setup_lightnav.sh <dir for third-party code>
# Weights: hf download LightOriginsHQ/LightNav-0 --local-dir <weights dir>/LightNav-0
# Server for the benchmark (adapter `lightnav0`):
#   lightnav-serve --task vln --model_path <weights dir>/LightNav-0 --backend vllm_local --max_batch_size 32 --port 8050
set -eo pipefail
DIR=$(realpath "${1:?usage: setup_lightnav.sh <dir for third-party code>}")
REPO=$DIR/LightNav-0
COMMIT=3015508b70fb6e30bbd66701e94c9b916dcb8df8
source ~/miniconda3/etc/profile.d/conda.sh
if conda env list | awk '{print $1}' | grep -qx lightnav; then echo "conda env lightnav already exists"; exit 1; fi
[ -d "$REPO" ] || git clone -q https://github.com/lightorigins/LightNav-0 "$REPO"
git -C "$REPO" checkout -q $COMMIT
conda create -y -n lightnav python=3.11 > /dev/null
conda activate lightnav
cd "$HOME"
pip install --no-cache-dir "torch==2.10.0" "torchvision==0.25.0"
pip install --no-cache-dir -e "$REPO[vllm,video]"
python -I -c "import torch, transformers, vllm, lightnav; print('torch', torch.__version__, 'vllm', vllm.__version__)"
echo SETUP_DONE
