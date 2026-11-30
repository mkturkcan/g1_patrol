#!/bin/bash
# Conda env `hyembodied` for Hy-Embodied-VLM-1.0 (tencent/Hy-Embodied-VLM-1.0, Apache-2.0): the versions its authors
# validated (vLLM 0.14.1, transformers 4.57.6, PyTorch 2.9.1) and their vLLM plugin from the HY-Embodied repository at a
# fixed commit.
# Usage: bash setup_hyembodied.sh <dir for third-party code>
# Weights: hf download tencent/Hy-Embodied-VLM-1.0 --local-dir <weights dir>/Hy-Embodied-VLM-1.0
# Server for the benchmark (adapter `vlmnav`; the authors' serve.sh flags without the reasoning and tool parsers):
#   vllm serve <weights dir>/Hy-Embodied-VLM-1.0 --served-model-name vlm --trust-remote-code --enforce-eager \
#     --chat-template <weights dir>/Hy-Embodied-VLM-1.0/chat_template.jinja --limit-mm-per-prompt '{"image":16,"video":0}'
set -eo pipefail
DIR=$(realpath "${1:?usage: setup_hyembodied.sh <dir for third-party code>}")
REPO=$DIR/HY-Embodied
COMMIT=16289e99111ee362a23f93d5b3a463ddc844decc
source ~/miniconda3/etc/profile.d/conda.sh
if conda env list | awk '{print $1}' | grep -qx hyembodied; then echo "conda env hyembodied already exists"; exit 1; fi
[ -d "$REPO" ] || git clone -q https://github.com/Tencent-Hunyuan/HY-Embodied "$REPO"
git -C "$REPO" checkout -q $COMMIT
conda create -y -n hyembodied python=3.12 > /dev/null
conda activate hyembodied
cd "$HOME"
pip install --no-cache-dir "vllm==0.14.1" "transformers==4.57.6"
pip install --no-cache-dir -e "$REPO/Hy-Embodied-VLM-1.0/inference/vllm"
python -I -c "import vllm, hy_embodied_vllm; print('vllm', vllm.__version__)"
echo SETUP_DONE
