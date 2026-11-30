#!/bin/bash
# Conda env `vllm032` with vLLM 0.32.0 (PyTorch 2.13.0, transformers 5.16-5.20) for Gemma 4 (google/gemma-4-31B-it) and
# Qwen3.8-Flash-Next (Qwen/Qwen3.8-Flash-Next-FP8), which vLLM 0.17 cannot load.
# Usage: bash setup_vllm032.sh
# Serving notes: without a CUDA compiler on the machine, set VLLM_USE_FLASHINFER_SAMPLER=0 (FlashInfer would compile its
# sampling kernel at start-up); with other GPU jobs on the same GPUs, give the KV cache a fixed size
# (--kv-cache-memory-bytes) so that start-up profiling does not count their memory.
set -eo pipefail
source ~/miniconda3/etc/profile.d/conda.sh
if conda env list | awk '{print $1}' | grep -qx vllm032; then echo "conda env vllm032 already exists"; exit 1; fi
conda create -y -n vllm032 python=3.12 > /dev/null
conda activate vllm032
cd "$HOME"
pip install --no-cache-dir "vllm==0.32.0"
python -I -c "import vllm; from vllm import ModelRegistry; archs = set(ModelRegistry.get_supported_archs())
print('vllm', vllm.__version__, [a in archs for a in ('Gemma4ForConditionalGeneration', 'Qwen4ExpForConditionalGeneration')])"
echo SETUP_DONE
