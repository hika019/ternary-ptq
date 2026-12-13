#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
python_bin="${PYTHON:-python3}"
vllm_bin="${VLLM_PYTHON:-$python_bin}"
"$vllm_bin" -c 'import torch, vllm; print("vLLM", vllm.__version__, torch.cuda.get_device_name(0))'
for method in absmean exact; do
    output="${OUTPUT_DIR:-output}/$method"
    "$python_bin" quantize.py "$method" "$output" "$@"
    "$vllm_bin" smoke.py "$output"
done
