#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONPATH="$PWD/output/calibration/openbonsai:$PWD/output/calibration/deps:${PYTHONPATH:-}"
export HF_HUB_OFFLINE=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-6}"
python3 -m unittest -v
if [[ ! -f results/ternary_layers/8B-training-free.json ]]; then
    python3 -u training_control.py
fi
python3 -u training_eval.py
