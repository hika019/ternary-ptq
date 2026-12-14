#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONPATH="$PWD/output/calibration/openbonsai:$PWD/output/calibration/deps:${PYTHONPATH:-}"
export HF_HUB_OFFLINE=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-6}"
python3 -m unittest -v
python3 -u activation_eval.py
