#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONPATH="$PWD/output/calibration/openbonsai:$PWD/output/calibration/deps:${PYTHONPATH:-}"
export HF_HUB_OFFLINE=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-6}"
root=output/calibration
python3 -m unittest -v
if [[ ! -f "$root/train.safetensors" ]]; then
    python3 -u calibration_data.py
fi
for mode in A B C D; do
    if [[ ! -d "$root/$mode" ]]; then
        python3 -u calibrated_gptq.py "$mode"
    fi
done
for mode in B C; do
    if [[ ! -f "$root/$mode/smoke.json" ]]; then
        python3 smoke.py "$root/$mode" > "validation_smoke_$mode.log" 2>&1 ||
            echo "Generation check failed for $mode. See validation_smoke_$mode.log" >&2
    fi
done
if [[ ! -f "$root/bonsai/0035.safetensors" ]]; then
    python3 -u calibration_data.py
fi
python3 -u calibration_eval.py
