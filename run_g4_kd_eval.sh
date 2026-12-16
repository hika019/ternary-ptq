#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
# Wait for all training jobs to release GPU memory before loading the teacher.
until [[ -f output/g4_kd/KD3/model.json ]]; do
    if grep -q 'Traceback (most recent call last)' validation_kd.log; then
        exit 1
    fi
    sleep 30
done
sleep 10
python3 g4_kd_report.py
for method in KD1 KD2 KD3; do
    bash run_ayot.sh g4_kd_eval.py "$method"
    python3 ayot_human.py "$method"
    python3 g4_kd_report.py
done
