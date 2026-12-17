#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
until [[ -f output/g4_kd_low_lr/KD2/model.json ]]; do
    if grep -q 'Traceback (most recent call last)' validation_low_lr.log; then
        exit 1
    fi
    python3 g4_low_report.py
    sleep 60
done
sleep 15
python3 g4_low_report.py
python3 g4_low_report.py run
