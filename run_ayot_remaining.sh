#!/usr/bin/env bash
# Resume from the teacher cache after an interruption.
set -euo pipefail
cd "$(dirname "$0")"
exec >> validation_ayot_remaining.log 2>&1
while docker ps --format "{{.Command}}" --no-trunc | grep -Fq "python3 -u ayot_prepare.py"; do sleep 15; done
date
bash run_ayot.sh ayot_prepare.py
bash run_ayot.sh ayot_convert.py
for name in B C; do
    date
    bash run_ayot.sh ayot_choice.py "$name"
    bash run_ayot.sh ayot_eval.py "$name"
    python3 ayot_human.py "$name"
    python3 ayot_summary.py
    python3 ayot_report.py
done
date
