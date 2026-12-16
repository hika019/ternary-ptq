#!/usr/bin/env bash
set -euo pipefail
python3 g4_score.py
bash run_ayot.sh -m unittest -v
bash run_ayot.sh g4_run.py
python3 g4_finish.py
