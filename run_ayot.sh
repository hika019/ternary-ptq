#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
case "${1:-}" in
    ternary_run.py|g4_multi.py|g4_followup.py|g4_fresh.py|g4_qat.py|g4_qat_cache.py|g4_kd.py|g4_kd_eval.py|g4_run.py|ayot_choice.py|ayot_check.py|ayot_eval.py|ayot_prepare.py|ayot_convert.py|ayot_score.py) ;;
    -m) [[ "${2:-}" == unittest ]] || exit 2 ;;
    *) exit 2 ;;
esac
docker run --rm --network none --gpus all --shm-size=12g --user "$(id -u):$(id -g)" \
    -e HOME=/tmp -e HF_HOME=/work/.hf-cache -e HF_HUB_OFFLINE=1 -e OMP_NUM_THREADS=6 \
    -e PYTHONPATH=/work/output/calibration/openbonsai:/work/output/calibration/deps \
    -v "$PWD:/work" -w /work --entrypoint python3 nvcr.io/nvidia/vllm:26.11-py3 -u "$@"
