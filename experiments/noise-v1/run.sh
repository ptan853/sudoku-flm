#!/usr/bin/env bash
set -euo pipefail
cd /root/sj-tmp/sudoku-flm
source environment/activate.sh
export OMP_NUM_THREADS=2 HF_HUB_OFFLINE=1 WANDB_MODE=disabled
mkdir -p outputs/noise-v1
exec 9>outputs/noise-v1/run.lock
flock -n 9 || exit 1
exec >>outputs/noise-v1/run.log 2>&1
trap 'echo "$(date -Is) FAILED line=$LINENO"' ERR
date -Is
sha256sum --quiet -c experiments/repro-v1/source.sha256
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
python -u experiments/noise-v1/run.py
