#!/usr/bin/env bash
set -euo pipefail
source environment/activate.sh
export OMP_NUM_THREADS=2 HF_HUB_OFFLINE=1 WANDB_MODE=disabled
exec 9>outputs/count-v1/blank.lock
flock 9
python -u experiments/error-v1/trace.py
