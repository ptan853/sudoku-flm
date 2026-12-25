#!/usr/bin/env bash
set -euo pipefail
source environment/activate.sh
export OMP_NUM_THREADS=2 HF_HUB_OFFLINE=1 WANDB_MODE=disabled
exec 9>outputs/formal-v1/run.lock
flock 9
test -s outputs/formal-v1/K-medium/K-medium.sha256
python -u experiments/error-v1/confidence.py
