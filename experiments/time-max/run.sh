#!/usr/bin/env bash
set -euo pipefail
source environment/activate.sh
export OMP_NUM_THREADS=2 HF_HUB_OFFLINE=1 WANDB_MODE=disabled
out=outputs/time-max
mkdir -p "$out"
exec 7>"$out/run.lock"
flock -n 7 || exit 1
exec >>"$out/queue.log" 2>&1
trap 'echo "$(date -Is) FAILED line=$LINENO"' ERR
sha256sum --quiet -c experiments/repro-v1/source.sha256
sha256sum --quiet -c experiments/time-max/source.sha256
cmp data/benchmark/hard/manifest.json experiments/formal-v1/hard.manifest.json
root=outputs/benchmark/time-max/hard
opts=()
if [[ -s "$root/checkpoints/last.ckpt" ]]; then opts+=(--resume); fi
if [[ ! -s "$root/checkpoints/step-020000.ckpt" ]]; then
  echo "$(date -Is) train"
  python -u experiments/time-max/entry.py train --profile benchmark --difficulty hard --hourly-cny 2.68 --steps 20000 --micro-batch 256 --dev-size 64 --dev-every 1000 --log-every 10 --save-every 5000 "${opts[@]}" >>"$out/train.log" 2>&1
fi
echo "$(date -Is) dev"
if [[ ! -s "$out/evidence.sha256" ]]; then python -u experiments/time-max/evaluate.py; fi
echo "$(date -Is) DONE"
