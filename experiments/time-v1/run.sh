#!/usr/bin/env bash
set -euo pipefail
source environment/activate.sh
export OMP_NUM_THREADS=2 HF_HUB_OFFLINE=1 WANDB_MODE=disabled
out=outputs/time-v1
mkdir -p "$out"
exec 7>"$out/run.lock"
flock -n 7 || exit 1
exec >>"$out/queue.log" 2>&1
trap 'echo "$(date -Is) FAILED line=$LINENO"' ERR
date -Is
if [[ ${1:-} == --after-formal ]]; then
  until [[ -s outputs/formal-v1/confidence/R.json ]]; do sleep 10; done
  exec 8>outputs/formal-v1/run.lock
  flock 8
fi
sha256sum --quiet -c experiments/repro-v1/source.sha256
sha256sum --quiet -c experiments/time-v1/source.sha256
cmp data/benchmark/hard/manifest.json experiments/formal-v1/hard.manifest.json
date -Is
echo "probe"
if [[ ! -s outputs/benchmark/time-probe/hard/cost.json ]]; then
    python -u experiments/time-v1/entry.py --profile benchmark --difficulty hard --run time-probe --hourly-cny 2.68 --steps 40 --dev-size 4 --log-every 10 >"$out/probe.log" 2>&1
fi
grep completed outputs/benchmark/time-probe/hard/cost.json
tail -1 outputs/benchmark/time-probe/hard/metrics.csv
echo "$(date -Is) train"
opts=()
root=outputs/benchmark/time-v1/hard
if [[ -s "$root/checkpoints/last.ckpt" ]]; then opts+=(--resume); fi
if [[ ! -s "$root/checkpoints/step-020000.ckpt" ]]; then
    python -u experiments/time-v1/entry.py --profile benchmark --difficulty hard --run time-v1 --hourly-cny 2.68 --steps 20000 --save-every 5000 "${opts[@]}" >>"$out/train.log" 2>&1
fi
echo "$(date -Is) dev"
if [[ ! -s "$out/evidence.sha256" ]]; then python -u experiments/time-v1/evaluate.py; fi
echo "$(date -Is) DONE"
