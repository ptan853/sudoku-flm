#!/usr/bin/env bash
set -euo pipefail
source environment/activate.sh
export OMP_NUM_THREADS=2 HF_HUB_OFFLINE=1 WANDB_MODE=disabled
out=outputs/count-v1
mkdir -p "$out"
exec 7>"$out/blank.lock"
flock -n 7 || exit 1
exec 8>"$out/shared.lock"
flock 8
test -s "$out/S.json" || exit 2
exec >>"$out/blank.log" 2>&1
trap 'echo "$(date -Is) FAILED line=$LINENO"' ERR
sha256sum --quiet -c experiments/repro-v1/source.sha256
for i in 01 02 03; do test -s "outputs/noise-v1/hard/$i.npz"; done
root=outputs/benchmark/rope-blank/hard
if [[ ! -s "$root/checkpoints/step-020000.ckpt" ]]; then
    args=()
    if [[ -s "$root/checkpoints/last.ckpt" ]]; then args+=(--resume); fi
    echo "$(date -Is) training K"
    python -u experiments/rope-v1/blank.py "${args[@]}" >>"$out/K.log" 2>&1
fi
python -u experiments/rope-v1/blank.py --dev
echo "$(date -Is) DONE"
