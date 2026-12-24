#!/usr/bin/env bash
set -euo pipefail
source environment/activate.sh
export OMP_NUM_THREADS=2 HF_HUB_OFFLINE=1 WANDB_MODE=disabled
out=outputs/count-v1
mkdir -p "$out"
exec 9>"$out/run.lock"
flock -n 9 || exit 1
exec >>"$out/queue.log" 2>&1
trap 'echo "$(date -Is) FAILED line=$LINENO"' ERR
date -Is
sha256sum --quiet -c experiments/repro-v1/source.sha256
if [[ ! -s "$out/weight.txt" ]]; then
    python -u experiments/count-v1/diagnose.py
fi
[[ ${1:-} != diagnose ]] || exit 0
weight=$(cat "$out/weight.txt")
for mode in A B; do
    [[ ! -f "$out/$mode.json" ]] || continue
    root=outputs/benchmark/count-v1-$mode-$weight/hard
    if [[ ! -s "$root/checkpoints/step-020000.ckpt" ]]; then
        args=()
        if [[ -s "$root/checkpoints/last.ckpt" ]]; then args+=(--resume); fi
        echo "$(date -Is) training $mode $weight"
        python -u experiments/count-v1/train_ab.py "$mode" "${args[@]}" >>"$out/$mode.log" 2>&1
    fi
    python -u experiments/count-v1/eval_dev.py "$mode"
done
echo "$(date -Is) DONE"
