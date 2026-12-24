#!/usr/bin/env bash
set -euo pipefail
cd /root/sj-tmp/sudoku-flm
source environment/activate.sh
export OMP_NUM_THREADS=2 HF_HUB_OFFLINE=1 WANDB_MODE=disabled
out=outputs/count-v1
exec 8>"$out/extra.lock"
flock -n 8 || exit 1
exec >>"$out/extra.log" 2>&1
trap 'echo "$(date -Is) FAILED line=$LINENO"' ERR
echo "$(date -Is) waiting for A/B"
exec 9>"$out/run.lock"
flock 9
test -s "$out/A.json" && test -s "$out/B.json" || { echo "AB incomplete"; exit 2; }
sha256sum --quiet -c experiments/repro-v1/source.sha256
weight=$(cat "$out/weight.txt")
for mode in P M; do
    [[ ! -f "$out/$mode.json" ]] || continue
    root=outputs/benchmark/count-v1-$mode-$weight/hard
    if [[ ! -s "$root/checkpoints/step-020000.ckpt" ]]; then
        args=()
        if [[ -s "$root/checkpoints/last.ckpt" ]]; then args+=(--resume); fi
        echo "$(date -Is) training $mode $weight"
        python -u experiments/count-v1/train_extra.py "$mode" "${args[@]}" >>"$out/$mode.log" 2>&1
    fi
    python -u experiments/count-v1/eval_dev.py "$mode"
done
echo "$(date -Is) DONE"
