#!/usr/bin/env bash
set -euo pipefail
cd /root/sj-tmp/sudoku-flm
source environment/activate.sh
export OMP_NUM_THREADS=2 HF_HUB_OFFLINE=1 WANDB_MODE=disabled
out=outputs/count-v1
exec 7>"$out/rope.lock"
flock -n 7 || exit 1
exec >>"$out/rope.log" 2>&1
trap 'echo "$(date -Is) FAILED line=$LINENO"' ERR
echo "$(date -Is) waiting for P/M"
exec 8>"$out/extra.lock"
flock 8
for mode in A B P M; do
    test -s "$out/$mode.json" || { echo "Missing $mode"; exit 2; }
done
sha256sum --quiet -c experiments/repro-v1/source.sha256
root=outputs/benchmark/rope-v1/hard
if [[ ! -s "$root/checkpoints/step-020000.ckpt" ]]; then
    args=()
    if [[ -s "$root/checkpoints/last.ckpt" ]]; then args+=(--resume); fi
    echo "$(date -Is) training R"
    python -u experiments/rope-v1/run.py "${args[@]}" >>"$out/R.log" 2>&1
fi
if [[ ! -s "$out/R.json" ]]; then
    python -u experiments/rope-v1/dev.py
fi
python experiments/count-v1/compare.py
echo "$(date -Is) DONE"
