#!/usr/bin/env bash
set -euo pipefail
source environment/activate.sh
export OMP_NUM_THREADS=2 HF_HUB_OFFLINE=1 WANDB_MODE=disabled
out=outputs/time-strat
mkdir -p "$out"
exec 7>"$out/run.lock"
flock -n 7 || exit 1
exec >>"$out/queue.log" 2>&1
trap 'echo "$(date -Is) FAILED line=$LINENO"' ERR
date -Is
sha256sum --quiet -c experiments/repro-v1/source.sha256
sha256sum --quiet -c experiments/time-strat/source.sha256
uv pip freeze >"$out/environment.txt"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
for d in hard medium easy; do
    cmp "data/benchmark/$d/manifest.json" "experiments/formal-v1/$d.manifest.json"
    sudoku-data check --profile benchmark --difficulty "$d"
done
for d in hard medium easy; do
    root=outputs/benchmark/time-strat/$d
    opts=()
    if [[ -s "$root/checkpoints/last.ckpt" ]]; then opts+=(--resume); fi
    if [[ ! -s "$root/checkpoints/step-020000.ckpt" ]]; then
        echo "$(date -Is) train $d"
        python -u experiments/time-strat/entry.py train --profile benchmark --difficulty "$d" --hourly-cny 2.68 --steps 20000 --micro-batch 256 --dev-size 64 --dev-every 1000 --log-every 10 --save-every 5000 "${opts[@]}" >>"$out/$d.train.log" 2>&1
    fi
    if [[ ! -s "$root/validation/result.json" ]]; then
        echo "$(date -Is) eval $d"
        python -u experiments/time-strat/entry.py eval --difficulty "$d" >>"$out/$d.eval.log" 2>&1
    fi
    cat "$root/validation/result.json"
    tar -czf "$out/S-$d.tar.gz" "$root"/{metrics.csv,run.json,cost.json,config.yaml,validation/result.json,validation/predictions.json} "$out/$d.train.log" "$out/$d.eval.log"
    (cd "$out"; sha256sum "S-$d.tar.gz" >"S-$d.sha256")
done
echo "$(date -Is) DONE"
