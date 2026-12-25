#!/usr/bin/env bash
set -euo pipefail
source environment/activate.sh
export OMP_NUM_THREADS=2 HF_HUB_OFFLINE=1 WANDB_MODE=disabled
out=outputs/formal-v1
mkdir -p "$out"
exec 8>"$out/run.lock"
flock -n 8 || exit 1
exec >>"$out/queue.log" 2>&1
trap 'echo "$(date -Is) FAILED line=$LINENO"' ERR
date -Is
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
uv pip freeze >"$out/environment.txt"
sha256sum --quiet -c experiments/repro-v1/source.sha256
sha256sum --quiet -c experiments/formal-v1/source.sha256
sha256sum -c <<'EOF'
bf086660303cdcd609f8ea03808b47af910048f9d8a2c5df09fa53bd99abeac2  outputs/benchmark/rope-v1/hard/checkpoints/last.ckpt
da52729f5d7cc73138cb28e48a96820efa405af52663af3dd84e499995292f40  outputs/benchmark/rope-blank/hard/checkpoints/last.ckpt
EOF
for d in hard easy medium; do
    sudoku-data check --profile benchmark --difficulty "$d"
    cmp "data/benchmark/$d/manifest.json" "experiments/formal-v1/$d.manifest.json"
    for tag in R K; do
        key=$tag-$d
        name=rope-v1
        if [[ $tag == K ]]; then name=rope-blank; fi
        root=outputs/benchmark/$name/$d
        sha256sum --quiet -c experiments/formal-v1/source.sha256
        if [[ $d != hard && ! -s "$root/checkpoints/step-020000.ckpt" ]]; then
            args=(--profile benchmark --steps 20000 --micro-batch 256 --dev-size 64 --dev-every 1000 --log-every 10 --save-every 5000 --hourly-cny 2.68)
            if [[ -s "$root/checkpoints/last.ckpt" ]]; then args+=(--resume); fi
            echo "$(date -Is) train $key"
            python -u experiments/formal-v1/entry.py train "$tag" "$d" "${args[@]}" >>"$out/$key.train.log" 2>&1
        fi
        if [[ ! -s "$root/validation/result.json" ]]; then
            echo "$(date -Is) eval $key"
            python -u experiments/formal-v1/entry.py eval "$tag" "$d" >>"$out/$key.eval.log" 2>&1
        fi
        if [[ ! -s "$out/$key/$key.sha256" ]]; then
            python experiments/formal-v1/export.py "$tag" "$d"
        fi
        echo "$(date -Is) completed $key"
    done
done
echo "$(date -Is) DONE"
