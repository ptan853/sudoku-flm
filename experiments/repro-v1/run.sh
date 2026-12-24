#!/usr/bin/env bash
# Run from the repository root with the frozen CUDA environment activated.
set -euo pipefail
log=outputs/repro-v1
mkdir -p "$log"
exec 9>"$log/run.lock"
flock -n 9 || exit 1
exec > >(tee -a "$log/queue.log") 2>&1
trap 'echo "$(date -Is) FAILED line=$LINENO"' ERR
export OMP_NUM_THREADS=2 HF_HUB_OFFLINE=1 WANDB_MODE=disabled
date -Is
python -V
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
uv pip freeze >"$log/environment.txt"
for d in easy medium hard; do
  root=outputs/benchmark/repro-v1/$d
  sha256sum --quiet -c experiments/repro-v1/source.sha256
  sudoku-data check --profile benchmark --difficulty "$d"
  if [[ ! -e "$log/$d.manifest.json" ]]; then
    cp "data/benchmark/$d/manifest.json" "$log/$d.manifest.json"
  fi
  cmp "data/benchmark/$d/manifest.json" "$log/$d.manifest.json"
  if [[ ! -e "$root/validation/result.json" ]]; then
    args=(--profile benchmark --run repro-v1 --difficulty "$d" --steps 20000
      --micro-batch 256 --dev-size 64 --dev-every 1000 --log-every 10
      --save-every 5000 --hourly-cny 2.68)
    if [[ -e "$root/checkpoints/last.ckpt" ]]; then
      args+=(--resume)
    fi
    if [[ ! -e "$root/checkpoints/step-020000.ckpt" ]]; then
      echo "$(date -Is) train $d ${args[*]}"
      python -u -m sudoku_flm.train "${args[@]}" >>"$log/$d.train.log" 2>&1
    fi
    echo "$(date -Is) eval $d"
    sha256sum --quiet -c experiments/repro-v1/source.sha256
    python -u -m sudoku_flm.final_eval --difficulty "$d" --run repro-v1 >>"$log/$d.eval.log" 2>&1
  fi
  cat "$root/validation/result.json"
  echo "$(date -Is) completed $d"
done
echo "$(date -Is) DONE"
