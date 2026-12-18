#!/usr/bin/env bash
# Run either stage from the repository root. Point the configs at your own data.
set -eu
: "${BASE:?Set BASE to the original NavGPT3-8B directory}"
: "${RUNS:?Set RUNS to a new directory for your two rounds}"
case "${1:-}" in
  1) steps=9000; warmup=540; init=(--init-adapter "") ;;
  2) steps=3000; warmup=180
     init=(--init-adapter "$RUNS/round1/final")
     test -f "$RUNS/round1/final/action_head_fp32.safetensors" || {
       echo "Round 2 requires a complete first-round checkpoint." >&2
       exit 1
     } ;;
  *) echo "Usage: bash training/run.sh 1|2" >&2; exit 2 ;;
esac
config="${CONFIG_DIR:-training}/round$1.json"
out="$RUNS/round$1"
if test -e "$out"; then
  echo "Output directory exists: $out" >&2
  exit 1
fi
torchrun --standalone --nproc-per-node="${GPUS:-4}" -m h2e.train \
  --model-path "$BASE" --data-config "$config" --out "$out" \
  --steps "$steps" --warmup-steps "$warmup" --grad-accum 16 \
  --lr 0.0001 --head-lr 0.00002 --lora-r 16 --lora-alpha 32 \
  --lora-dropout 0.05 --max-sample-size 16 --num-workers 6 \
  --save-every 500 --log-every 5 --seed 20261029 \
  "${init[@]}"
