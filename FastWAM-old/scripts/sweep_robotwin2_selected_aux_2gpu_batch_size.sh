#!/usr/bin/env bash
set -euo pipefail

# Smoke-test the largest per-GPU micro batch size on physical GPUs 0,1.
# Usage:
#   bash scripts/sweep_robotwin2_selected_aux_2gpu_batch_size.sh [batch_sizes...]
# Example:
#   bash scripts/sweep_robotwin2_selected_aux_2gpu_batch_size.sh 1 2 4

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1}"
export FASTWAM_VIDEO_BACKEND="${FASTWAM_VIDEO_BACKEND:-ffmpeg}"
export PYTORCH_ALLOC_CONF="${PYTORCH_ALLOC_CONF:-expandable_segments:True}"

BATCH_SIZES=("$@")
if [[ ${#BATCH_SIZES[@]} -eq 0 ]]; then
  BATCH_SIZES=(1 2 4 8)
fi

for bs in "${BATCH_SIZES[@]}"; do
  echo "[batch-sweep] testing per-GPU batch_size=${bs}"
  if ROBOTWIN_BATCH_SIZE="${bs}" ROBOTWIN_GRAD_ACCUM=1 \
    bash scripts/train_robotwin2_selected_aux_3cam384_gpus_0_1.sh \
      "max_steps=1" \
      "save_every=999999" \
      "eval_every=999999" \
      "save_final_checkpoint=false" \
      "wandb.enabled=false" \
      "num_workers=2" \
      "output_dir=./runs/batch_sweep_robotwin2_selected_aux/bs_${bs}"; then
    echo "[batch-sweep] batch_size=${bs} OK"
  else
    echo "[batch-sweep] batch_size=${bs} FAILED"
    exit 1
  fi
done
