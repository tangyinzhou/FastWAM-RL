#!/usr/bin/env bash
set -euo pipefail

# Train Robotwin selected aux joint model on 8 GPUs with per-GPU batch_size=16.
# Usage:
#   bash scripts/train_robotwin2_selected_aux_3cam384_8gpu_bs16_wandb.sh [hydra_overrides...]
#
# Optional:
#   ROBOTWIN_GRAD_ACCUM=2 bash scripts/train_robotwin2_selected_aux_3cam384_8gpu_bs16_wandb.sh

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
export FASTWAM_VIDEO_BACKEND="${FASTWAM_VIDEO_BACKEND:-ffmpeg}"
export PYTORCH_ALLOC_CONF="${PYTORCH_ALLOC_CONF:-expandable_segments:True}"

NPROC_PER_NODE=8
PER_GPU_BATCH_SIZE=16
GRAD_ACCUM="${ROBOTWIN_GRAD_ACCUM:-1}"

bash scripts/train_robotwin2_selected_aux_3cam384.sh "${NPROC_PER_NODE}" \
  "batch_size=${PER_GPU_BATCH_SIZE}" \
  "gradient_accumulation_steps=${GRAD_ACCUM}" \
  "wandb.enabled=true" \
  "wandb.project=fast-wam" \
  "wandb.name=robotwin_selected_auxhead_3cam384_8gpu_bs16" \
  "wandb.mode=online" \
  "$@"
