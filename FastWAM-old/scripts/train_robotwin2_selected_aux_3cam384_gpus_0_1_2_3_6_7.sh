#!/usr/bin/env bash
set -euo pipefail

# Train Robotwin selected aux joint model on physical GPUs 0,1,2,3,6,7.
# Usage:
#   bash scripts/train_robotwin2_selected_aux_3cam384_gpus_0_1_2_3_6_7.sh [hydra_overrides...]

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,6,7}"
export FASTWAM_VIDEO_BACKEND="${FASTWAM_VIDEO_BACKEND:-ffmpeg}"
export PYTORCH_ALLOC_CONF="${PYTORCH_ALLOC_CONF:-expandable_segments:True}"
NPROC_PER_NODE=6

bash scripts/train_robotwin2_selected_aux_3cam384.sh "${NPROC_PER_NODE}" \
  "batch_size=${ROBOTWIN_BATCH_SIZE:-1}" \
  "gradient_accumulation_steps=${ROBOTWIN_GRAD_ACCUM:-16}" \
  "$@"
