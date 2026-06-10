#!/usr/bin/env bash
set -euo pipefail

NPROC_PER_NODE="${1:?Usage: bash scripts/train_robotwin2_selected_aux_3cam384.sh <nproc_per_node> [hydra_overrides...]}"
shift

export PATH="/workspace/tangyinzhou/FastWAM-RL/envs/fastwam/bin:$PATH"

DATASET_DIR="${ROBOTWIN_DATASET_DIR:-./data/robotwin2.0_selected}"
TEXT_CACHE_DIR="${ROBOTWIN_TEXT_CACHE_DIR:-./data/text_embeds_cache/robotwin2.0_selected_subtask}"
NORM_STATS="${ROBOTWIN_NORM_STATS:-./data/robotwin2.0/dataset_stats.json}"
DEFAULT_TASK="${ROBOTWIN_TASK:-robotwin_selected_auxhead_3cam384_1e-4_subtask_prompt}"

if [[ ! -d "${DATASET_DIR}" ]]; then
  echo "Error: dataset directory not found: ${DATASET_DIR}" >&2
  exit 1
fi
if [[ ! -f "${NORM_STATS}" ]]; then
  echo "Error: normalization stats file not found: ${NORM_STATS}" >&2
  exit 1
fi
if [[ ! -d "${TEXT_CACHE_DIR}" ]]; then
  echo "Error: text embedding cache directory not found: ${TEXT_CACHE_DIR}" >&2
  echo "Run scripts/precompute_text_embeds_robotwin2_selected_subtask.sh first." >&2
  exit 1
fi

EXTRA_ARGS=("$@")

bash scripts/train_zero1.sh "${NPROC_PER_NODE}" \
  "task=${DEFAULT_TASK}" \
  "data.train.dataset_dirs=[${DATASET_DIR}]" \
  "data.train.text_embedding_cache_dir=${TEXT_CACHE_DIR}" \
  "data.train.pretrained_norm_stats=${NORM_STATS}" \
  "train_aux_head_with_backbone=true" \
  "model.aux_head.enabled=true" \
  "model.aux_head.lambda_is_fine=0.05" \
  "model.aux_head.lambda_is_subtask_first_frame=0.02" \
  "eval_mode=random_single" \
  "wandb.enabled=true" \
  "wandb.project=fast-wam" \
  "wandb.name=${DEFAULT_TASK}" \
  "wandb.mode=online" \
  "${EXTRA_ARGS[@]}"
