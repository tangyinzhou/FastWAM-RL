#!/usr/bin/env bash
set -euo pipefail

NPROC_PER_NODE="${1:?Usage: bash scripts/train_libero_10_v2_pin_512_20av1.sh <nproc_per_node> [hydra_overrides...]}"
shift
export PATH="/workspace/tangyinzhou/FastWAM-RL/envs/fastwam/bin:$PATH"
# New LIBERO dataset (override via env if needed).
DATASET_DIR="${LIBERO_DATASET_DIR:-./data/libero_10_v2_pin_lerobot_512_20av1}"
TEXT_CACHE_DIR="${LIBERO_TEXT_CACHE_DIR:-./data/text_embeds_cache/libero_10_v2_pin_lerobot_512_20av1}"

# Default to the subtask-prompt task config.
DEFAULT_TASK="${LIBERO_TASK:-libero_v2_auxhead_2cam224_1e-4_subtask_prompt}"

if [[ ! -d "${DATASET_DIR}" ]]; then
  echo "Error: dataset directory not found: ${DATASET_DIR}" >&2
  exit 1
fi

EXTRA_ARGS=("$@")

bash scripts/train_zero1.sh "${NPROC_PER_NODE}" \
  "task=${DEFAULT_TASK}" \
  "data.train.dataset_dirs=[${DATASET_DIR}]" \
  "data.train.text_embedding_cache_dir=${TEXT_CACHE_DIR}" \
  "train_aux_head_with_backbone=false" \
  "eval_mode=random_single" \
  "max_steps=100000" \
  "save_every=1000" \
  "eval_every=200" \
  "model.aux_head.enabled=false" \
  "wandb.enabled=true" \
  "wandb.project=fast-wam" \
  "wandb.name=libero_v2_auxhead_2cam224_1e-4_wb" \
  "wandb.mode=online" \
  "${EXTRA_ARGS[@]}"

