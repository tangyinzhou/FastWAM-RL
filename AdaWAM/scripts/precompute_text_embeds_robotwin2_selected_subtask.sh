#!/usr/bin/env bash
set -euo pipefail

# Optional distributed precompute: first arg can be nproc_per_node.
# Usage:
#   bash scripts/precompute_text_embeds_robotwin2_selected_subtask.sh [nproc_per_node] [hydra_overrides...]

NPROC_PER_NODE="${1:-}"
if [[ -n "${NPROC_PER_NODE}" && "${NPROC_PER_NODE}" =~ ^[0-9]+$ ]]; then
  shift
  LAUNCH_PREFIX=(torchrun --standalone --nproc_per_node="${NPROC_PER_NODE}")
else
  LAUNCH_PREFIX=(python)
fi

export PATH="/workspace/tangyinzhou/FastWAM-RL/envs/fastwam/bin:$PATH"

DATASET_DIR="${ROBOTWIN_DATASET_DIR:-./data/robotwin2.0_selected}"
TEXT_CACHE_DIR="${ROBOTWIN_TEXT_CACHE_DIR:-./data/text_embeds_cache/robotwin2.0_selected_subtask}"
DEFAULT_TASK="${ROBOTWIN_TASK:-robotwin_selected_auxhead_3cam384_1e-4_subtask_prompt}"

if [[ ! -d "${DATASET_DIR}" ]]; then
  echo "Error: dataset directory not found: ${DATASET_DIR}" >&2
  exit 1
fi

EXTRA_ARGS=("$@")

"${LAUNCH_PREFIX[@]}" scripts/precompute_text_embeds.py \
  "task=${DEFAULT_TASK}" \
  "data.train.dataset_dirs=[${DATASET_DIR}]" \
  "data.train.text_embedding_cache_dir=${TEXT_CACHE_DIR}" \
  "${EXTRA_ARGS[@]}"
