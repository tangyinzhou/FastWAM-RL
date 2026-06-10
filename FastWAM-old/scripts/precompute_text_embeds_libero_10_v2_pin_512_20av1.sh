#!/usr/bin/env bash
set -euo pipefail

# Optional distributed precompute: first arg can be nproc_per_node.
# Usage:
#   bash scripts/precompute_text_embeds_libero_10_v2_pin_512_20av1.sh [nproc_per_node] [hydra_overrides...]

NPROC_PER_NODE="${1:-}"
if [[ -n "${NPROC_PER_NODE}" && "${NPROC_PER_NODE}" =~ ^[0-9]+$ ]]; then
  shift
  LAUNCH_PREFIX=(torchrun --standalone --nproc_per_node="${NPROC_PER_NODE}")
else
  LAUNCH_PREFIX=(python)
fi

DATASET_DIR="${LIBERO_DATASET_DIR:-./data/libero_10_v2_pin_lerobot_512_20av1}"
TEXT_CACHE_DIR="${LIBERO_TEXT_CACHE_DIR:-./data/text_embeds_cache/libero_10_v2_pin_lerobot_512_20av1}"
DEFAULT_TASK="${LIBERO_TASK:-libero_v2_auxhead_2cam224_1e-4_subtask_prompt}"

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

