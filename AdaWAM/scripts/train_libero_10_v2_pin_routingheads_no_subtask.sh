#!/usr/bin/env bash
set -euo pipefail

NPROC_PER_NODE="${1:?Usage: bash scripts/train_libero_10_v2_pin_routingheads_no_subtask.sh <nproc_per_node> <backbone_weights.pt> [hydra_overrides...]}"
BACKBONE_CKPT="${2:?Usage: bash scripts/train_libero_10_v2_pin_routingheads_no_subtask.sh <nproc_per_node> <backbone_weights.pt> [hydra_overrides...]}"
shift 2

export WANDB_API_KEY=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
export PATH="/workspace/tangyinzhou/FastWAM-RL/envs/fastwam/bin:$PATH"
export FASTWAM_VIDEO_BACKEND="${FASTWAM_VIDEO_BACKEND:-ffmpeg}"

DATASET_DIR="${LIBERO_DATASET_DIR:-./data/libero_10_v2_pin_lerobot_512_20av1}"
TEXT_CACHE_DIR="${LIBERO_TEXT_CACHE_DIR:-./data/text_embeds_cache/libero_10_v2_pin_lerobot_512_20av1_no_subtask}"
DEFAULT_TASK="${LIBERO_TASK:-libero_v2_routingheads_2cam224_1e-4_no_subtask_prompt}"
export RUNS_ROOT="${FASTWAM_RL_OUTPUT_ROOT:-./runs}"

if [[ ! -d "${DATASET_DIR}" ]]; then
  echo "Error: dataset directory not found: ${DATASET_DIR}" >&2
  exit 1
fi

if [[ ! -d "${TEXT_CACHE_DIR}" ]]; then
  echo "Error: text embedding cache directory not found: ${TEXT_CACHE_DIR}" >&2
  echo "Hint: precompute no-subtask text embeddings for task=${DEFAULT_TASK} first." >&2
  exit 1
fi

if [[ ! -f "${BACKBONE_CKPT}" ]]; then
  echo "Error: backbone checkpoint not found: ${BACKBONE_CKPT}" >&2
  exit 1
fi

mkdir -p "${RUNS_ROOT}"

EXTRA_ARGS=("$@")

bash scripts/train_zero1.sh "${NPROC_PER_NODE}" \
  "task=${DEFAULT_TASK}" \
  "data.train.dataset_dirs=[${DATASET_DIR}]" \
  "data.train.text_embedding_cache_dir=${TEXT_CACHE_DIR}" \
  "data.train.video_backend=${FASTWAM_VIDEO_BACKEND}" \
  "data.train.use_reasoning_heads=true" \
  "data.train.prompt_require_subtask=false" \
  "train_routing_head_only=true" \
  "train_aux_head_only=false" \
  "train_aux_head_with_backbone=false" \
  "train_full_model=false" \
  "model.aux_head.enabled=false" \
  "model.routing_heads.enabled=true" \
  "model.routing_heads.train_only=true" \
  "model.routing_heads.use_for_inference=false" \
  "resume=${BACKBONE_CKPT}" \
  "num_workers=2" \
  "max_steps=100000" \
  "save_every=1000" \
  "eval_every=200" \
  "wandb.enabled=true" \
  "wandb.project=fast-wam" \
  "wandb.name=libero_v2_routingheads_2cam224_no_subtask" \
  "wandb.mode=online" \
  "${EXTRA_ARGS[@]}"

