#!/usr/bin/env bash
set -euo pipefail

HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8000}"
API_KEY="${API_KEY:-}"
MODEL_PATH="${MODEL_PATH:-/workspace/tangyinzhou/FastWAM-RL/AdaWAM/checkpoints/Qwen/Qwen3.5-0.8B}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-Qwen3.5-0.8B}"
DTYPE="${DTYPE:-bfloat16}"
GPU_UTIL="${GPU_UTIL:-0.9}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-8192}"

if [[ ! -d "${MODEL_PATH}" ]]; then
  echo "Model path does not exist: ${MODEL_PATH}" >&2
  exit 1
fi

CMD=(
  python -m vllm.entrypoints.openai.api_server
  --host "${HOST}"
  --port "${PORT}"
  --model "${MODEL_PATH}"
  --served-model-name "${SERVED_MODEL_NAME}"
  --dtype "${DTYPE}"
  --gpu-memory-utilization "${GPU_UTIL}"
  --max-model-len "${MAX_MODEL_LEN}"
  --trust-remote-code
)

if [[ -n "${API_KEY}" ]]; then
  CMD+=(--api-key "${API_KEY}")
fi

echo "Starting vLLM Qwen service..."
echo "base_url: http://${HOST}:${PORT}/v1"
echo "model_path: ${MODEL_PATH}"
echo "served_model_name: ${SERVED_MODEL_NAME}"
exec "${CMD[@]}"
