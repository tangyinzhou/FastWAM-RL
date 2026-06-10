#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 1 ]]; then
  echo "Usage: $0 <cuda_visible_devices> [num_trials=50] [task_suite=libero_10] [task_id=0] [seed=42]"
  exit 1
fi

CUDA_DEVICES="$1"
NUM_TRIALS="${2:-50}"
TASK_SUITE="${3:-libero_10}"
TASK_ID="${4:-0}"
SEED="${5:-42}"

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

RUN_ROOT="$ROOT_DIR/evaluate_results/libero/joint_vs_action_only_$(date +%Y%m%d_%H%M%S)"
JOINT_DIR="$RUN_ROOT/joint_only"
ACTION_DIR="$RUN_ROOT/action_only"
ANALYSIS_DIR="$RUN_ROOT/analysis"
mkdir -p "$JOINT_DIR" "$ACTION_DIR" "$ANALYSIS_DIR"

COMMON_ARGS=(
  task=libero_uncond_2cam224_1e-4
  ckpt=./checkpoints/fastwam_release/libero_uncond_2cam224.pt
  gpu_id=0
  "seed=$SEED"
  "EVALUATION.task_suite_name=$TASK_SUITE"
  "EVALUATION.task_id=$TASK_ID"
  "EVALUATION.num_trials=$NUM_TRIALS"
  EVALUATION.dataset_stats_path=./checkpoints/fastwam_release/libero_uncond_2cam224_dataset_stats.json
  EVALUATION.visualize_future_video=false
  EVALUATION.compare_joint_action_diff=false
  EVALUATION.execute_both_actions_each_chunk=false
  EVALUATION.save_dual_action_chunk_images=false
  EVALUATION.record_policy_actions=true
)

echo "[1/3] Running joint-only eval..."
CUDA_VISIBLE_DEVICES="$CUDA_DEVICES" python experiments/libero/eval_libero_single.py \
  "${COMMON_ARGS[@]}" \
  EVALUATION.alternate_joint_infer=true \
  EVALUATION.joint_infer_chunks=1 \
  EVALUATION.action_only_infer_chunks=0 \
  "EVALUATION.output_dir=$JOINT_DIR"

echo "[2/3] Running action-only eval..."
CUDA_VISIBLE_DEVICES="$CUDA_DEVICES" python experiments/libero/eval_libero_single.py \
  "${COMMON_ARGS[@]}" \
  EVALUATION.alternate_joint_infer=false \
  "EVALUATION.output_dir=$ACTION_DIR"

echo "[3/3] Comparing and plotting mismatched trials..."
python experiments/libero/analyze_joint_action_only_diff_trials.py \
  --joint-results "$JOINT_DIR/$TASK_SUITE/gpu0_task${TASK_ID}_results.json" \
  --action-only-results "$ACTION_DIR/$TASK_SUITE/gpu0_task${TASK_ID}_results.json" \
  --output-dir "$ANALYSIS_DIR"

echo "Done."
echo "Run root: $RUN_ROOT"
echo "Summary: $ANALYSIS_DIR/mismatch_summary.json"
