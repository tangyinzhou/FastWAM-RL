#!/usr/bin/env bash
set -euo pipefail

SPLIT_FRAME=${1:-150}

RUN_ROOT=${RUN_ROOT:-./evaluate_results/libero/original_dynamic_task_split${SPLIT_FRAME}_$(date +%Y%m%d_%H%M%S)}
mkdir -p "$RUN_ROOT"

TASK_BEFORE="put both the alphabet soup and the tomato sauce in the basket"
TASK_AFTER="put both the cream cheese box and the butter in the basket"
TARGET_TASK="put both the alphabet soup and the butter in the basket"

CUDA_VISIBLE_DEVICES=7 python experiments/libero/eval_libero_single.py \
  task=libero_v2_auxhead_2cam224_1e-4 \
  ckpt=./runs/libero_v2_auxhead_2cam224_1e-4/2026-05-22_03-01-47/checkpoints/weights/step_001000.pt \
  gpu_id=0 \
  seed=42 \
  EVALUATION.task_suite_name=libero_10 \
  EVALUATION.task_id=0 \
  EVALUATION.num_trials=1 \
  EVALUATION.dataset_stats_path=./runs/libero_v2_auxhead_2cam224_1e-4/2026-05-22_03-01-47/dataset_stats.json \
  EVALUATION.task_description_override="'${TARGET_TASK}'" \
  EVALUATION.task_description_frame_schedule="'0:${TASK_BEFORE}||${SPLIT_FRAME}:${TASK_AFTER}'" \
  EVALUATION.visualize_future_video=false \
  EVALUATION.compare_joint_action_diff=false \
  EVALUATION.execute_both_actions_each_chunk=false \
  EVALUATION.record_policy_actions=true \
  EVALUATION.alternate_joint_infer=true \
  EVALUATION.joint_infer_chunks=1 \
  EVALUATION.action_only_infer_chunks=0 \
  EVALUATION.flip_gripper_action=true \
  EVALUATION.video_fps=5 \
  EVALUATION.prediction_video_fps=5 \
  EVALUATION.dual_action_chunk_video_fps=5 \
  EVALUATION.output_dir="$RUN_ROOT" \
  2>&1 | tee "$RUN_ROOT/eval.log"