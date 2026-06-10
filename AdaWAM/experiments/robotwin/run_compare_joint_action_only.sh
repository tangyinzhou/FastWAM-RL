#!/bin/bash
# run_compare_joint_action_only.sh
# 使用 interleave 模式（每个 episode 先跑 joint 再跑 action_only，然后进入下一个 episode），
# 最大限度减少 SAPIEN 物理状态在两次执行之间的分叉，最后自动做差异对比分析。
#
# 用法（直接改下方配置区，或用环境变量覆盖）：
#   bash experiments/robotwin/run_compare_joint_action_only.sh
#
# 也可以用命令行参数覆盖：
#   TASK_NAME=click_alarmclock EVAL_NUM_EPISODES=50 \
#     bash experiments/robotwin/run_compare_joint_action_only.sh

set -euo pipefail

# ==============================================================
# 配置区（按需修改）
# ==============================================================
TASK="${TASK:-robotwin_uncond_3cam_384_1e-4}"
CKPT="${CKPT:-./checkpoints/fastwam_release/robotwin_uncond_3cam_384.pt}"
DATASET_STATS="${DATASET_STATS:-./checkpoints/fastwam_release/robotwin_uncond_3cam_384_dataset_stats.json}"
TASK_NAME="${TASK_NAME:-stack_bowls_three}"
TASK_CONFIG="${TASK_CONFIG:-demo_clean}"
EVAL_NUM_EPISODES="${EVAL_NUM_EPISODES:-100}"
SEED="${SEED:-42}"
GPU_ID="${GPU_ID:-0}"
STEP_LIM_OVERRIDE="${STEP_LIM_OVERRIDE:-700}"
# 本次对比的根目录；joint_only / action_only / analysis 子目录将建在此处
RUN_ROOT="${RUN_ROOT:-/workspace/tangyinzhou/FastWAM-RL/AdaWAM/runs/compare_$(date +%Y%m%d)_${TASK_NAME}}"

# DiffSynth 本地模型路径（避免 modelscope 锁）
export DIFFSYNTH_SKIP_DOWNLOAD="${DIFFSYNTH_SKIP_DOWNLOAD:-true}"
export DIFFSYNTH_MODEL_BASE_PATH="${DIFFSYNTH_MODEL_BASE_PATH:-/workspace/tangyinzhou/FastWAM-RL/AdaWAM/checkpoints}"

# ==============================================================
# 路径推导（一般不需要改）
# ==============================================================
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

# 与 eval_robotwin_single.py 中 _resolve_ckpt_tag 保持一致：取文件 stem
CKPT_STEM="$(basename "${CKPT}")"
CKPT_TAG="${CKPT_STEM%.pt}"

JOINT_OUTPUT_DIR="${RUN_ROOT}/joint_only"
ACTION_OUTPUT_DIR="${RUN_ROOT}/action_only"

# eval_robotwin_single.py 会把结果写到
#   evaluate_results/robotwin/<ckpt_tag>/<run_ts_last_component>/<task_name>/
# 这里 run_ts_last_component = joint_only / action_only
JOINT_RESULT_DIR="${PROJECT_ROOT}/evaluate_results/robotwin/${CKPT_TAG}/joint_only/${TASK_NAME}"
ACTION_RESULT_DIR="${PROJECT_ROOT}/evaluate_results/robotwin/${CKPT_TAG}/action_only/${TASK_NAME}"
ANALYSIS_DIR="${PROJECT_ROOT}/evaluate_results/robotwin/${CKPT_TAG}/analysis_${TASK_NAME}"

# ==============================================================
# 打印配置摘要
# ==============================================================
echo "============================================================"
echo "  compare_joint_action_only  [interleave mode]"
echo "------------------------------------------------------------"
echo "  TASK            : ${TASK}"
echo "  CKPT            : ${CKPT}"
echo "  CKPT_TAG        : ${CKPT_TAG}"
echo "  TASK_NAME       : ${TASK_NAME}"
echo "  TASK_CONFIG     : ${TASK_CONFIG}"
echo "  EPISODES        : ${EVAL_NUM_EPISODES}"
echo "  SEED            : ${SEED}"
echo "  GPU_ID          : ${GPU_ID}"
echo "  STEP_LIM        : ${STEP_LIM_OVERRIDE}"
echo "  RUN_ROOT        : ${RUN_ROOT}"
echo "  JOINT_RESULT    : ${JOINT_RESULT_DIR}"
echo "  ACTION_RESULT   : ${ACTION_RESULT_DIR}"
echo "  ANALYSIS        : ${ANALYSIS_DIR}"
echo "  Mode: interleave=true (joint then action_only per episode)"
echo "============================================================"

# ==============================================================
# 第 1 步：interleave 模式下单次调用同时完成 joint + action_only
# ==============================================================
echo ""
echo "[1/2] ===== interleaved joint + action_only evaluation ====="
python "${SCRIPT_DIR}/eval_robotwin_single.py" \
    task="${TASK}" \
    ckpt="${CKPT}" \
    gpu_id="${GPU_ID}" \
    seed="${SEED}" \
    EVALUATION.task_name="${TASK_NAME}" \
    EVALUATION.task_config="${TASK_CONFIG}" \
    EVALUATION.eval_num_episodes="${EVAL_NUM_EPISODES}" \
    EVALUATION.record_policy_actions=true \
    EVALUATION.interleave_joint_action=true \
    EVALUATION.output_dir="${JOINT_OUTPUT_DIR}" \
    EVALUATION.action_only_output_dir="${ACTION_OUTPUT_DIR}" \
    EVALUATION.dataset_stats_path="${DATASET_STATS}" \
    EVALUATION.step_lim_override="${STEP_LIM_OVERRIDE}"
echo "[1/2] interleaved evaluation done."

# ==============================================================
# 第 2 步：对比分析
# ==============================================================
echo ""
echo "[2/2] ===== comparison analysis ====="
python "${SCRIPT_DIR}/analyze_joint_action_only_diff_trials.py" \
    --joint-run-dir "${JOINT_RESULT_DIR}" \
    --action-only-run-dir "${ACTION_RESULT_DIR}" \
    --output-dir "${ANALYSIS_DIR}"
echo "[2/2] analysis done."

# ==============================================================
# 完成
# ==============================================================
echo ""
echo "============================================================"
echo "All done!"
echo "  Joint result    : ${JOINT_RESULT_DIR}"
echo "  Action result   : ${ACTION_RESULT_DIR}"
echo "  Analysis output : ${ANALYSIS_DIR}"
echo "  mismatch_summary: ${ANALYSIS_DIR}/mismatch_summary.json"
echo "============================================================"
