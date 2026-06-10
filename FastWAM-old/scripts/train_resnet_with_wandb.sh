#!/bin/bash
# 带WandB的8卡训练启动脚本（推荐）

# ============ 基础配置 ============
DATASET_DIR="${DATASET_DIR:-./data/libero_10_v2_pin_lerobot_512_20av1}"
OUTPUT_DIR="${OUTPUT_DIR:-./runs/vit_subtask_8gpu_wandb}"
TASK_FILTER="${TASK_FILTER:'pick up the book and place it in the back compartment of the caddy'}"

# ============ 模型配置 ============
MODEL_TYPE="${MODEL_TYPE:-vit}"
MODEL_VARIANT="${MODEL_VARIANT:-vit_b_16}"

# ============ 训练配置 ============
NUM_GPUS="${NUM_GPUS:-8}"
BATCH_SIZE="${BATCH_SIZE:-640}"   # ViT需要更小的batch size
EPOCHS="${EPOCHS:-5000}"
LR="${LR:-3e-4}"                 # ViT需要更大的学习率

# ============ 其他参数 ============
IMAGE_SIZE="${IMAGE_SIZE:-224}"
NUM_WORKERS="${NUM_WORKERS:-4}"
FRAME_STRIDE="${FRAME_STRIDE:-1}"       # 帧采样间隔（1=使用所有帧）
VAL_RATIO="${VAL_RATIO:-0.1}"
SAVE_FREQUENCY="${SAVE_FREQUENCY:-200}" # 每100个epoch保存一次

# ============ WandB配置 ============
WANDB_ENABLED="${WANDB_ENABLED:-true}"
WANDB_PROJECT="${WANDB_PROJECT:-resnet-subtask-classifier}"
WANDB_RUN_NAME="${WANDB_RUN_NAME:-}"
WANDB_MODE="${WANDB_MODE:-online}"

# 生成描述性的运行名称（如果未指定）
if [ -z "$WANDB_RUN_NAME" ]; then
    WANDB_RUN_NAME="${MODEL_TYPE}-${MODEL_VARIANT}-batch${BATCH_SIZE}"
    [ ! -z "$TASK_FILTER" ] && WANDB_RUN_NAME="${WANDB_RUN_NAME}-$(echo $TASK_FILTER | head -c 20)"
    WANDB_RUN_NAME="${WANDB_RUN_NAME}-$(date +%Y%m%d-%H%M%S)"
fi

# ============ 检查GPU ============
echo "========================================="
echo "  WandB集成 - ViT子任务分类器"
echo "========================================="
echo ""
echo "训练配置:"
echo "  GPU数量: $NUM_GPUS"
echo "  Batch Size: $BATCH_SIZE"
echo "  Epochs: $EPOCHS"
echo "  学习率: $LR"
echo "  模型: $MODEL_TYPE ($MODEL_VARIANT)"
echo ""
echo "WandB配置:"
echo "  启用WandB: $WANDB_ENABLED"
echo "  项目名称: $WANDB_PROJECT"
echo "  运行名称: $WANDB_RUN_NAME"
echo "  运行模式: $WANDB_MODE"
echo ""

# 检查GPU
if [ -z "$CUDA_VISIBLE_DEVICES" ]; then
    if command -v nvidia-smi &> /dev/null; then
        GPU_COUNT=$(nvidia-smi --list-gpus | wc -l)
        if [ $GPU_COUNT -lt $NUM_GPUS ]; then
            NUM_GPUS=$GPU_COUNT
        fi
        echo "检测到 $GPU_COUNT 个GPU，使用 $NUM_GPUS 个"
    fi
fi

BATCH_SIZE_PER_GPU=$((BATCH_SIZE / NUM_GPUS))
echo "批次大小: total=$BATCH_SIZE, per_gpu=$BATCH_SIZE_PER_GPU"
echo ""

# 创建输出目录
mkdir -p "$OUTPUT_DIR"

# 保存完整配置
cat > "$OUTPUT_DIR/train_config.txt" << EOF
训练配置（带WandB）:
========================================
时间: $(date)

基本信息:
----------------------------------------
数据集目录: $DATASET_DIR
输出目录: $OUTPUT_DIR
任务筛选: ${TASK_FILTER:-"全部任务"}

训练配置:
----------------------------------------
GPU数量: $NUM_GPUS
模型: $RESNET_VARIANT
总batch size: $BATCH_SIZE
每GPU batch size: $BATCH_SIZE_PER_GPU
训练轮数: $EPOCHS
学习率: $LR
图像大小: ${IMAGE_SIZE}x${IMAGE_SIZE}
Worker数: 每GPU $NUM_WORKERS

WandB配置:
----------------------------------------
启用: $WANDB_ENABLED
项目: $WANDB_PROJECT
运行名称: $WANDB_RUN_NAME
模式: $WANDB_MODE

数据配置:
----------------------------------------
帧采样间隔: $FRAME_STRIDE
验证集比例: $VAL_RATIO
保存频率: 每${SAVE_FREQUENCY}个epoch
========================================
EOF

echo "启动训练..."
echo "查看WandB: https://wandb.ai/$WANDB_PROJECT"
echo ""

# 启动训练
torchrun \
    --nnodes=1 \
    --nproc_per_node=$NUM_GPUS \
    --master_port=29500 \
    scripts/train_resnet_subtask_classifier.py \
    --dataset-dir "$DATASET_DIR" \
    --output-dir "$OUTPUT_DIR" \
    --task-filter "$TASK_FILTER" \
    --model-type "$MODEL_TYPE" \
    --model-variant "$MODEL_VARIANT" \
    --batch-size "$BATCH_SIZE" \
    --epochs "$EPOCHS" \
    --lr "$LR" \
    --weight-decay 1e-4 \
    --image-size "$IMAGE_SIZE" \
    --frame-stride "$FRAME_STRIDE" \
    --val-ratio "$VAL_RATIO" \
    --num-gpus $NUM_GPUS \
    --save-frequency "$SAVE_FREQUENCY" \
    --num-workers "$NUM_WORKERS" \
    --pretrained \
    --pin-memory \
    --wandb-enabled \
    --wandb-project "$WANDB_PROJECT" \
    --wandb-name "$WANDB_RUN_NAME" \
    --wandb-mode "$WANDB_MODE"

EXIT_CODE=$?

echo ""
echo "========================================="
if [ $EXIT_CODE -eq 0 ]; then
    echo "训练完成！"
    echo "输出目录: $OUTPUT_DIR"
    echo "WandB: https://wandb.ai/$WANDB_PROJECT"
    ls -lh "$OUTPUT_DIR"/*.pt 2>/dev/null || true
else
    echo "训练失败，退出码: $EXIT_CODE"
fi
echo "========================================="

exit $EXIT_CODE
