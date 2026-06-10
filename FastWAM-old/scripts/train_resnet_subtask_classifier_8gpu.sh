#!/bin/bash
# 专门用于8卡分布式训练的启动脚本（使用torchrun）

# ============ 8卡训练配置 ============
DATASET_DIR="${DATASET_DIR:-./data/libero_10_v2_pin_lerobot_512_20av1}"
OUTPUT_DIR="${OUTPUT_DIR:-./runs/vit_subtask_classifier_8gpu}"
TASK_FILTER="${TASK_FILTER:-}"

# ViT模型配置
MODEL_TYPE="${MODEL_TYPE:-vit}"
MODEL_VARIANT="${MODEL_VARIANT:-vit_b_16}"
RESNET_VARIANT="${RESNET_VARIANT:-}"  # 保留兼容性

# 大batch size配置（适合8卡训练）
NUM_GPUS="${NUM_GPUS:-8}"
BATCH_SIZE="${BATCH_SIZE:-64}"            # ViT需要更小的batch size (8卡 x 8)
EPOCHS="${EPOCHS:-50}"
LR="${LR:-3e-4}"                         # ViT需要更大的学习率

# 其他参数
IMAGE_SIZE="${IMAGE_SIZE:-224}"
NUM_WORKERS="${NUM_WORKERS:-4}"           # 每GPU 4个worker（避免过多导致资源竞争）
FRAME_STRIDE="${FRAME_STRIDE:-1}"         # 帧采样间隔（1=使用所有帧）
VAL_RATIO="${VAL_RATIO:-0.1}"
SAVE_FREQUENCY="${SAVE_FREQUENCY:-100}"   # 每100个epoch保存一次

# WandB配置
WANDB_ENABLED="${WANDB_ENABLED:-true}"   # 是否启用wandb
WANDB_PROJECT="${WANDB_PROJECT:-vit-subtask-classifier}"  # 项目名称
WANDB_RUN_NAME="${WANDB_RUN_NAME:-}"      # 运行名称（默认自动生成）
WANDB_MODE="${WANDB_MODE:-online}"        # online/offline/disabled

# 可选：指定GPU
# export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7

# ============ 检查GPU ============
echo "检查GPU可用性..."
if [ -z "$CUDA_VISIBLE_DEVICES" ]; then
    if command -v nvidia-smi &> /dev/null; then
        GPU_COUNT=$(nvidia-smi --list-gpus | wc -l)
        echo "检测到 $GPU_COUNT 个GPU"
        if [ $GPU_COUNT -lt $NUM_GPUS ]; then
            echo "警告: 只检测到 $GPU_COUNT 个GPU，但配置为使用 $NUM_GPUS 个"
            echo "自动调整为使用 $GPU_COUNT 个GPU"
            NUM_GPUS=$GPU_COUNT
        fi
    else
        echo "错误: 未找到nvidia-smi，请确保NVIDIA驱动已安装"
        exit 1
    fi
else
    GPU_COUNT=$(echo $CUDA_VISIBLE_DEVICES | tr ',' '\n' | wc -l)
    NUM_GPUS=$GPU_COUNT
    echo "使用指定的GPU: $CUDA_VISIBLE_DEVICES (共$NUM_GPUS个)"
fi

BATCH_SIZE_PER_GPU=$((BATCH_SIZE / NUM_GPUS))
echo "训练配置: $NUM_GPUS GPU x batch_size_per_gpu=$BATCH_SIZE_PER_GPU = total_batch_size=$BATCH_SIZE"

# ============ 创建输出目录 ============
mkdir -p "$OUTPUT_DIR"

# 保存训练配置
cat > "$OUTPUT_DIR/train_config.txt" << EOF
8卡分布式训练配置:
========================================
时间: $(date)
数据集目录: $DATASET_DIR
输出目录: $OUTPUT_DIR
任务筛选: ${TASK_FILTER:-"全部任务"}

分布式训练配置:
----------------------------------------
GPU数量: $NUM_GPUS
使用GPU: ${CUDA_VISIBLE_DEVICES:-"所有可用GPU"}
分布式后端: nccl
总batch size: $BATCH_SIZE
每GPU batch size: $BATCH_SIZE_PER_GPU
数据加载线程数: 每GPU $NUM_WORKERS (总计 $((NUM_GPUS * NUM_WORKERS)))

模型配置:
----------------------------------------
模型类型: $MODEL_TYPE
模型变体: $MODEL_VARIANT
使用预训练权重: 是

训练配置:
----------------------------------------
训练轮数: $EPOCHS
学习率: $LR
权重衰减: 1e-4
图像大小: ${IMAGE_SIZE}x${IMAGE_SIZE}
帧采样间隔: $FRAME_STRIDE
验证集比例: $VAL_RATIO
保存频率: 每${SAVE_FREQUENCY}个epoch
Pin Memory: 启用
========================================
EOF

echo ""
echo "========================================"
echo "  8卡分布式训练 - ResNet子任务分类器"
echo "========================================"
cat "$OUTPUT_DIR/train_config.txt"
echo ""

# ============ 使用torchrun启动 ============
echo "使用torchrun启动分布式训练..."
echo ""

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
    --wandb-enabled$([ "$WANDB_ENABLED" == "true" ] && echo "" || echo "") \
    --wandb-project "$WANDB_PROJECT" \
    $([ ! -z "$WANDB_RUN_NAME" ] && echo "--wandb-name $WANDB_RUN_NAME") \
    --wandb-mode "$WANDB_MODE"

echo ""
echo "========================================"
echo "训练完成！"
echo "========================================"
echo "模型保存在: $OUTPUT_DIR"
echo "最佳模型: $OUTPUT_DIR/best_model.pt"
echo "训练日志: $OUTPUT_DIR/train_config.txt"
ls -lh "$OUTPUT_DIR"/*.pt 2>/dev/null || echo "未找到checkpoint文件"
