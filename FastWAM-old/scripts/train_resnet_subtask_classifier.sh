#!/bin/bash
# ResNet子任务分类器训练启动脚本（支持多GPU）

# ============ 可配置参数 ============

# 默认参数
DATASET_DIR="${DATASET_DIR:-./data/libero_10_v2_pin_lerobot_512_20av1}"
OUTPUT_DIR="${OUTPUT_DIR:-./runs/resnet_subtask_classifier}"
TASK_FILTER="${TASK_FILTER:-}"
RESNET_VARIANT="${RESNET_VARIANT:-resnet50}"

# 多GPU训练参数
NUM_GPUS="${NUM_GPUS:-8}"                    # 使用8卡训练
BATCH_SIZE="${BATCH_SIZE:-256}"               # 总batch size（会平均分配到各GPU）
EPOCHS="${EPOCHS:-50}"
LR="${LR:-1e-4}"                              # 使用较大batch size时可适当增大学习率

# 其他训练参数
IMAGE_SIZE="${IMAGE_SIZE:-224}"
NUM_WORKERS="${NUM_WORKERS:-8}"               # 每GPU的数据加载线程数
FRAME_STRIDE="${FRAME_STRIDE:-4}"             # 视频帧采样间隔
VAL_RATIO="${VAL_RATIO:-0.1}"                 # 验证集比例
SAVE_FREQUENCY="${SAVE_FREQUENCY:-5}"         # 保存checkpoint频率

# GPU设置（可选，如果指定则只使用特定GPU）
# GPU_ID="0,1,2,3,4,5,6,7"
# export CUDA_VISIBLE_DEVICES=$GPU_ID

# ============ 检查GPU可用性 ============
echo "检查GPU可用性..."
if ! command -v nvidia-smi &> /dev/null; then
    echo "警告: 未找到nvidia-smi，请确保NVIDIA驱动已安装"
    NUM_GPUS=1
else
    ACTUAL_GPUS=$(nvidia-smi --list-gpus | wc -l)
    echo "检测到 $ACTUAL_GPUS 个GPU"
    if [ $ACTUAL_GPUS -lt $NUM_GPUS ]; then
        echo "警告: 请求使用 $NUM_GPUS 个GPU，但实际只有 $ACTUAL_GPUS 个"
        NUM_GPUS=$ACTUAL_GPUS
    fi
fi

# 设置CUDA设备
if [ ! -z "$GPU_ID" ]; then
    export CUDA_VISIBLE_DEVICES=$GPU_ID
    NUM_GPUS=$(echo $GPU_ID | tr ',' '\n' | wc -l)
fi

BATCH_SIZE_PER_GPU=$((BATCH_SIZE / NUM_GPUS))
echo "使用 $NUM_GPUS 个GPU进行训练"
echo "总batch size: $BATCH_SIZE, 每GPU batch size: $BATCH_SIZE_PER_GPU"

# ============ 创建输出目录 ============
mkdir -p "$OUTPUT_DIR"

# 保存训练配置
cat > "$OUTPUT_DIR/train_config.txt" << EOF
训练配置:
========================================
数据集目录: $DATASET_DIR
输出目录: $OUTPUT_DIR
任务筛选: ${TASK_FILTER:-"全部任务"}

模型配置:
----------------------------------------
ResNet变体: $RESNET_VARIANT
使用预训练权重: 是

训练配置:
----------------------------------------
GPU数量: $NUM_GPUS
总batch size: $BATCH_SIZE
每GPU batch size: $BATCH_SIZE_PER_GPU
训练轮数: $EPOCHS
学习率: $LR
权重衰减: 1e-4
图像大小: ${IMAGE_SIZE}x${IMAGE_SIZE}
帧采样间隔: $FRAME_STRIDE
验证集比例: $VAL_RATIO
保存频率: 每${SAVE_FREQUENCY}个epoch
数据加载线程数: 每GPU${NUM_WORKERS}

GPU设置: ${GPU_ID:-"使用所有可用GPU"}
========================================
EOF

echo ""
echo "开始训练ResNet子任务分类器..."
echo "配置已保存到: $OUTPUT_DIR/train_config.txt"
echo ""
echo "训练配置:"
cat "$OUTPUT_DIR/train_config.txt"
echo ""

# ============ 执行训练 ============
python scripts/train_resnet_subtask_classifier.py \
    --dataset-dir "$DATASET_DIR" \
    --output-dir "$OUTPUT_DIR" \
    --task-filter "$TASK_FILTER" \
    --resnet-variant "$RESNET_VARIANT" \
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
    --pin-memory

echo ""
echo "训练完成！"
echo "模型保存在: $OUTPUT_DIR"
