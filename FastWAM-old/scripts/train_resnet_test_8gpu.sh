#!/bin/bash
# 8卡训练测试脚本（小数据量快速测试）

echo "========================================="
echo "  8卡训练快速测试"
echo "========================================="
echo ""

# 测试配置
DATASET_DIR="${DATASET_DIR:-./data/libero_10_v2_pin_lerobot_512_20av1}"
OUTPUT_DIR="./runs/resnet_test_8gpu"
NUM_GPUS=8
BATCH_SIZE=32                # 小batch size快速测试
EPOCHS=2                     # 只训练2个epoch
MAX_SAMPLES=1000             # 只使用1000个样本
FRAME_STRIDE=16              # 减少数据量
NUM_WORKERS=2                # 减少worker避免资源竞争
IMAGE_SIZE=224

echo "测试配置:"
echo "  GPU数量: $NUM_GPUS"
echo "  Batch Size: $BATCH_SIZE"
echo "  Epochs: $EPOCHS"
echo "  最大样本数: $MAX_SAMPLES"
echo "  帧采样间隔: $FRAME_STRIDE"
echo "  Worker数: $NUM_WORKERS"
echo ""

# 检查GPU
echo "检查GPU..."
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader | nl
echo ""

# 创建输出目录
mkdir -p "$OUTPUT_DIR"

echo "开始测试训练..."
echo ""

# 使用torchrun启动
torchrun \
    --nnodes=1 \
    --nproc_per_node=$NUM_GPUS \
    --master_port=29501 \
    scripts/train_resnet_subtask_classifier.py \
    --dataset-dir "$DATASET_DIR" \
    --output-dir "$OUTPUT_DIR" \
    --resnet-variant resnet34 \
    --batch-size "$BATCH_SIZE" \
    --epochs "$EPOCHS" \
    --lr 1e-4 \
    --weight-decay 1e-4 \
    --image-size "$IMAGE_SIZE" \
    --frame-stride "$FRAME_STRIDE" \
    --max-samples "$MAX_SAMPLES" \
    --val-ratio 0.1 \
    --num-gpus $NUM_GPUS \
    --num-workers "$NUM_WORKERS" \
    --pretrained \
    --pin-memory \
    --wandb-enabled \
    --wandb-project "resnet-subtask-test" \
    --wandb-name "test-8gpu-quick" \
    --wandb-mode online

EXIT_CODE=$?

echo ""
echo "========================================="
if [ $EXIT_CODE -eq 0 ]; then
    echo "测试成功完成！"
    echo "输出目录: $OUTPUT_DIR"
    ls -lh "$OUTPUT_DIR"/*.pt 2>/dev/null || echo "未找到checkpoint"
else
    echo "测试失败，退出码: $EXIT_CODE"
    echo ""
    echo "请检查以下问题："
    echo "1. 确认有足够的GPU: nvidia-smi"
    echo "2. 确认数据集路径正确: ls $DATASET_DIR"
    echo "3. 检查端口占用: netstat -an | grep 29501"
    echo "4. 查看错误日志"
fi
echo "========================================="

exit $EXIT_CODE
