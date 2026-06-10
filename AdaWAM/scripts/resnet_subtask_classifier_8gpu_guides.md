# ResNet子任务分类器 - 8卡分布式训练快速指南

## 🚀 8卡分布式快速启动

### 方式1: 使用torchrun（推荐）

```bash
bash scripts/train_resnet_subtask_classifier_8gpu.sh
```

### 方式2: 使用标准启动脚本

```bash
export NUM_GPUS=8
export BATCH_SIZE=256  # 8卡 x 32 = 256
bash scripts/train_resnet_subtask_classifier.sh
```

## 📊 8卡训练配置说明

### 默认配置（适合大多数情况）
- **GPU数量**: 8
- **总batch size**: 256 (每GPU 32)
- **学习率**: 1e-4
- **训练轮数**: 50
- **ResNet变体**: ResNet50
- **预训练权重**: ImageNet

### 内存要求
- **单GPU显存需求**: ~6-8 GB (ResNet50, batch_size=32)
- **总显存需求**: ~48-64 GB (8卡)

如果显存不足，可以：
- 减小batch_size: `export BATCH_SIZE=128` (每GPU 16)
- 使用更小的模型: `export RESNET_VARIANT=resnet34`
- 减小图像尺寸: `export IMAGE_SIZE=192`

## 🔧 常用配置示例

### 示例1: 使用更大batch size (训练更快)
```bash
export BATCH_SIZE=512  # 每GPU 64
bash scripts/train_resnet_subtask_classifier_8gpu.sh
```

### 示例2: 使用更大模型 (更高准确率)
```bash
export RESNET_VARIANT=resnet101
export BATCH_SIZE=128  # resnet101需要更小的batch size
bash scripts/train_resnet_subtask_classifier_8gpu.sh
```

### 示例3: 针对特定任务训练
```bash
export TASK_FILTER="put the white mug on the left plate and put the yellow and white mug on the right plate"
bash scripts/train_resnet_subtask_classifier_8gpu.sh
```

### 示例4: 快速测试训练流程
```bash
export BATCH_SIZE=64
export EPOCHS=5
export FRAME_STRIDE=16  # 减少数据量
bash scripts/train_resnet_subtask_classifier_8gpu.sh
```

### 示例5: 指定特定的GPU
```bash
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
bash scripts/train_resnet_subtask_classifier_8gpu.sh
```

## 📝 命令行参数说明

### 分布式训练参数
```bash
--num-gpus 8                    # 使用的GPU数量
--dist-url env://               # 分布式URL（默认）
--dist-backend nccl             # 分布式后端（nccl是NVIDIA GPU最佳选择）
```

### 训练参数
```bash
--batch-size 256                # 总batch大小（所有GPU的总和）
--lr 1e-4                       # 学习率（大batch可适当增大）
--epochs 50                     # 训练轮数
--num-workers 8                 # 每GPU的数据加载线程数
```

### 数据参数
```bash
--frame-stride 4                # 视频帧采样间隔（越小数据越多）
--max-samples 0                 # 最大样本数（0=使用全部）
--val-ratio 0.1                 # 验证集比例
```

## 🐛 常见问题排查

### 问题1: 端口冲突
```
RuntimeError: Address already in use
```
**解决**: 修改master_port
```bash
# 方式1: 设置环境变量
export MASTER_PORT=29501
bash scripts/train_resnet_subtask_classifier_8gpu.sh

# 方式2: 修改脚本中的端口号
```

### 问题2: 显存不足 (OOM)
```
RuntimeError: CUDA out of memory
```
**解决**: 减小batch size或使用更小的模型
```bash
export BATCH_SIZE=128  # 从256减到128
# 或
export RESNET_VARIANT=resnet34  # 使用更小的ResNet
```

### 问题3: 检测不到GPU
```
错误: 未找到nvidia-smi
```
**解决**:
1. 检查NVIDIA驱动: `nvidia-smi`
2. 检查CUDA: `nvcc --version`
3. 确保torch支持CUDA: `python -c "import torch; print(torch.cuda.is_available())"`

### 问题4: 数据加载慢
**解决**: 增加数据加载线程数或减少采样
```bash
export NUM_WORKERS=12  # 增加到12（每GPU）
# 或
export FRAME_STRIDE=8  # 减少数据量，加快训练
```

## 📈 性能优化建议

### 1. 批量大小调优
- 小batch size (< 128): 稳定但训练慢
- 推荐batch size (256-512): 训练稳定且较快
- 大batch size (> 512): 训练快但需要相应调整学习率

### 2. 数据加载优化
```bash
# 使用更多worker和pin_memory
--num-workers 12 --pin-memory

# 减小图像尺寸（如果精度要求不高）
--image-size 192
```

### 3. 学习率调优
```bash
# 大batch size时使用更大的学习率
# batch_size=256 -> lr=1e-4
# batch_size=512 -> lr=2e-4
```

### 4. 混合精度训练（可选）
可以添加以下代码以启用AMP（自动混合精度）：
```python
from torch.cuda.amp import autocast, GradScaler

scaler = GradScaler()

# 训练循环中
with autocast():
    outputs = model(images)
    loss = criterion(outputs, labels)

scaler.scale(loss).backward()
scaler.step(optimizer)
scaler.update()
```

## 🎯 训练监控

### 查看训练进度
```bash
# 查看实时日志
tail -f runs/resnet_subtask_classifier_8gpu/train_config.txt

# 查看GPU使用情况
watch -n 1 nvidia-smi

# 查看训练输出
# （直接在终端查看，日志会实时显示loss和准确率）
```

### 检查模型保存
```bash
ls -lh runs/resnet_subtask_classifier_8gpu/*.pt
```

### TensorBoard（如果集成）
```bash
tensorboard --logdir runs/resnet_subtask_classifier_8gpu
```

## 📦 输出文件说明

训练完成后，输出目录包含：

```
runs/resnet_subtask_classifier_8gpu/
├── checkpoint_epoch_005.pt      # 每5个epoch保存的checkpoint
├── checkpoint_epoch_010.pt
├── ...
├── best_model.pt                 # 最佳验证准确率的模型
├── label_map.json                # 子任务标签映射
└── train_config.txt              # 训练配置
```

## 🔁 恢复训练

如果训练中断，可以恢复训练：

```bash
python scripts/train_resnet_subtask_classifier.py \
    --dataset-dir ./data/libero_10_v2_pin_lerobot_512_20av1 \
    --output-dir ./runs/resnet_subtask_classifier_8gpu \
    --checkpoint ./runs/resnet_subtask_classifier_8gpu/checkpoint_epoch_020.pt \
    --num-gpus 8
```

注意：当前版本未实现resume功能，如需此功能需要修改代码。

## 💡 最佳实践

### 1. 训练前检查清单
- [ ] 确认有8个可用GPU: `nvidia-smi`
- [ ] 确认数据集路径正确
- [ ] 确认有足够的磁盘空间（~50GB）
- [ ] 设置合适的环境变量

### 2. 训练建议
- 首次运行使用小数据量测试（`--max-samples 1000 --epochs 2`）
- 确认无误后使用完整数据集训练
- 定期检查验证集准确率，防止过拟合
- 保存多个checkpoint，方便选择最佳模型

### 3. 性能预期
- **完整数据集** (~100K帧):
  - 8卡ResNet50, batch_size=256: 约30-60分钟/epoch
  - 50 epochs: 预计25-50小时

- **减少数据量** (frame_stride=8):
  - 约减半: 约15-30分钟/epoch

## 📚 相关文档

- [完整README](./resnet_subtask_classifier_README.md) - 详细的使用说明
- [推理脚本](./inference_resnet_subtask_classifier.py) - 模型推理
- [数据集说明](../../experiments/libero/docs/libero_10_v2_pin_dataset_and_training_guide_20260523.md)
