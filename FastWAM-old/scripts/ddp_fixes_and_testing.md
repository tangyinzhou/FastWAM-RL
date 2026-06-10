# DDP分布式训练修复和测试指南

## 🔧 已修复的问题

### 问题1: NCCL连接失败（Connection refused）
**原因**: 视频帧读取器在多个worker进程中共享同一资源导致冲突
**解决方案**: 改为每个worker独立创建视频读取器实例

### 问题2: torchrun与mp.spawn混用
**原因**: 初始化逻辑混乱，导致DDP参数同步失败
**解决方案**: 正确检测并处理torchrun和mp.spawn两种启动方式

### 问题3: 默认配置过于激进
**原因**: 大batch size和过多worker导致资源竞争
**解决方案**: 调整默认值为更保守的配置

## 📊 更新的默认配置

| 参数 | 旧值 | 新值 | 原因 |
|------|------|------|------|
| batch_size | 256 | 128 | 减少显存压力 |
| num_workers | 8 | 4 | 减少资源竞争 |

## 🚀 测试步骤

### 步骤1: 测试DDP环境
```bash
# 测试2卡
torchrun --nproc_per_node=2 scripts/test_ddp_setup.py

# 测试8卡
torchrun --nproc_per_node=8 scripts/test_ddp_setup.py
```

**预期输出**:
```
[Rank 0] 检测到torchrun环境
[Rank 0] 成功初始化NCCL，使用设备 cuda:0
[Rank 0] AllReduce测试成功: rank总和=28, 期望=28
DDP测试成功完成！
```

### 步骤2: 快速训练测试（小数据量）
```bash
bash scripts/train_resnet_test_8gpu.sh
```

这个脚本会：
- 使用1000个样本
- 训练2个epoch
- 8卡配置，batch_size=32（每GPU 4）
- 完整训练流程测试

**预计耗时**: 2-5分钟

### 步骤3: 检查输出
```bash
ls -lh runs/resnet_test_8gpu/
# 应该看到 checkpoint_epoch_001.pt, checkpoint_epoch_002.pt, label_map.json 等
```

## 🎯 正式训练

### 测试通过后，进行完整训练：

```bash
# 标准配置（推荐）
bash scripts/train_resnet_subtask_classifier_8gpu.sh

# 更大batch size（如果显存充足）
export BATCH_SIZE=256
bash scripts/train_resnet_subtask_classifier_8gpu.sh

# 使用更大的模型
export RESNET_VARIANT=resnet101
export BATCH_SIZE=64  # 减小batch size
bash scripts/train_resnet_subtask_classifier_8gpu.sh
```

## 🔍 问题排查

### 问题: NCCL超时
```bash
# 尝试减小batch size
export BATCH_SIZE=64

# 减少worker数量
export NUM_WORKERS=2

# 使用更小的模型
export RESNET_VARIANT=resnet34
```

### 问题: 数据加载慢
```bash
# 增加worker（如果显存充足）
export NUM_WORKERS=6

# 减小图像尺寸
export IMAGE_SIZE=192
```

### 问题: 端口冲突
```bash
# 修改Master端口
# 编辑 train_resnet_subtask_classifier_8gpu.sh
# 将 --master_port=29500 改为 --master_port=29502
```

### 问题: 显存不足
```bash
# 方案1: 减小batch size
export BATCH_SIZE=64  # 总batch size

# 方案2: 使用更小的模型
export RESNET_VARIANT=resnet34

# 方案3: 减小图像尺寸
export IMAGE_SIZE=192  # 从224降到192
```

## 📈 性能优化建议

### 1. 渐进式增加配置
```bash
# 第一步: 小配置测试
export BATCH_SIZE=64
export NUM_WORKERS=2
bash scripts/train_resnet_test_8gpu.sh

# 第二步: 逐步增加
export BATCH_SIZE=128
export NUM_WORKERS=4
bash scripts/train_resnet_subtask_classifier_8gpu.sh

# 第三步: 最大配置
export BATCH_SIZE=256
export NUM_WORKERS=8
# 如果显存足够，可以尝试
```

### 2. 调整学习率
```bash
# 大batch size时，学习率应该相应增大
# batch_size=64 -> lr=5e-5
# batch_size=128 -> lr=1e-4
# batch_size=256 -> lr=2e-4

export LR=2e-4
export BATCH_SIZE=256
bash scripts/train_resnet_subtask_classifier_8gpu.sh
```

### 3. 监控工具
```bash
# 实时监控GPU使用
watch -n 1 nvidia-smi

# 监控训练过程
tail -f runs/resnet_subtask_classifier_8gpu/train_config.txt
```

## ✅ 成功标志

Training成功的标志：
1. ✅ 所有8个GPU都有输出（显示[Rank 0], [Rank 1], ..., [Rank 7]）
2. ✅ 第一个epoch能正常完成
3. ✅ 验证集准确率稳定
4. ✅ checkpoint文件正常保存
5. ✅ 没有NCCL错误或OOM错误

## 📝 日志分析

### 正常的日志格式：
```
[Rank 0] 检测到8个GPU
[Rank 0] 发现17个唯一的子任务类别
[Rank 0] 数据集划分: 训练集=900 验证集=100
Epoch 1/50
  训练 - Loss: 2.8456, Acc: 15.23%
  验证 - Loss: 2.7234, Acc: 18.45%
  学习率: 1.00e-04
```

### 错误日志示例：
```
ERROR: NCCL error
```
→ 检查GPU连接、网络配置、减少batch size

```
RuntimeError: CUDA out of memory
```
→ 减小batch size、使用更小的模型、减小图像尺寸

```
torch.distributed.DistBackendError: remote process exited
```
→ 检查是否有进程崩溃、查看完整错误日志

## 💡 最佳实践

1. **先测试后训练**: 始先用小数据量测试配置
2. **渐进式调优**: 从保守配置开始，逐步增加
3. **定期保存**: 设置合理的save_frequency
4. **监控显存**: 使用nvidia-smi实时监控
5. **备份数据**: 保存多个checkpoint

## 🆘 获取帮助

如果遇到问题，请提供以下信息：
1. 完整的错误日志
2. nvidia-smi输出
3. 使用的配置（batch_size, num_workers等）
4. 数据集大小和帧采样间隔
