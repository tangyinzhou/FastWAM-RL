# WandB集成 - 快速入门

## 🎯 概述

训练脚本已完整集成WandB，支持实时监控训练过程、自动记录指标和可视化结果。

## 📦 安装

```bash
pip install wandb
```

## 🔑 登录

```bash
wandb login
```

## 🚀 使用方法

### 方法1: 使用推荐脚本（最简单）

```bash
bash scripts/train_resnet_with_wandb.sh
```

这将自动：
- ✅ 启用WandB记录
- ✅ 使用默认配置（8卡、batch_size=128）
- ✅ 自动生成运行名称
- ✅ 记录所有训练指标

### 方法2: 使用8卡训练脚本

```bash
bash scripts/train_resnet_subtask_classifier_8gpu.sh
```

已默认启用WandB！

### 方法3: 自定义配置

```bash
# 设置WandB配置
export WANDB_ENABLED=true
export WANDB_PROJECT="my-project"
export WANDB_RUN_NAME="custom-experiment"
export WANDB_MODE=online

# 启动训练
bash scripts/train_resnet_subtask_classifier_8gpu.sh
```

### 方法4: 手动指定参数

```bash
torchrun --nproc_per_node=8 \
    scripts/train_resnet_subtask_classifier.py \
    --dataset-dir ./data/libero_10_v2_pin_lerobot_512_20av1 \
    --batch-size 128 \
    --epochs 50 \
    --wandb-enabled \
    --wandb-project "resnet-subtask" \
    --wandb-name "experiment-001"
```

## 📊 记录的指标

训练过程会自动记录：

| 指标名称 | 说明 |
|---------|------|
| `train/epoch_loss` | 训练损失 |
| `train/epoch_accuracy` | 训练准确率 |
| `train/batch_loss` | Batch损失（前N个） |
| `train/batch_accuracy` | Batch准确率（前N个） |
| `val/epoch_loss` | 验证损失 |
| `val/epoch_accuracy` | 验证准确率 |
| `learning_rate` | 学习率 |
| `epoch` | 当前epoch数 |

## 🎨 常见使用场景

### 场景1: 对比不同batch size

```bash
# 实验1: batch_size=64
export WANDB_RUN_NAME="exp1-batch64"
export BATCH_SIZE=64
bash scripts/train_resnet_with_wandb.sh

# 实验2: batch_size=128
export WANDB_RUN_NAME="exp2-batch128"
export BATCH_SIZE=128
bash scripts/train_resnet_with_wandb.sh

# 实验3: batch_size=256
export WANDB_RUN_NAME="exp3-batch256"
export BATCH_SIZE=256
bash scripts/train_resnet_with_wandb.sh
```

在WandB Dashboard中可以轻松对比这三个实验！

### 场景2: 对比不同模型

```bash
# ResNet34
export WANDB_RUN_NAME="resnet34-test"
export RESNET_VARIANT=resnet34
bash scripts/train_resnet_with_wandb.sh

# ResNet50
export WANDB_RUN_NAME="resnet50-test"
export RESNET_VARIANT=resnet50
bash scripts/train_resnet_with_wandb.sh

# ResNet101
export WANDB_RUN_NAME="resnet101-test"
export RESNET_VARIANT=resnet101
export BATCH_SIZE=64
bash scripts/train_resnet_with_wandb.sh
```

### 场景3: 单相机 vs 双相机

```bash
# 单相机（主相机）
export WANDB_RUN_NAME="single-cam"
export CAMERAS="image"
bash scripts/train_resnet_with_wandb.sh

# 双相机
export WANDB_RUN_NAME="dual-cam"
export CAMERAS="image,wrist_image"
bash scripts/train_resnet_with_wandb.sh
```

## 🔧 环境变量

| 变量 | 默认值 | 说明 |
|------|--------|------|
| `WANDB_ENABLED` | `true` | 是否启用WandB |
| `WANDB_PROJECT` | `resnet-subtask-classifier` | 项目名称 |
| `WANDB_RUN_NAME` | 自动生成 | 运行名称 |
| `WANDB_MODE` | `online` | 运行模式（online/offline/disabled） |

## 🌐 WandB模式

### Online（在线）
```bash
export WANDB_MODE=online
```
- 实时同步到WandB服务器
- 需要网络连接
- **推荐用于正式训练**

### Offline（离线）
```bash
export WANDB_MODE=offline
```
- 数据保存到本地
- 训练后同步
- 适合网络不稳定环境

### Disabled（禁用）
```bash
export WANDB_MODE=disabled
```
- 完全禁用WandB
- 不记录任何日志

## 🎯 快速测试

测试WandB是否正常工作：

```bash
# 小规模快速测试
bash scripts/train_resnet_test_8gpu.sh
```

这会：
- 只使用1000个样本
- 训练2个epoch
- 记录到WandB项目 "resnet-subtask-test"

## 📈 查看结果

训练开始后：

1. 访问 [wandb.ai](https://wandb.ai)
2. 进入你的项目
3. 查看实时更新的图表

## 💡 提示

1. **使用描述性的运行名称**：方便后续查找和对比
2. **添加Tags**：便于分类和过滤
3. **查看曲线对比**：在WandB Dashboard中多选运行对比
4. **导出数据**：可以导出CSV进行进一步分析

## ⚠️ 常见问题

### 问题: WandB未安装
```bash
pip install wandb
```

### 问题: 未登录
```bash
wandb login
```

### 问题: 网络问题
```bash
export WANDB_MODE=offline
```

## 📚 更多信息

详细配置和高级功能请查看：
- [WandB完整指南](./wandb_setup_guide.md)
- [8卡训练指南](./resnet_subtask_classifier_8gpu_guides.md)
