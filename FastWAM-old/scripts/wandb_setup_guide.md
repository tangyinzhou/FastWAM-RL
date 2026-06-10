# WandB集成使用指南

## 🎯 概述

训练脚本已集成WandB（Weights & Biases），支持实时监控训练过程、记录指标和可视化结果。

## 📋 配置选项

### 环境变量配置

```bash
# 是否启用WandB
export WANDB_ENABLED=true

# WandB项目名称
export WANDB_PROJECT=resnet-subtask-classifier

# 运行名称（可选，默认自动生成）
export WANDB_RUN_NAME="resnet50-8gpu-batch256"

# WandB模式
export WANDB_MODE=online  # online/offline/disabled
```

### 命令行参数

```bash
python scripts/train_resnet_subtask_classifier.py \
    --wandb-enabled \                    # 启用wandb
    --wandb-project "my-project" \       # 项目名称
    --wandb-name "run-001" \             # 运行名称
    --wandb-mode online                  # 模式
```

## 🚀 快速开始

### 1. 安装WandB

```bash
pip install wandb
```

### 2. 登录WandB

```bash
wandb login
# 按提示输入API密钥
```

### 3. 训练时启用WandB

#### 使用默认配置
```bash
bash scripts/train_resnet_subtask_classifier_8gpu.sh
```
默认已启用WandB（`WANDB_ENABLED=true`）

#### 自定义项目名称
```bash
export WANDB_PROJECT="fast-wam-subtask"
bash scripts/train_resnet_subtask_classifier_8gpu.sh
```

#### 指定运行名称
```bash
export WANDB_RUN_NAME="resnet50-8gpu-exp1"
bash scripts/train_resnet_subtask_classifier_8gpu.sh
```

#### 离线模式（不联网记录）
```bash
export WANDB_MODE=offline
bash scripts/train_resnet_subtask_classifier_8gpu.sh
# 之后可以使用 wandb sync 同步
```

#### 禁用WandB
```bash
export WANDB_ENABLED=false
bash scripts/train_resnet_subtask_classifier_8gpu.sh
```

## 📊 记录的指标

训练脚本会自动记录以下指标：

### 训练指标
- `train/epoch_loss` - 每个epoch的平均训练损失
- `train/epoch_accuracy` - 每个epoch的平均训练准确率
- `train/batch_loss` - 前N个batch的损失（用于监控趋势）
- `train/batch_accuracy` - 前N个batch的准确率

### 验证指标
- `val/epoch_loss` - 每个epoch的平均验证损失
- `val/epoch_accuracy` - 每个epoch的平均验证准确率

### 其他信息
- `learning_rate` - 当前学习率
- `epoch` - 当前epoch数

### 汇总信息
- `best_val_accuracy` - 最佳验证准确率
- `best_epoch` - 最佳epoch数

## 📈 WandB Dashboard 功能

训练开始后，访问WandB网站可以看到：

### 1. 实时监控
- Loss曲线（训练和验证）
- 准确率曲线
- 学习率变化

### 2. 超参数对比
- 不同配置的性能对比
- 自动生成的对比图表

### 3. 系统监控
- GPU使用率
- 显存占用
- 训练速度

### 4. 标签和过滤
- 每个运行自动打标签
- 按模型、batch size等分类

## 🎨 自定义配置示例

### 示例1: 不同batch size对比
```bash
# 实验1: batch_size=64
export WANDB_RUN_NAME="exp1-batch64"
export BATCH_SIZE=64
bash scripts/train_resnet_subtask_classifier_8gpu.sh

# 实验2: batch_size=128
export WANDB_RUN_NAME="exp2-batch128"
export BATCH_SIZE=128
bash scripts/train_resnet_subtask_classifier_8gpu.sh

# 实验3: batch_size=256
export WANDB_RUN_NAME="exp3-batch256"
export BATCH_SIZE=256
bash scripts/train_resnet_subtask_classifier_8gpu.sh
```

在WandB中可以轻松对比这三个实验的曲线。

### 示例2: 不同模型对比
```bash
# ResNet34
export WANDB_RUN_NAME="resnet34"
export RESNET_VARIANT=resnet34
bash scripts/train_resnet_subtask_classifier_8gpu.sh

# ResNet50
export WANDB_RUN_NAME="resnet50"
export RESNET_VARIANT=resnet50
bash scripts/train_resnet_subtask_classifier_8gpu.sh

# ResNet101
export WANDB_RUN_NAME="resnet101"
export RESNET_VARIANT=resnet101
export BATCH_SIZE=64  # 减小batch size
bash scripts/train_resnet_subtask_classifier_8gpu.sh
```

### 示例3: 单相机 vs 双相机
```bash
# 单相机（主相机）
export WANDB_RUN_NAME="single-cam-image"
export CAMERAS="image"
bash scripts/train_resnet_subtask_classifier_8gpu.sh

# 双相机
export WANDB_RUN_NAME="dual-cam"
export CAMERAS="image,wrist_image"
bash scripts/train_resnet_subtask_classifier_8gpu.sh
```

## 🔧 WandB模式说明

### Online模式（默认）
```bash
export WANDB_MODE=online
```
- 实时同步数据到WandB服务器
- 需要网络连接
- 适合正式训练

### Offline模式
```bash
export WANDB_MODE=offline
```
- 数据保存到本地 `wandb/` 目录
- 不需要网络连接
- 之后可以通过 `wandb sync` 同步

### Disabled模式
```bash
export WANDB_MODE=disabled
```
- 完全禁用WandB
- 不记录任何日志

## 📁 离线同步

如果使用offline模式，训练后可以手动同步：

```bash
# 1. 启用offline模式训练
export WANDB_MODE=offline
bash scripts/train_resnet_subtask_classifier_8gpu.sh

# 2. 训练完成后同步
wandb sync wandb/offline-run-*
```

## 🛠️ 故障排查

### 问题1: WandB未安装
```
ModuleNotFoundError: No module named 'wandb'
```
**解决**:
```bash
pip install wandb
```

### 问题2: 未登录WandB
```
wandb: ERROR No user found. Please run `wandb login`
```
**解决**:
```bash
wandb login
```

### 问题3: 网络连接问题
```
wandb: ERROR Network error
```
**解决**:
```bash
export WANDB_MODE=offline  # 使用离线模式
```

### 问题4: API密钥问题
```
wandb: ERROR Invalid API key
```
**解决**:
```bash
wandb logout
wandb login  # 重新登录
```

## 💡 最佳实践

### 1. 使用描述性的运行名称
```bash
export WANDB_RUN_NAME="${RESNET_VARIANT}-batch${BATCH_SIZE}-${TASK_FILTER}"
```

### 2. 添加Tag方便过滤
修改代码添加更多标签：
```python
tags=[
    f"resnet_{args.resnet_variant}",
    f"cameras_{len(args.camera_keys.split(','))}",
    f"batch_{args.batch_size}",
    f"gpu_{gpu_count}",
    "experiment_v1"
]
```

### 3. 记录额外信息
在训练代码中添加自定义记录：
```python
wandb.log({
    "custom_metric": value,
    "epoch": epoch
})
```

### 4. 使用WandB Sweep进行超参数搜索
创建 `sweep_config.yaml`:
```yaml
program: train_resnet_subtask_classifier.py
method: bayes
metric:
  name: val/epoch_accuracy
  goal: maximize
parameters:
  lr:
    min: 1e-5
    max: 1e-3
  weight_decay:
    min: 1e-6
    max: 1e-3
```

运行sweep:
```bash
wandb sweep sweep_config.yaml
wandb agent <sweep-id>
```

## 📊 WandB Dashboard使用技巧

### 1. 创建Panel
- Charts: 自定义图表
- Logs: 查看控制台输出
- Hyperparameters: 对比超参数

### 2. 导出数据
```python
# 在WandB网页中导出CSV
# 或使用API导出
import wandb
api = wandb.Api()
run = api.run("project-name/run-id")
history = run.history()
```

### 3. 运行对比
在WandB网页中选择多个运行，点击"Compare"

### 4. 分享运行
- 设置团队可见
- 生成分享链接
- 导出报告

## 🔗 相关链接

- [WandB官方文档](https://docs.wandb.ai/)
- [WandB PyTorch集成](https://docs.wandb.ai/guides/integrations/pytorch)
- [WandB快速开始](https://docs.wandb.ai/quickstart)

## 📝 总结

集成WandB后，您可以：
- ✅ 实时监控训练进度
- ✅ 自动记录所有指标
- ✅ 方便对比不同实验
- ✅ 可视化分析结果
- ✅ 与团队协作分享

只需运行训练脚本，所有指标都会自动记录到WandB！
