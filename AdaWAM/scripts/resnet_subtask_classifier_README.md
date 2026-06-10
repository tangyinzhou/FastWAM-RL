# ResNet子任务分类器训练与推理指南

## 概述

这个脚本实现了基于ResNet的子任务分类器，可以根据当前的robot observation（图像）对正在执行的子任务进行分类。

## 文件结构

- `train_resnet_subtask_classifier.py` - 训练脚本
- `train_resnet_subtask_classifier.sh` - 训练启动脚本
- `inference_resnet_subtask_classifier.py` - 推理脚本

## 数据集信息

数据集包含10个主要任务，每个任务有多个子任务：

 主要任务（共10个）:
1. put the black bowl in the bottom drawer of the cabinet and close it
2. put the white mug on the plate and put the chocolate pudding to the right of the plate
3. put the yellow and white mug in the microwave and close it
4. turn on the stove and put the moka pot on it
5. put the white mug on the left plate and put the yellow and white mug on the right plate
6. pick up the book and place it in the back compartment of the caddy
7. put both moka pots on the stove
8. put both the alphabet soup and the tomato sauce in the basket
9. put both the cream cheese box and the butter in the basket
10. put both the alphabet soup and the cream cheese box in the basket

每个任务有不同数量的子任务（如 grasping, moving, placing 等）

## 快速开始

### 1. 安装依赖

```bash
pip install torch torchvision tqdm pillow numpy
# 视频解码后端（选一个）
pip install av  # 或 opencv-python
```

### 2. 训练模型

#### 使用默认参数训练（所有任务）

```bash
bash scripts/train_resnet_subtask_classifier.sh
```

#### 针对单个任务训练

```bash
export TASK_FILTER="put the white mug on the left plate and put the yellow and white mug on the right plate"
bash scripts/train_resnet_subtask_classifier.sh
```

#### 训练单个命令行

```bash
python scripts/train_resnet_subtask_classifier.py \
    --dataset-dir ./data/libero_10_v2_pin_lerobot_512_20av1 \
    --output-dir ./runs/resnet_subtask_classifier \
    --resnet-variant resnet50 \
    --batch-size 32 \
    --epochs 50 \
    --lr 1e-4 \
    --pretrained \
    --num-workers 4
```

### 3. 参数说明

#### 训练参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--dataset-dir` | `./data/libero_10_v2_pin_lerobot_512_20av1` | 数据集根目录 |
| `--task-filter` | `""` | 筛选特定任务（空字符串表示训练所有任务） |
| `--resnet-variant` | `resnet50` | ResNet变体: resnet18/resnet34/resnet50/resnet101/resnet152 |
| `--camera-keys` | `image,wrist_image` | 使用的相机列表，逗号分隔 |
| `--num-classes` | `0` | 子任务类别数（0表示自动检测） |
| `--pretrained` | `False` | 使用ImageNet预训练权重 |
| `--batch-size` | `32` | 批大小 |
| `--epochs` | `50` | 训练轮数 |
| `--lr` | `1e-4` | 学习率 |
| `--weight-decay` | `1e-4` | 权重衰减 |
| `--image-size` | `224` | 输入图像大小 |
| `--frame-stride` | `4` | 视频帧采样间隔 |
| `--max-samples` | `0` | 最大样本数（0表示使用全部） |
| `--val-ratio` | `0.1` | 验证集比例 |
| `--output-dir` | `./runs/resnet_subtask_classifier` | 输出目录 |
| `--save-frequency` | `5` | 保存checkpoint频率（每N个epoch） |
| `--seed` | `42` | 随机种子 |
| `--num-workers` | `4` | 数据加载线程数 |

#### 推理参数

| 参数 | 必需 | 说明 |
|------|------|------|
| `--checkpoint` | 是 | 模型checkpoint路径 |
| `--dataset-dir` | 可选 | 数据集根目录（从视频读取时必需） |
| `--image` | 可选 | 单张图像路径 |
| `--episode-index` | 可选 | episode索引（从视频读取时必需） |
| `--frame-index` | 可选 | 帧索引（从视频读取时必需） |
| `--camera-keys` | 否 | 使用的相机列表（默认: image,wrist_image） |
| `--image-size` | 否 | 输入图像大小（默认: 224） |
| `--top-k` | 否 | 显示top-k预测结果（默认: 5） |
| `--gpu-id` | 否 | GPU ID（默认: 0） |

### 4. 推理

#### 从数据集视频进行推理

```bash
python scripts/inference_resnet_subtask_classifier.py \
    --checkpoint ./runs/resnet_subtask_classifier/best_model.pt \
    --dataset-dir ./data/libero_10_v2_pin_lerobot_512_20av1 \
    --episode-index 0 \
    --frame-index 100 \
    --top-k 5
```

#### 从单张图像进行推理

```bash
python scripts/inference_resnet_subtask_classifier.py \
    --checkpoint ./runs/resnet_subtask_classifier/best_model.pt \
    --image /path/to/image.jpg \
    --top-k 5
```

### 5. 输出文件

训练完成后，输出目录包含以下文件：

```
runs/resnet_subtask_classifier/
├── checkpoint_epoch_005.pt      # 每N个epoch保存的checkpoint
├── checkpoint_epoch_010.pt
├── ...
├── best_model.pt                 # 最佳验证准确率的模型
├── label_map.json                # 子任务标签映射
└── train_config.txt              # 训练配置（使用shell脚本时）
```

## 模型架构

- **Backbone**: ResNet (可选变体: ResNet18/34/50/101/152)
- **输入**: 
  - 单相机: [B, 3, H, W]
  - 多相机: [B, 3*C, H, W] (C=相机数量)
- **输出**: [B, num_classes] (子任务类别数)
- **预处理**: ImageNet标准化 mean=[0.485, 0.456, 0.406] std=[0.229, 0.224, 0.225]

## 训练过程

1. **数据加载**:
   - 从 `libero10_planning.jsonl` 读取帧级别的子任务标签
   - 从视频文件读取对应的observation图像
   - 按frame_stride进行帧采样

2. **数据增强** (训练集):
   - 随机水平翻转 (p=0.5)
   - 颜色抖动 (亮度、对比度、饱和度)

3. **优化配置**:
   - 优化器: AdamW
   - 学习率调度: CosineAnnealingLR
   - 损失函数: CrossEntropyLoss

4. **评估指标**:
   - 总体准确率
   - 每类准确率

## 使用示例

### 示例 1: 在单任务上训练

```bash
# 设置任务和GPU
export TASK_FILTER="put the white mug on the left plate and put the yellow and white mug on the right plate"
export GPU_ID=0

# 训练
bash scripts/train_resnet_subtask_classifier.sh
```

### 示例 2: 使用更大的ResNet变体

```bash
python scripts/train_resnet_subtask_classifier.py \
    --dataset-dir ./data/libero_10_v2_pin_lerobot_512_20av1 \
    --resnet-variant resnet101 \
    --batch-size 16 \
    --epochs 100 \
    --lr 5e-5 \
    --pretrained
```

### 示例 3: 使用少量样本快速训练

```bash
python scripts/train_resnet_subtask_classifier.py \
    --dataset-dir ./data/libero_10_v2_pin_lerobot_512_20av1 \
    --max-samples 10000 \
    --epochs 10 \
    --frame-stride 8
```

## 注意事项

1. **GPU内存**: 如果GPU内存不足，可以：
   - 减小 `batch-size`
   - 使用更小的ResNet变体（如resnet34）
   - 减小输入图像大小

2. **训练时间**: 
   - 完整数据集（~100K帧）训练50个epoch可能需要数小时
   - 可以使用 `--max-samples` 进行小规模测试

3. **过拟合**: 如果验证集准确率远低于训练集，可以：
   - 增加数据增强
   - 使用 `--weight-decay` 增加正则化
   - 减小模型规模

4. **类别不平衡**: 某些子任务可能样本较少，训练脚本会显示每类准确率进行诊断

## 故障排查

### 导入错误
```
ModuleNotFoundError: No module named 'av' 或 'opencv-python'
```
**解决**: 安装视频解码后端
```bash
pip install av  # 或 opencv-python
```

### CUDA错误
```
RuntimeError: CUDA out of memory
```
**解决**: 减小batch-size或使用更小的模型

### 视频解码失败
```
RuntimeError: 无法解码帧
```
**解决**: 确保视频文件存在且可读，检查路径是否正确

## 许可证

本脚本基于MIT许可证开源。
