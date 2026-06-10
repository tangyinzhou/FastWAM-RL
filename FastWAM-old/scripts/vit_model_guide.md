# ViT模型使用指南

## 🎯 概述

训练脚本已从ResNet切换到ViT（Vision Transformer），支持多种模型类型。

## 🚀 快速开始

### 方法1: 使用默认ViT配置

```bash
bash scripts/train_resnet_subtask_classifier_8gpu.sh
```

**默认配置自动使用ViT-Base！**

### 方法2: 使用带WandB的脚本（推荐）

```bash
bash scripts/train_resnet_with_wandb.sh
```

## 📊 支持的模型

### 1. ViT (Vision Transformer) ⭐

**变体:**
- `vit_b_16` - ViT-Base, patch_size=16（默认）
- `vit_b_32` - ViT-Base, patch_size=32
- `vit_l_16` - ViT-Large（更大模型）
- `vit_l_32` - ViT-Large, patch_size=32
- `vit_h_14` - ViT-Huge（最大，需要大量显存）

### 2. DeiT (Data-efficient Image Transformer)

**变体:**
- `deit_base_patch16_224` - DeiT-Base
- `deit_small_patch16_224` - DeiT-Small
- `deit_tiny_patch16_224` - DeiT-Tiny

### 3. Swin Transformer

**变体:**
- `swin_v2_t` - Swin V2 Tiny
- `swin_v2_s` - Swin V2 Small
- `swin_v2_b` - Swin V2 Base
- `swin_v2_l` - Swin V2 Large

### 4. ConvNeXt

**变体:**
- `convnext_tiny` - ConvNeXt Tiny
- `convnext_small` - ConvNeXt Small
- `convnext_base` - ConvNeXt Base
- `convnext_large` - ConvNeXt Large

### 5. ResNet（向后兼容）

**变体:**
- `resnet50`, `resnet34`, `resnet18` 等

## ⚙️ 配置参数

### 基本使用

```bash
# 使用ViT-Base（默认）
export MODEL_TYPE=vit
export MODEL_VARIANT=vit_b_16
bash scripts/train_resnet_subtask_classifier_8gpu.sh

# 使用ViT-Large
export MODEL_TYPE=vit
export MODEL_VARIANT=vit_l_16
bash scripts/train_resnet_subtask_classifier_8gpu.sh

# 使用DeiT
export MODEL_TYPE=deit
export MODEL_VARIANT=deit_base_patch16_224
bash scripts/train_resnet_subtask_classifier_8gpu.sh

# 使用Swin Transformer
export MODEL_TYPE=swin
export MODEL_VARIANT=swin_v2_b
bash scripts/train_resnet_subtask_classifier_8gpu.sh

# 使用ConvNeXt
export MODEL_TYPE=convnext
export MODEL_VARIANT=convnext_base
bash scripts/train_resnet_subtask_classifier_8gpu.sh

# 切换回ResNet
export MODEL_TYPE=resnet
export MODEL_VARIANT=resnet50
bash scripts/train_resnet_subtask_classifier_8gpu.sh
```

## 🎛️ 推荐配置

### ViT-Base（推荐用于快速实验）

```bash
export MODEL_TYPE=vit
export MODEL_VARIANT=vit_b_16
export BATCH_SIZE=64      # 8卡 × 8
export LR=3e-4
bash scripts/train_resnet_with_wandb.sh
```

**特点:**
- ✅ 性能好，资源消耗适中
- ✅ 每GPU显存: ~8GB
- ✅ 训练速度中等

### ViT-Large（追求最佳性能）

```bash
export MODEL_TYPE=vit
export MODEL_VARIANT=vit_l_16
export BATCH_SIZE=32      # 8卡 × 4
export LR=2e-4
bash scripts/train_resnet_with_wandb.sh
```

**特点:**
- ✅ 性能最佳
- ✅ 每GPU显存: ~12-16GB
- ✅ 训练速度较慢

### DeiT-Base（数据量有限时）

```bash
export MODEL_TYPE=deit
export MODEL_VARIANT=deit_base_patch16_224
export BATCH_SIZE=64
export LR=3e-4
bash scripts/train_resnet_with_wandb.sh
```

**特点:**
- ✅ 数据效率高
- ✅ 适合小规模数据集
- ✅ 训练稳定

### Swin-Base（性能与速度平衡）

```bash
export MODEL_TYPE=swin
export MODEL_VARIANT=swin_v2_b
export BATCH_SIZE=64
export LR=3e-4
bash scripts/train_resnet_with_wandb.sh
```

**特点:**
- ✅ 现代Transformer架构
- ✅ 多层窗口注意力
- ✅ 训练效率高

## 📊 性能对比（大致参考）

| 模型 | 参数量 | 显存/GPU | 性能 | 训练速度 |
|------|--------|---------|------|---------|
| ViT-Base | 86M | ~8GB | ⭐⭐⭐⭐ | 中等 |
| ViT-Large | 307M | ~14GB | ⭐⭐⭐⭐⭐ | 慢 |
| DeiT-Base | 86M | ~8GB | ⭐⭐⭐⭐ | 中等 |
| Swin-Base | 88M | ~8GB | ⭐⭐⭐⭐⭐ | 快 |
| ResNet50 | 25M | ~6GB | ⭐⭐⭐ | 快 |

## 🔧 命令行参数

```bash
python scripts/train_resnet_subtask_classifier.py \
    --model-type vit \
    --model-variant vit_b_16 \
    --batch-size 64 \
    --epochs 50 \
    --lr 3e-4 \
    --pretrained \
    # ... 其他参数
```

## 💡 最佳实践

### 1. 学习率调整
- **ViT/DeiT**: `lr=3e-4` ~ `5e-4`
- **Swin**: `lr=3e-4` ~ `5e-4`
- **ConvNeXt**: `lr=2e-4` ~ `4e-4`
- **ResNet**: `lr=1e-4` ~ `2e-4`

### 2. Batch Size调整
```bash
# 显存不足时
export BATCH_SIZE=32

# 显存充足时
export BATCH_SIZE=128
export LR=5e-4  # 相应增大学习率
```

### 3. 图像大小
```bash
export IMAGE_SIZE=224  # 默认
# export IMAGE_SIZE=384  # 更大输入（性能更好但更慢）
```

### 4. 模型选择策略
- **数据量大**: ViT-Large, Swin-Large
- **数据量中等**: ViT-Base, DeiT-Base, Swin-Base
- **数据量小**: DeiT-Small, DeiT-Tiny
- **追求速度**: ConvNeXt-Tiny, Swin-Tiny

## 🔍 故障排查

### 显存不足（OOM）
```bash
export BATCH_SIZE=32
# 或使用更小的模型
export MODEL_TYPE=deit
export MODEL_VARIANT=deit_base_patch16_224
```

### 训练不稳定
```bash
# 减小学习率
export LR=1e-4

# 使用梯度裁剪
# （需要修改代码添加）
```

### 收敛慢
```bash
# 增大学习率
export LR=5e-4

# 使用warmup
# （建议添加学习率warmup）
```

## 📝 示例命令

### 完整训练（ViT-Base）
```bash
export MODEL_TYPE=vit
export MODEL_VARIANT=vit_b_16
export BATCH_SIZE=64
export LR=3e-4
export WANDB_PROJECT="vit-subtask"
bash scripts/train_resnet_with_wandb.sh
```

### 完整训练（Swin-Base）
```bash
export MODEL_TYPE=swin
export MODEL_VARIANT=swin_v2_b
export BATCH_SIZE=64
export LR=3e-4
bash scripts/train_resnet_with_wandb.sh
```

### 快速测试
```bash
bash scripts/train_resnet_test_8gpu.sh
# 测试脚本默认使用ResNet，如需测试ViT：
# 修改脚本中的 --resnet-variant resnet34 改为 --model-type vit --model-variant vit_b_16
```

## 🎯 总结

**当前默认配置**: ViT-Base (vit_b_16)
- Batch size: 64 (8卡 × 8)
- Learning rate: 3e-4
- 预训练权重: ImageNet

**启动训练**:
```bash
bash scripts/train_resnet_with_wandb.sh
```

所有模型都支持多相机输入（双相机6通道会自动投影到3通道）！
