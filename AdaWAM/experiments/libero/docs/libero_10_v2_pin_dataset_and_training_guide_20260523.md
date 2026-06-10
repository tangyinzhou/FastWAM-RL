# FastWAM（LIBERO 10 v2 pin）数据集与训练/续训说明

## 1. 目标

本文整理当前已落地的训练链路，覆盖：

- 数据集目录与文本缓存目录
- 文本 embedding 预计算脚本
- 训练脚本（含默认覆盖项）
- `resume` 的两种模式（仅加载权重 vs 真正续训）
- 常用命令模板

---

## 2. 数据与缓存路径

当前脚本默认使用以下路径（可通过环境变量覆盖）：

- 数据集目录：`./data/libero_10_v2_pin_lerobot_512_20av1`
- 文本缓存目录：`./data/text_embeds_cache/libero_10_v2_pin_lerobot_512_20av1`
- 默认任务配置：`libero_v2_auxhead_2cam224_1e-4_subtask_prompt`

对应环境变量：

- `LIBERO_DATASET_DIR`
- `LIBERO_TEXT_CACHE_DIR`
- `LIBERO_TASK`

---

## 3. 文本指令与子任务模板

当前子任务版本配置中，训练侧 prompt 模板为：

`A video recorded from a robot's point of view executing the following instruction: {task}. The current subtask is {subtask}.`

其中 `{subtask}` 来自 `annotation.current_subtask`，并启用严格模式（缺失会报错）。

---

## 4. 预计算文本 embedding

脚本：`scripts/precompute_text_embeds_libero_10_v2_pin_512_20av1.sh`

### 4.1 单进程

```bash
bash scripts/precompute_text_embeds_libero_10_v2_pin_512_20av1.sh
```

### 4.2 多进程（示例 8 卡）

```bash
bash scripts/precompute_text_embeds_libero_10_v2_pin_512_20av1.sh 8
```

该脚本最终调用：

```bash
python scripts/precompute_text_embeds.py \
  task=libero_v2_auxhead_2cam224_1e-4_subtask_prompt \
  data.train.dataset_dirs=[./data/libero_10_v2_pin_lerobot_512_20av1] \
  data.train.text_embedding_cache_dir=./data/text_embeds_cache/libero_10_v2_pin_lerobot_512_20av1
```

---

## 5. 训练脚本与默认参数

脚本：`scripts/train_libero_10_v2_pin_512_20av1.sh`

### 5.1 基本启动（示例 8 卡）

```bash
bash scripts/train_libero_10_v2_pin_512_20av1.sh 8
```

脚本内默认覆盖项：

- `task=libero_v2_auxhead_2cam224_1e-4_subtask_prompt`
- `data.train.dataset_dirs=[./data/libero_10_v2_pin_lerobot_512_20av1]`
- `data.train.text_embedding_cache_dir=./data/text_embeds_cache/libero_10_v2_pin_lerobot_512_20av1`
- `train_aux_head_with_backbone=false`
- `eval_mode=random_single`
- `max_steps=100000`
- `save_every=1000`
- `eval_every=200`
- `model.aux_head.enabled=false`
- `wandb.enabled=true`
- `wandb.project=fast-wam`
- `wandb.name=libero_v2_auxhead_2cam224_1e-4_wb`
- `wandb.mode=online`

你可以在命令末尾继续加 Hydra overrides 覆盖这些默认值。

---

## 6. `resume` 的正确用法（重点）

`resume` 有两种行为，取决于你传的是**目录**还是**文件**：

### 6.1 传 `state/step_xxxxxx` 目录：真正续训（推荐）

- 恢复模型参数
- 恢复优化器状态
- 恢复 lr scheduler
- 恢复 `global_step`（以及可用时的 dataloader 进度）

示例：

```bash
bash scripts/train_libero_10_v2_pin_512_20av1.sh 8 \
  "resume=/workspace/tangyinzhou/FastWAM-RL/AdaWAM/runs/libero_v2_auxhead_2cam224_1e-4_subtask_prompt/2026-05-22_11-48-20/checkpoints/state/step_002000" \
  "max_steps=100000"
```

### 6.2 传 `weights/step_xxxxxx.pt` 文件：仅加载权重

- 只恢复模型参数
- 不恢复 optimizer/scheduler/step
- 训练步数会按新 run 从头计数

---

## 7. 当前已确认的 checkpoint 情况（该 run）

在目录：

`/workspace/tangyinzhou/FastWAM-RL/AdaWAM/runs/libero_v2_auxhead_2cam224_1e-4_subtask_prompt/2026-05-22_11-48-20/checkpoints`

已确认：

- `state`：`step_001000`, `step_002000`
- `weights`：`step_001000.pt`, `step_002000.pt`, `step_003000.pt`

因此如果你要“真正续训”，应优先从 `state/step_002000` 起。

---

## 8. 常见注意事项

- `max_steps` 要大于已恢复的 `global_step`，否则会很快结束。
- 训练脚本默认会创建新 `output_dir`（新的 run 时间戳目录）。
- 如果你要严格复现实验，请固定：
  - `task`
  - `dataset_dirs`
  - `text_embedding_cache_dir`
  - `resume`
  - `seed`（如配置中有）

