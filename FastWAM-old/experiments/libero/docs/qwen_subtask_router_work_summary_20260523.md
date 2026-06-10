# Qwen Subtask Router 工作汇总（2026-05-23）

本文总结本次围绕 `LIBERO subtask 路由` 的完整工作流，包括：

- 在线推理接入（每个 chunk 前走 VLM 选 subtask）
- 离线开环评估脚本
- Qwen 微调脚本（含 wandb、指标、数据切分）
- 服务部署与常见报错处理

---

## 1. 目标与总体思路

目标：在 `eval_libero_single.py` 的每个 replan chunk 前，基于当前观测和候选 subtask 列表，让 Qwen 输出 `subtask_id`，再拼接成训练时 instruction，从文本缓存取 condition 引导 WAM 动作生成。

采用两阶段：

1. **离线开环**：用数据集样本评估 `subtask_id` 预测准确率  
2. **在线接入**：把路由逻辑接入真实 inference pipeline，默认关闭可控开启

---

## 2. 主要代码改动

### 2.1 新增文件

- `experiments/libero/vlm_subtask_router.py`
  - VLM 路由核心实现
  - 从 `meta/libero10_planning.jsonl` 构造 `task -> candidate subtasks`
  - 请求 OpenAI 兼容接口，严格校验 `{"subtask_id": int}`
  - 非法输出重试（支持 sleep）
  - 图片 base64 编码与缩放（减少超时风险）

- `experiments/libero/eval_vlm_subtask_openloop.py`
  - 离线开环评估
  - 支持多相机帧输入
  - 输出准确率、按任务统计、混淆矩阵、样本明细

- `scripts/serve_qwen35_08b_vllm.sh`
  - 启动 vLLM OpenAI API 服务脚本

- `scripts/train_qwen_vlm_subtask_router.py`
  - Qwen VLM 路由器 SFT 训练脚本（从 planning jsonl + 多视角视频帧构造样本）
  - 输入：当前多视角观测图像 + task 文本 + subtask 候选集（可选进度上下文）
  - 输出：`{"subtask_id": x}`
  - 支持 LoRA、wandb、新旧 transformers 接口兼容
  - 支持边界样本池抽样验证集、每 rank 限制 val 样本
  - 支持 teacher-forcing 指标 + generate 后 JSON 指标

- `experiments/libero/docs/qwen_subtask_router_training_command.md`
  - 训练命令留档（多行/单行）

### 2.2 修改文件

- `experiments/libero/eval_libero_single.py`
  - 增加 VLM 路由开关与配置读取
  - 每 chunk 调用 VLM 选 subtask
  - instruction 改为支持 `subtask_override`
  - 文本缓存强制命中（miss 直接报错并打印 prompt）
  - 结果 json 增加 `vlm_subtask_routing` 记录

- `configs/sim_libero.yaml`
  - 增加 VLM 路由相关配置项（默认关闭）

---

## 3. 数据与样本定义

训练/评估核心数据源：

- `data/libero_10_v2_pin_lerobot_512_20av1/meta/libero10_planning.jsonl`

关键字段：

- `task`
- `all_subtasks`（候选列表）
- `current_subtask`
- `subtask_index`
- `subtask_progress`
- `completed_subtasks`
- `remaining_subtasks`

当前 `train_qwen_vlm_subtask_router.py` 样本定义为 **VLM 多模态**：

- 输入：当前多视角图像（默认最多 3 路，可通过 `--camera-keys` 显式指定）+ task + 候选 subtask 列表 + 进度上下文
- 输出：`{"subtask_id": x}`

数据来源：

- 规划标注：`meta/libero10_planning.jsonl`
- 图像帧：`meta/info.json` 中 `video_path` 模板对应的视频文件（按 `episode_id/episode_index + frame_index` 取当前帧）

---

## 4. 验证集划分逻辑（最终版）

按需求改为：

1. 全量（或 `max-samples` 后）记录进入候选  
2. 定义边界池：`subtask_progress <= low` 或 `>= high`（默认 0.1 / 0.9）  
3. 从边界池中按 `val_ratio` 随机抽样作为 val  
4. 其他全部进 train  
5. 可进一步限制 `--val-max-samples-per-rank`

相关参数：

- `--val-progress-low`
- `--val-progress-high`
- `--val-ratio`
- `--val-max-samples-per-rank`

---

## 5. 训练指标（最终版）

### 5.1 保留的原有指标（teacher-forcing）

- `eval_loss`
- `eval_token_acc`
- `eval_sequence_exact_match`
- `eval_subtask_id_acc`

### 5.2 新增生成式指标（更贴近真实推理）

- `eval_generate_subtask_id_acc`
- `eval_generate_json_total`
- `eval_generate_json_valid_gt`
- `eval_generate_json_pred_valid`

控制参数：

- `--eval-generate-json-acc` / `--no-eval-generate-json-acc`
- `--eval-generate-max-samples`
- `--eval-generate-max-new-tokens`

---

## 6. 关键运行结论

1. Qwen VLM 路由 SFT 训练脚本已打通（中间多次手动中断 `KeyboardInterrupt`）  
2. wandb 联通正常  
3. 生成式指标样例：
   - `eval_generate_json_total=20`
   - `eval_generate_subtask_id_acc=1`
   - 说明在该小样本集上 `subtask_id` 预测正确，但样本少，需扩大评估样本再判断泛化  

---

## 7. 服务部署与踩坑结论

### 7.1 vLLM 常见问题

出现过三类主要错误：

1. `qwen3_5` / `qwen3_5_text` 识别失败（transformers 版本不兼容）  
2. `huggingface_hub` 与 `transformers` 依赖冲突  
3. `Qwen3_5ForCausalLM` 与 vLLM 0.18 兼容性限制（即便 `--model-impl transformers` 仍报不兼容）

### 7.2 当前建议

对该微调 checkpoint，优先使用本地 OpenAI 兼容服务脚本：

- `scripts/serve_qwen_router_local_api.py`

再用：

- `experiments/libero/eval_vlm_subtask_openloop.py`

进行开环评估。

---

## 8. 已沉淀的常用命令

### 8.1 训练命令文档

见：

- `experiments/libero/docs/qwen_subtask_router_training_command.md`

### 8.2 开环评估（本地 API 服务）

典型流程：

1. 启动本地 API（加载微调 checkpoint）
2. `curl /v1/models` 健康检查
3. 跑 `eval_vlm_subtask_openloop.py`

---

## 9. 后续建议

1. 将 `eval_generate_max_samples` 提到 `200~1000` 做稳定评估  
2. 增加 `invalid_json_rate` / `out_of_range_id_rate` 指标  
3. 训练时固定三视角输入顺序（例如 `image,wrist_image,front_image`）并与推理侧保持一致，避免 camera order 偏移

