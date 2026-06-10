# FastWAM + LIBERO v2 辅助头改造与联调总结

## 1. 目标与需求

本轮对话的核心目标是：

1. 在现有 FastWAM 架构上最小侵入新增两个二分类辅助头（Transformer 结构）：
   - `annotation.is_fine`
   - `annotation.is_subtask_first_frame`
2. 训练时加载已有主模型 checkpoint，冻结主干，仅训练辅助头。
3. 推理时先跑辅助头，再根据结果决定后续推理分支（保留原接口兼容）。
4. 适配 `data/libero_v2` 数据到现有训练/评测流程。
5. 改进评估方法（固定子集/全量验证、全局 TP/FP/FN、pos_weight）。

---

## 2. 已完成的主要改动

## 2.1 模型与训练

- 在 `FastWAM` 中新增 aux head 配置与模块：
  - 共享 Transformer encoder
  - 两个分类 head（fine / first_frame）
- 支持 `train_aux_head_only`：
  - 主模型参数冻结
  - 仅 aux head 参数进入优化器
- 支持 checkpoint 保存/加载 aux 权重（兼容缺失 aux 权重的旧 ckpt）。

## 2.2 数据与配置

- 增加 `libero_v2` 数据适配与转换脚本（转为可被现有 pipeline 直接加载的格式）。
- 新增任务配置 `libero_v2_auxhead_2cam224_1e-4` 用于 aux head 训练。
- 标签在 dataset/processor 链路中正确透传到训练与评估阶段。

## 2.3 评估逻辑升级

- 支持 `eval_mode`：
  - `random_single`（默认，保持原 FastWAM 行为）
  - `fixed_subset`
  - `full`
- 精确率/召回率改为全局统计：
  - 先跨 rank 聚合 TP/FP/FN，再算 precision/recall
- `is_subtask_first_frame` 支持 `pos_weight`；
  - 也支持自动估计 `auto_pos_weight_is_subtask_first_frame`（按训练集负正比估计并裁剪）。

---

## 3. 推理脚本路由改造（按 aux 结果分支）

已在 `experiments/libero/eval_libero_single.py` 实现：

1. 每个 chunk 推理前先调用 aux heads。
2. `aux_first` 当前仅打印（`prob` 与 `pred`），预留后续业务接口。
3. `aux_fine` 用于路由：
   - `pred=1` -> `infer_joint`
   - `pred=0` -> `infer_action`
4. 新增开关：
   - `EVALUATION.use_aux_head_routing=false`（默认关闭，不影响原流程）
5. 与 `compare_joint_action_diff` 互斥检查，避免逻辑冲突。

---

## 4. 关键问题与修复

## 4.1 dtype 报错

问题：
- `RuntimeError: mat1 and mat2 must have the same dtype, but got BFloat16 and Float`

原因：
- aux 路由中输入为 bf16，而 `aux_image_proj` 权重为 fp32。

修复：
- 在 `fastwam.py::_predict_aux_logits` 中对 aux 分支输入自动对齐到 aux 模块权重 dtype（image/context/proprio）。

---

## 5. 当前观察与解释

你提供的两类日志结论如下：

1. **训练日志（terminal 2）整体是变好的**
   - `aux_fine` 的 precision/recall 上升明显，`val_loss` 下降，说明辅助头在离线验证集上学习有效。

2. **在线 eval 路由（terminal 5）大多数仍走 `infer_action`**
   - 不是逻辑没生效；日志里有少量 `aux_fine pred=1 -> infer_joint`，说明路由已生效。
   - 主要是在线场景下 `aux_fine prob` 多数低于阈值（默认 0.5），因此判 0。

可能原因：
- 在线分布与离线验证分布存在偏移；
- 当前 ckpt 阶段/阈值对在线场景偏保守。

---

## 6. 建议的下一步

1. 使用更新的 checkpoint（如 `step_000500.pt` 或更后）做在线评估。
2. 试不同阈值进行 A/B（如 `model.aux_head.threshold_is_fine=0.1`）观察路由占比与成功率变化。
3. 可选增强：在 eval 结果 JSON 中记录每个 trial 的路由统计（joint/action 次数与占比），减少手工读日志成本。

---

## 7. 当前状态

- 代码链路已打通：训练、评估、aux 前置路由、dtype 兼容均可运行。
- 你当前已能看到在线路由日志并成功跑出多个 rollout 视频，说明整体闭环可用。
