# LIBERO Eval Log 分析：`compare_joint_action_diff`

本文档对应一次实际评测 log（`2026-05-18`，输出目录 `evaluate_results/libero/libero_uncond_2cam224_1e-4/20260518_105703/`），用于说明 `EVALUATION.compare_joint_action_diff=true` 时的行为与结果解读。

## 运行命令

```bash
CUDA_VISIBLE_DEVICES=7 python experiments/libero/eval_libero_single.py \
  task=libero_uncond_2cam224_1e-4 \
  ckpt=./checkpoints/fastwam_release/libero_uncond_2cam224.pt \
  gpu_id=0 \
  seed=42 \
  EVALUATION.task_suite_name=libero_10 \
  EVALUATION.task_id=0 \
  EVALUATION.num_trials=50 \
  EVALUATION.dataset_stats_path=./checkpoints/fastwam_release/libero_uncond_2cam224_dataset_stats.json \
  EVALUATION.visualize_future_video=true \
  EVALUATION.replan_steps=32 \
  EVALUATION.compare_joint_action_diff=true
```

## 1. 启动配置

Log 中的关键行：

```
Action diff comparison: every replan runs infer_joint + infer_action (same seed);
simulator executes action from: joint (default while comparing).
Joint infer schedule: every replan uses infer_joint (video+action).
```

含义：

| 项 | 行为 |
|----|------|
| 每个 replan | 先 `infer_action`，再 `infer_joint`（`seed = 42 + replan_idx`，扩散噪声对齐） |
| 仿真执行 | 默认使用 **joint** 分支的 action（非 action-only） |
| 未来视频 | `visualize_future_video=true` 且默认 `stride=1` → 每个 chunk 保存 gt-pred 对比视频 |

模型从 `libero_uncond_2cam224.pt` 加载成功。`skip_dit_load_from_pretrain=True` 是 eval 配置中的正常行为：先按结构初始化，再由 checkpoint 覆盖权重。

MoT 规模（log）：video expert ~5.00B，action expert ~1.02B，30 层。

## 2. Episode 0 进度与 replan 次数

- 进度条总量 **730** = `num_steps_wait(30)` + `libero_10` 最大控制步数 **700**
- 前 30 步为 dummy action（等待仿真稳定），从 step 30 起执行策略
- 本 episode 共 **11 次 replan**（replan 0～10），`replan_steps=32`：
  - 约 `32×10 + 末段` 个控制步后 `done=True`（log 约在总 step 365 处结束）
- Episode 级 action diff 汇总：

  ```
  chunks=11  mean_max_abs=0.004328  max_max_abs=0.007324
  ```

  即 11 个 chunk 中，**单 chunk 内最大逐元素差** 平均约 **0.0043**，最坏约 **0.0073**（反归一化后的环境 action，7 维）。

## 3. 逐 chunk 的 action diff

| replan | max_abs | mean_abs | mean_l2 | max_l2 |
|--------|---------|----------|---------|--------|
| 0 | 0.00366 | 0.00027 | 0.00153 | 0.00380 |
| 1 | 0.00366 | 0.00033 | 0.00163 | 0.00450 |
| 2 | 0.00366 | 0.00031 | 0.00154 | 0.00428 |
| 3 | **0.00732** | 0.00032 | 0.00191 | **0.00737** |
| 4 | 0.00366 | 0.00034 | 0.00168 | 0.00425 |
| 5 | 0.00366 | 0.00038 | 0.00193 | 0.00520 |
| 6 | 0.00366 | 0.00026 | 0.00140 | 0.00411 |
| 7 | **0.00732** | 0.00037 | 0.00170 | **0.00761** |
| 8 | 0.00366 | 0.00028 | 0.00150 | 0.00394 |
| 9 | 0.00366 | 0.00037 | 0.00204 | 0.00417 |
| 10 | 0.00366 | 0.00034 | 0.00170 | 0.00553 |

### 解读

1. **整体差异很小**：`mean_abs` 约 **2.5e-4～3.8e-4**，32 步中绝大多数维度上 joint 与 action-only 几乎一致。
2. **`max_abs` 常落在 0.003662 / 0.007324**：可能与 **`binarize_gripper=true`**、夹爪符号变换（`invert_gripper_action`）等后处理有关，表现为少数维度的台阶式差异，而非整条轨迹大幅偏离。
3. **replan 3、7 略大**（max_abs ≈ 0.0073）：可能对应任务中段状态更难、video 分支经 MoT 对 action 有轻微牵引；仍远小于典型末端位姿 delta 量级。
4. **与 FastWAM 设计一致**：uncond 设定下 joint 与 action-only 应对齐；观测到的 diff 更像数值/后处理残差 + MoT 耦合，而非两套独立策略。

## 4. 提前结束与视频帧对齐

```
Align predicted clip length to executed steps: episode=0 replan=10 done=True expected=5 pred_full=9
```

- 每 chunk 模型预测 **9** 帧未来视频：`replan_steps=32`，`action_video_freq_ratio=4` → `1 + 32/4 = 9`
- 最后一次 replan 任务 **提前成功**，只执行了与 **5** 帧对应的 gt 采集；故将 pred **截断为 5** 帧，保证 gt/pred 长度一致
- 属正常逻辑，非错误

## 5. 输出文件

**Trial 0（success=True）**

| 类型 | 路径模式 |
|------|----------|
| Rollout 视频 | `.../libero_10/videos/...task0_trial0...success=True....mp4` |
| 逐 replan gt-pred | `.../predicted_videos/...--replan=0000--gt-pred.mp4` ～ `0010` |
| 全 replan 拼接 | `...--replan=all--gt-pred.mp4` |

完整 50 trials 结束后，指标汇总在：

`evaluate_results/.../libero_10/gpu0_task0_results.json` → 字段 `joint_action_diff`

## 6. 性能粗算

- 每个 replan 运行 **2 次**完整扩散（`infer_action` + `infer_joint`）→ 推理耗时约为仅 joint 的 **~2×**
- Log 中 replan 间隔约 **2～3 s/次**（含环境 step，GPU 7）

## 7. 结论

在 **`seed=42`、仿真执行 joint action、`replan_steps=32`** 的设置下：

- `infer_joint` 与 `infer_action` 预测的 action **高度一致**（mean abs diff ~3e-4，max ~0.004～0.007）
- MoT 联合推理相对纯 action 分支 **无显著偏离**
- Trial 0 **成功**；未来视频对比按 11 个 chunk 正常写出

## 8. 可选后续排查

若需确认「差异是否集中在 gripper 维」：

1. 在 eval 中增加 **按维度的 diff 日志**
2. 临时设 `EVALUATION.binarize_gripper=false`，观察 `max_abs` 是否仍卡在 0.003662 / 0.007324

## 9. 双分支执行模式（`execute_both_actions_each_chunk`）

在上述 diff-only 模式的基础上，进一步加 `execute_both_actions_each_chunk=true`，可让每个 chunk **两条 action 都在仿真中执行**（一条为主轨迹，另一条从同一时刻的 env snapshot shadow-execute），并保存对比视频/图片。

### 运行命令

```bash
CUDA_VISIBLE_DEVICES=7 python experiments/libero/eval_libero_single.py \
  task=libero_uncond_2cam224_1e-4 \
  ckpt=./checkpoints/fastwam_release/libero_uncond_2cam224.pt \
  gpu_id=0 \
  seed=42 \
  EVALUATION.task_suite_name=libero_10 \
  EVALUATION.task_id=0 \
  EVALUATION.num_trials=50 \
  EVALUATION.dataset_stats_path=./checkpoints/fastwam_release/libero_uncond_2cam224_dataset_stats.json \
  EVALUATION.visualize_future_video=true \
  EVALUATION.replan_steps=32 \
  EVALUATION.compare_joint_action_diff=true \
  EVALUATION.execute_both_actions_each_chunk=true
```

如需同时保存逐帧图片（文件名含 diff 大小），加：

```bash
  EVALUATION.save_dual_action_chunk_images=true
```

如果只想保存 diff 超过阈值的帧（及前后各 2 帧上下文，共 5 帧），加：

```bash
  EVALUATION.save_dual_action_chunk_images=true \
  EVALUATION.dual_image_diff_threshold=0.005
```

- `dual_image_diff_threshold`：max_abs diff 阈值。设置后：
  - **视频**：只保存至少有一个 step diff ≥ 阈值的 chunk 的对比视频，低于阈值的 chunk 整条视频跳过
  - **图片**：只保存 diff ≥ 阈值的 step 及其前后 context 帧
- `dual_image_context_frames`：图片模式中，触发 step 前后各保存的帧数（默认 2 → 触发帧 + 前后各 2 = 5 帧）

例如设 `dual_image_diff_threshold=0.005 dual_image_context_frames=3` → 只有某 chunk 存在 step diff ≥ 0.005 时才保存该 chunk 的视频和图片（图片保存触发帧及前后各 3 帧，共 7 帧）。
若 `dual_image_diff_threshold=null`（默认），则保存所有 chunk 的全部帧。

### 行为说明

每个 replan chunk：

1. 预测两组 action（`infer_joint` + `infer_action`，同 seed）
2. 主轨迹执行所选分支（默认 `joint`）
3. 从同一时刻 env snapshot **shadow-execute** 另一条分支（不影响主轨迹）
4. 保存拼接对比视频（`joint` 左、`action_only` 右，每帧叠加 per-step diff，fps=2）
5. 若 `save_dual_action_chunk_images=true`，还保存逐帧 PNG 图片

### 输出路径

| 类型 | 路径 |
|------|------|
| 对比视频 | `.../predicted_videos/dual_action_chunk_rollouts/...--replan=XXXX--joint-vs-action.mp4` |
| 逐帧图片 | `.../predicted_videos/dual_action_chunk_images/...--replan=XXXX--step=YYY--maxabs=Z.ZZZZ--l2=W.WWWW--task=....png` |

图片文件名中：

- `maxabs=0.0037`：该 step 的 action diff 最大绝对值
- `l2=0.0045`：该 step 的 action diff L2 范数

方便按 diff 大小排序/筛选。

### 性能影响

- 每个 replan：**2× 推理** + **2× 环境执行**（shadow exec 含 MuJoCo step + 渲染）
- 比纯 compare 模式再慢约 **50%**（额外的 env step + 保存 I/O）

## 相关配置

见 `configs/sim_libero.yaml`：

- `compare_joint_action_diff` / `compare_action_diff_each_chunk`：每 chunk 跑 joint + action-only 比较 diff
- `execute_both_actions_each_chunk`：两条分支都在仿真中执行并保存对比
- `save_dual_action_chunk_images`：额外保存逐帧 PNG（文件名含 diff 大小）
- `dual_image_diff_threshold`：仅保存 diff ≥ 阈值的帧及其上下文；`null` = 全部保存
- `dual_image_context_frames`：触发帧前后各保存的帧数（默认 2 → 共 5 帧）
- `execute_action_from`：`joint` | `action_only` | `schedule`
- `log_action_diff_per_step`：终端打印每一 step 的 diff
- `visualize_future_video_stride`：与交替 joint/action-only **推理**相关（与 compare 模式解耦）
- `record_policy_actions`：在结果 JSON 中记录每个 trial 实际执行的 action 序列（用于后处理画图）
- `text_condition_mode`：推理文本条件模式（`full` | `none` | `first_steps`）
- `text_condition_first_steps`：仅在 `text_condition_mode=first_steps` 时生效，表示前多少个策略步保留文本条件

## 10. joint-only vs action-only 成功差异分析

如果你想比较「同一组 50 个初始状态」下，纯 `joint` 与纯 `action-only` 哪些 trial 成功结果不同，并画动作曲线/差分曲线，建议如下流程。

### 第 1 步：joint-only eval（记录 action）

```bash
CUDA_VISIBLE_DEVICES=7 python experiments/libero/eval_libero_single.py \
  task=libero_uncond_2cam224_1e-4 \
  ckpt=./checkpoints/fastwam_release/libero_uncond_2cam224.pt \
  gpu_id=0 \
  seed=42 \
  EVALUATION.task_suite_name=libero_10 \
  EVALUATION.task_id=0 \
  EVALUATION.num_trials=50 \
  EVALUATION.dataset_stats_path=./checkpoints/fastwam_release/libero_uncond_2cam224_dataset_stats.json \
  EVALUATION.visualize_future_video=false \
  EVALUATION.compare_joint_action_diff=false \
  EVALUATION.execute_both_actions_each_chunk=false \
  EVALUATION.record_policy_actions=true \
  EVALUATION.alternate_joint_infer=true \
  EVALUATION.joint_infer_chunks=1 \
  EVALUATION.action_only_infer_chunks=0 \
  EVALUATION.output_dir=<RUN_ROOT>/joint_only
```

### 第 2 步：action-only eval（记录 action）

```bash
CUDA_VISIBLE_DEVICES=7 python experiments/libero/eval_libero_single.py \
  task=libero_uncond_2cam224_1e-4 \
  ckpt=./checkpoints/fastwam_release/libero_uncond_2cam224.pt \
  gpu_id=0 \
  seed=42 \
  EVALUATION.task_suite_name=libero_10 \
  EVALUATION.task_id=0 \
  EVALUATION.num_trials=50 \
  EVALUATION.dataset_stats_path=./checkpoints/fastwam_release/libero_uncond_2cam224_dataset_stats.json \
  EVALUATION.visualize_future_video=false \
  EVALUATION.compare_joint_action_diff=false \
  EVALUATION.execute_both_actions_each_chunk=false \
  EVALUATION.record_policy_actions=true \
  EVALUATION.alternate_joint_infer=false \
  EVALUATION.output_dir=<RUN_ROOT>/action_only
```

### 第 3 步：自动找成功不一致 trial 并画图

```bash
python experiments/libero/analyze_joint_action_only_diff_trials.py \
  --joint-results <RUN_ROOT>/joint_only/libero_10/gpu0_task0_results.json \
  --action-only-results <RUN_ROOT>/action_only/libero_10/gpu0_task0_results.json \
  --output-dir <RUN_ROOT>/analysis
```

输出：

- `trial_XXX_action_traces.png`：joint vs action-only 各维 action 曲线
- `trial_XXX_action_diff_dims.png`：各维 `(joint - action_only)` 差分曲线
- `trial_XXX_action_diff_magnitude.png`：每 step 的 `L2` / `MaxAbs` 差分强度
- `mismatch_summary.json`：成功不一致 trial 列表及统计

## 11. 针对单个 trial 的可视化工具

### 11.1 导出指定 step 区间为图片

脚本：`experiments/libero/export_joint_action_steps_as_images.py`

```bash
python experiments/libero/export_joint_action_steps_as_images.py \
  --run-root <RUN_ROOT> \
  --task-suite libero_10 \
  --task-id 0 \
  --trial-idx 26 \
  --step-start 200 \
  --step-end 300
```

默认输出到：

`<RUN_ROOT>/analysis/trial_026_steps_200_300/`

包含：

- `...__joint.png`
- `...__action_only.png`
- `...__joint_vs_action.png`（左右拼接）

### 11.2 生成“执行画面 + 动态 diff 曲线”的单视频

脚本：`experiments/libero/make_joint_action_diff_video.py`

```bash
python experiments/libero/make_joint_action_diff_video.py \
  --run-root <RUN_ROOT> \
  --task-suite libero_10 \
  --task-id 0 \
  --trial-idx 26 \
  --fps 24
```

默认输出：

`<RUN_ROOT>/analysis/trial_026_joint_action_diff_video.mp4`

视频内容：

- 上半部分：joint / action-only 执行视频并排
- 下半部分：`per_step_l2` 与 `per_step_max_abs` 曲线
- 当前 step 随帧推进实时更新（含当前 step 竖线与数值）

## 12. 推理文本条件控制

`eval_libero_single.py` 支持在推理时控制文本条件强度：

- `EVALUATION.text_condition_mode=full`：全程使用文本（默认）
- `EVALUATION.text_condition_mode=none`：全程不使用文本
- `EVALUATION.text_condition_mode=first_steps`：仅前 `EVALUATION.text_condition_first_steps` 个策略步使用文本

注意：这里的 `steps` 指策略执行步，不包含前面的 `num_steps_wait` dummy 步。

### joint 解码 + 不加文本（示例命令）

```bash
CUDA_VISIBLE_DEVICES=7 python experiments/libero/eval_libero_single.py \
  task=libero_uncond_2cam224_1e-4 \
  ckpt=./checkpoints/fastwam_release/libero_uncond_2cam224.pt \
  gpu_id=0 \
  seed=42 \
  EVALUATION.task_suite_name=libero_10 \
  EVALUATION.task_id=0 \
  EVALUATION.num_trials=50 \
  EVALUATION.dataset_stats_path=./checkpoints/fastwam_release/libero_uncond_2cam224_dataset_stats.json \
  EVALUATION.visualize_future_video=false \
  EVALUATION.compare_joint_action_diff=false \
  EVALUATION.execute_both_actions_each_chunk=false \
  EVALUATION.alternate_joint_infer=true \
  EVALUATION.joint_infer_chunks=1 \
  EVALUATION.action_only_infer_chunks=0 \
  EVALUATION.text_condition_mode=none
```

## 13. 文本条件三设置对比（相对 full 的动态 diff 视频）

目标：在同一条 sample 上比较 3 个 setting：

- `full_text`：全程文本条件
- `no_text`：全程无文本条件
- `first32_text`：仅前 32 个策略步有文本条件

然后分别计算：

- `no_text` 相对 `full_text` 的 action diff
- `first32_text` 相对 `full_text` 的 action diff

并生成两条与 `trial_047_joint_action_diff_video.mp4` 风格类似的动态视频（上半部分双分支执行画面，下半部分 diff 曲线实时更新）。

### 13.1 准备变量

```bash
TRIAL_IDX=0
NUM_TRIALS=$((TRIAL_IDX + 1))
RUN_ROOT="./evaluate_results/libero/text_cond_ablation_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$RUN_ROOT"
```

### 13.2 评测 full_text（作为参考分支）

```bash
CUDA_VISIBLE_DEVICES=7 python experiments/libero/eval_libero_single.py \
  task=libero_uncond_2cam224_1e-4 \
  ckpt=./checkpoints/fastwam_release/libero_uncond_2cam224.pt \
  gpu_id=0 \
  seed=42 \
  EVALUATION.task_suite_name=libero_10 \
  EVALUATION.task_id=0 \
  EVALUATION.num_trials=${NUM_TRIALS} \
  EVALUATION.dataset_stats_path=./checkpoints/fastwam_release/libero_uncond_2cam224_dataset_stats.json \
  EVALUATION.visualize_future_video=false \
  EVALUATION.compare_joint_action_diff=false \
  EVALUATION.execute_both_actions_each_chunk=false \
  EVALUATION.record_policy_actions=true \
  EVALUATION.alternate_joint_infer=true \
  EVALUATION.joint_infer_chunks=1 \
  EVALUATION.action_only_infer_chunks=0 \
  EVALUATION.text_condition_mode=full \
  EVALUATION.output_dir="$RUN_ROOT/full_text"
```

### 13.3 评测 no_text

```bash
CUDA_VISIBLE_DEVICES=7 python experiments/libero/eval_libero_single.py \
  task=libero_uncond_2cam224_1e-4 \
  ckpt=./checkpoints/fastwam_release/libero_uncond_2cam224.pt \
  gpu_id=0 \
  seed=42 \
  EVALUATION.task_suite_name=libero_10 \
  EVALUATION.task_id=0 \
  EVALUATION.num_trials=${NUM_TRIALS} \
  EVALUATION.dataset_stats_path=./checkpoints/fastwam_release/libero_uncond_2cam224_dataset_stats.json \
  EVALUATION.visualize_future_video=false \
  EVALUATION.compare_joint_action_diff=false \
  EVALUATION.execute_both_actions_each_chunk=false \
  EVALUATION.record_policy_actions=true \
  EVALUATION.alternate_joint_infer=true \
  EVALUATION.joint_infer_chunks=1 \
  EVALUATION.action_only_infer_chunks=0 \
  EVALUATION.text_condition_mode=none \
  EVALUATION.output_dir="$RUN_ROOT/no_text"
```

### 13.4 评测 first32_text

```bash
CUDA_VISIBLE_DEVICES=7 python experiments/libero/eval_libero_single.py \
  task=libero_uncond_2cam224_1e-4 \
  ckpt=./checkpoints/fastwam_release/libero_uncond_2cam224.pt \
  gpu_id=0 \
  seed=42 \
  EVALUATION.task_suite_name=libero_10 \
  EVALUATION.task_id=0 \
  EVALUATION.num_trials=${NUM_TRIALS} \
  EVALUATION.dataset_stats_path=./checkpoints/fastwam_release/libero_uncond_2cam224_dataset_stats.json \
  EVALUATION.visualize_future_video=false \
  EVALUATION.compare_joint_action_diff=false \
  EVALUATION.execute_both_actions_each_chunk=false \
  EVALUATION.record_policy_actions=true \
  EVALUATION.alternate_joint_infer=true \
  EVALUATION.joint_infer_chunks=1 \
  EVALUATION.action_only_infer_chunks=0 \
  EVALUATION.text_condition_mode=first_steps \
  EVALUATION.text_condition_first_steps=32 \
  EVALUATION.output_dir="$RUN_ROOT/first32_text"
```

### 13.5 生成 no_text vs full_text 动态 diff 视频

```bash
mkdir -p "$RUN_ROOT/compare_no_vs_full" "$RUN_ROOT/analysis"
ln -sfn "$RUN_ROOT/full_text" "$RUN_ROOT/compare_no_vs_full/joint_only"
ln -sfn "$RUN_ROOT/no_text" "$RUN_ROOT/compare_no_vs_full/action_only"

python experiments/libero/make_joint_action_diff_video.py \
  --run-root "$RUN_ROOT/compare_no_vs_full" \
  --task-suite libero_10 \
  --task-id 0 \
  --trial-idx ${TRIAL_IDX} \
  --fps 24 \
  --output-path "$RUN_ROOT/analysis/trial_${TRIAL_IDX}_no_text_vs_full_diff.mp4"
```

### 13.6 生成 first32_text vs full_text 动态 diff 视频

```bash
mkdir -p "$RUN_ROOT/compare_first32_vs_full"
ln -sfn "$RUN_ROOT/full_text" "$RUN_ROOT/compare_first32_vs_full/joint_only"
ln -sfn "$RUN_ROOT/first32_text" "$RUN_ROOT/compare_first32_vs_full/action_only"

python experiments/libero/make_joint_action_diff_video.py \
  --run-root "$RUN_ROOT/compare_first32_vs_full" \
  --task-suite libero_10 \
  --task-id 0 \
  --trial-idx ${TRIAL_IDX} \
  --fps 24 \
  --output-path "$RUN_ROOT/analysis/trial_${TRIAL_IDX}_first32_vs_full_diff.mp4"
```

完成后在 `"$RUN_ROOT/analysis"` 下可得到两条视频：

- `trial_<IDX>_no_text_vs_full_diff.mp4`
- `trial_<IDX>_first32_vs_full_diff.mp4`

---

## 14. 关节运动曲线与视频对齐分析（LIBERO + RobotWin）

本节补充一个独立分析脚本：将原始视频与时序曲线拼接为同一条 mp4，便于直接观察动作阶段与状态变化的对应关系。

脚本路径：

- `experiments/libero/plot_libero_joint_speed_vs_video.py`

### 14.1 输出形式

每个 episode 生成：

- `episode_<ID>_video_plus_curves.mp4`：上半部分为原视频，下半部分为曲线；红色竖线 + 红点表示“当前时刻”。
- `episode_<ID>_joint_speed.csv`：导出的时序数据。

### 14.2 指标定义（当前版本）

- `joint_speed_l2`：机械臂关节速度范数 `||dq/dt||_2`。
- `joint_acceleration_l2`：机械臂关节加速度范数 `||d2q/dt2||_2`。
- 夹爪指标：
  - LIBERO：`gripper_opening = abs(gripper_state[0] - gripper_state[1])`（两指距离，不再用均值）。
  - RobotWin：分别导出 `left_gripper`、`right_gripper`。
- 若数据中存在可匹配的 `goal/target/desired` 字段，则自动附加 `goal_distance`；若无则跳过。

### 14.3 速度/加速度是否包含夹爪

不包含。

- LIBERO：使用 `observation.states.joint_state`（7 维机械臂关节）计算。
- RobotWin：使用 `observation.state` 中两臂 12 个关节维度计算（剔除左右 gripper 维度）。

### 14.4 运行示例

LIBERO（指定 3 条）：

```bash
/workspace/tangyinzhou/FastWAM-RL/envs/fastwam/bin/python \
experiments/libero/plot_libero_joint_speed_vs_video.py \
  --dataset-dir data/libero_mujoco3.3.2/libero_10_no_noops_lerobot \
  --episode-indices 0 193 387 \
  --output-kind video
```

RobotWin（抽样 3 条）：

```bash
/workspace/tangyinzhou/FastWAM-RL/envs/fastwam/bin/python \
experiments/libero/plot_libero_joint_speed_vs_video.py \
  --dataset-dir data/robotwin2.0/robotwin2.0 \
  --num-episodes 3 \
  --output-kind video
```

### 14.5 已生成结果目录

- LIBERO：`evaluate_results/libero/joint_speed_vs_video/libero_10_no_noops_lerobot`
  - `episode_000000_video_plus_curves.mp4`
  - `episode_000193_video_plus_curves.mp4`
  - `episode_000387_video_plus_curves.mp4`
- RobotWin：`evaluate_results/libero/joint_speed_vs_video/robotwin2.0`
  - `episode_000000_video_plus_curves.mp4`
  - `episode_013749_video_plus_curves.mp4`
  - `episode_027499_video_plus_curves.mp4`

### 14.6 备注

- 脚本已适配多 chunk 数据集（不再固定 `chunk-000`）。
- `--camera-key` 不存在时，会自动回退到数据集中第一个可用视频 key（RobotWin 默认会选到 `observation.images.cam_high`）。
