# RobotWin Eval Log 分析范式（对齐 LIBERO 文档风格）

本文档给出 RobotWin 评测的标准化分析范式，并用一次真实失败样例（`2026-05-22`）演示如何落地。  
目标是把「启动参数 -> 关键报错 -> 调用链 -> 根因 -> 影响范围 -> 修复与复验」形成可复用模板。

---

## 0. 适用范围与说明

- 入口脚本：
  - 单任务：`experiments/robotwin/eval_robotwin_single.py`
  - 多任务管理器：`experiments/robotwin/run_robotwin_manager.py`
- 配置文件：`configs/sim_robotwin.yaml`
- 与 LIBERO 差异：
  - RobotWin 已支持 `compare_joint_action_diff`（含 alias `compare_action_diff_each_chunk`）、`execute_action_from`、`log_action_diff_per_step`、`record_policy_actions`；
  - 当前仍不支持 `execute_both_actions_each_chunk`（RoboTwin 评测环境无现成 snapshot/restore 接口）；
  - 分析重点应放在：任务装载、RoboTwin 资源完整性、action diff 统计与结果聚合。

---

## 1. 运行命令（记录原始现场）

建议在分析文档里固定保留“可复现命令”：

```bash
python experiments/robotwin/run_robotwin_manager.py \
  task=robotwin_uncond_3cam_384_1e-4 \
  ckpt=./checkpoints/fastwam_release/robotwin_uncond_3cam_384.pt \
  EVALUATION.dataset_stats_path=./checkpoints/fastwam_release/robotwin_uncond_3cam_384_dataset_stats.json \
  MULTIRUN.enabled=true \
  MULTIRUN.num_gpus=8
```

如果是单任务调试，可切到：

```bash
python experiments/robotwin/eval_robotwin_single.py \
  task=robotwin_uncond_3cam_384_1e-4 \
  ckpt=./checkpoints/fastwam_release/robotwin_uncond_3cam_384.pt \
  gpu_id=0 \
  EVALUATION.task_name=click_alarmclock \
  EVALUATION.task_config=demo_randomized
```

---

## 2. 启动配置核对（分析第一步）

建议先在日志中确认以下关键信息：

| 项 | 预期 |
|----|------|
| `ckpt` | 路径存在且可读 |
| `EVALUATION.robotwin_root` | 指向真实 RoboTwin 根目录 |
| `EVALUATION.task_name` | manager 模式可为空（表示全任务）；single 模式必须非空 |
| `MULTIRUN.num_gpus` | `> 0` |
| `MULTIRUN.max_tasks_per_gpu` | `> 0` |
| 输出目录 | `evaluate_results/robotwin/<ckpt_tag>/<run_ts>/` |

在 manager 模式下，重点观察：

1. 是否成功读取任务列表（`task_config/_eval_step_limit.yml`）
2. 子进程是否按 `clean -> random` 两阶段推进
3. 每个阶段是否成功解析 `_result_clean.txt` / `_result_random.txt`

---

## 3. 关键报错摘录（样例：2026-05-22）

```text
FileNotFoundError: Task list file not found: /workspace/tangyinzhou/FastWAM-RL/AdaWAM/third_party/RoboTwin/task_config/_eval_step_limit.yml
```

调用链（核心节点）：

- `experiments/robotwin/run_robotwin_manager.py:171 -> main`
- `experiments/robotwin/run_robotwin_manager.py:69 -> _load_all_tasks`
- `_load_all_tasks` 在读取 `task_config/_eval_step_limit.yml` 时失败并抛错

---

## 4. 根因分析（按“最短失败路径”写）

最短失败路径：

1. manager 启动后，`EVALUATION.task_name` 为空 -> 进入“全任务评测”分支
2. 触发 `_load_all_tasks(robotwin_root)`
3. 固定读取 `robotwin_root/task_config/_eval_step_limit.yml`
4. 文件缺失 -> `FileNotFoundError` -> 整体评测提前终止

结论：

- 失败发生在“任务列表加载阶段”，尚未进入模型推理；
- 不是 ckpt、显存、分布式通信或推理逻辑导致；
- 属于 RoboTwin 资产/路径完整性问题。

---

## 5. 影响范围评估

- manager 全任务流程不可用（启动即失败）
- 任意依赖 `_eval_step_limit.yml` 自动枚举任务的命令都会失败
- 若手动指定单任务（`EVALUATION.task_name=<task>`）可能绕过该检查，但不代表资源完整

---

## 6. 修复动作与复验

### 6.1 修复动作

1. 补齐文件：`third_party/RoboTwin/task_config/_eval_step_limit.yml`
2. 若目录整体缺失：重新同步 RoboTwin 资产（或从同版本环境拷贝 `task_config`）
3. 再次确认 `EVALUATION.robotwin_root` 指向正确路径

### 6.2 最小复验命令

优先单任务 smoke test：

```bash
python experiments/robotwin/eval_robotwin_single.py \
  task=robotwin_uncond_3cam_384_1e-4 \
  ckpt=./checkpoints/fastwam_release/robotwin_uncond_3cam_384.pt \
  gpu_id=0 \
  EVALUATION.task_name=click_alarmclock \
  EVALUATION.task_config=demo_clean \
  EVALUATION.eval_num_episodes=2
```

再跑 manager 小规模验证：

```bash
python experiments/robotwin/run_robotwin_manager.py \
  task=robotwin_uncond_3cam_384_1e-4 \
  ckpt=./checkpoints/fastwam_release/robotwin_uncond_3cam_384.pt \
  MULTIRUN.enabled=true \
  MULTIRUN.num_gpus=1 \
  MULTIRUN.max_tasks_per_gpu=1
```

---

## 7. 标准输出检查点（成功后）

重点看：

- `evaluate_results/robotwin/<ckpt_tag>/<run_ts>/manager.log`
- `evaluate_results/robotwin/<ckpt_tag>/<run_ts>/summary.csv`
- `evaluate_results/robotwin/<ckpt_tag>/<run_ts>/summary.json`
- `evaluate_results/robotwin/<ckpt_tag>/<run_ts>/failed_tasks.txt`

判定建议：

1. `manager.log` 出现 `manager finished successfully`
2. `summary.json` 包含 `per_task` 与 `overall`，且 clean/random 均可解析为数值
3. `failed_tasks.txt` 为空（或仅包含可接受的已知跳过任务）

---

## 8. RobotWin 分析模板（可直接复制）

后续每次评测可以按以下结构填：

```markdown
# RobotWin Eval Log 分析（YYYY-MM-DD）

## 运行命令
...

## 启动配置
- ckpt:
- robotwin_root:
- task_name:
- task_config:
- num_gpus / max_tasks_per_gpu:

## 关键日志
...

## 调用链与根因
...

## 影响范围
...

## 修复动作
...

## 复验结果
- 单任务 smoke:
- manager 小规模:
- 全量结果:

## 结论
...
```

---

## 9. 当前样例结论（2026-05-22）

此次 RobotWin 失败根因为：`third_party/RoboTwin/task_config/_eval_step_limit.yml` 缺失。  
属于资源文件缺失，不是模型推理故障；补齐该文件后按第 6 节复验即可。

---

## 10. joint-only vs action-only 成功差异分析（RobotWin）

目标：对比同一组 episode（同 seed 采样顺序）下，`joint` 执行与 `action_only` 执行的成功差异，并导出动作曲线与差分曲线。

### 10.1 第 1 步：joint 分支执行（记录动作）

```bash
python experiments/robotwin/eval_robotwin_single.py \
  task=robotwin_uncond_3cam_384_1e-4 \
  ckpt=./checkpoints/fastwam_release/robotwin_uncond_3cam_384.pt \
  gpu_id=0 \
  seed=42 \
  EVALUATION.task_name=click_alarmclock \
  EVALUATION.task_config=demo_randomized \
  EVALUATION.eval_num_episodes=100 \
  EVALUATION.compare_joint_action_diff=true \
  EVALUATION.execute_action_from=joint \
  EVALUATION.record_policy_actions=true \
  EVALUATION.output_dir=<RUN_ROOT>/joint_only
```

### 10.2 第 2 步：action-only 分支执行（记录动作）

```bash
python experiments/robotwin/eval_robotwin_single.py \
  task=robotwin_uncond_3cam_384_1e-4 \
  ckpt=./checkpoints/fastwam_release/robotwin_uncond_3cam_384.pt \
  gpu_id=0 \
  seed=42 \
  EVALUATION.task_name=click_alarmclock \
  EVALUATION.task_config=demo_randomized \
  EVALUATION.eval_num_episodes=100 \
  EVALUATION.compare_joint_action_diff=true \
  EVALUATION.execute_action_from=action_only \
  EVALUATION.record_policy_actions=true \
  EVALUATION.output_dir=<RUN_ROOT>/action_only
```

### 10.3 第 3 步：自动找成功不一致 episode 并画图

```bash
python experiments/robotwin/analyze_joint_action_only_diff_trials.py \
  --joint-run-dir <RUN_ROOT>/joint_only/click_alarmclock \
  --action-only-run-dir <RUN_ROOT>/action_only/click_alarmclock \
  --output-dir <RUN_ROOT>/analysis
```

输出：

- `episode_XXX_action_traces.png`：joint vs action-only 各维动作曲线
- `episode_XXX_action_diff_dims.png`：各维 `(joint - action_only)` 差分曲线
- `episode_XXX_action_diff_magnitude.png`：每 step 的 `L2 / MaxAbs` 差分强度
- `mismatch_summary.json`：成功不一致 episode 列表与统计

### 10.4 依赖的中间结果文件

每次 RobotWin eval 目录中会生成：

- `joint_action_diff_report.json`：每个 episode 的动作序列（来自 policy 侧记录）
- `_episode_results.json`：每个 episode 的 success/seed 明细（来自 eval_policy）

分析脚本优先读取 `_episode_results.json` 判断 success。

### 10.5 针对单个 episode 生成“执行画面 + 动态 diff 曲线”视频

脚本：`experiments/robotwin/make_joint_action_diff_video.py`

```bash
python experiments/robotwin/make_joint_action_diff_video.py \
  --joint-run-dir <RUN_ROOT>/joint_only/click_alarmclock \
  --action-only-run-dir <RUN_ROOT>/action_only/click_alarmclock \
  --episode-idx 26 \
  --fps 24
```

默认输出：

`<RUN_ROOT>/analysis/episode_026_joint_action_diff_video.mp4`

视频内容：

- 上半部分：joint / action-only 执行视频并排
- 下半部分：`per_step_l2` 与 `per_step_max_abs` 曲线
- 当前 step 随帧推进实时更新（含当前 step 数值）

