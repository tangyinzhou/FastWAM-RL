# RobotWin 评估报错总结（2026-05-22）

## 背景

在运行 RobotWin 多卡评估时（`MULTIRUN.num_gpus=8`），任务启动失败，Hydra 抛出异常并中止。

## 触发参数（日志中可见）

- `task=robotwin_uncond_3cam_384_1e-4`
- `ckpt=./checkpoints/fastwam_release/robotwin_uncond_3cam_384.pt`
- `EVALUATION.dataset_stats_path=./checkpoints/fastwam_release/robotwin_uncond_3cam_384_dataset_stats.json`
- `MULTIRUN.num_gpus=8`

## 关键报错

```text
FileNotFoundError: Task list file not found: /workspace/tangyinzhou/FastWAM-RL/AdaWAM/third_party/RoboTwin/task_config/_eval_step_limit.yml
```

调用链（节选）：

- `experiments/robotwin/run_robotwin_manager.py:171 -> main`
- `experiments/robotwin/run_robotwin_manager.py:69 -> _load_all_tasks`
- 在 `_load_all_tasks` 中读取 `EVAL_STEP_LIMIT_FILE` 失败，抛出 `FileNotFoundError`

## 根因判断

评估管理器依赖 `third_party/RoboTwin/task_config/_eval_step_limit.yml` 作为任务列表/step 限制配置文件。当前环境中该文件缺失，导致任务列表加载阶段直接失败，尚未进入模型推理阶段。

## 影响范围

- RobotWin manager 流程在初始化阶段终止；
- 与模型权重、数据统计文件、GPU 数量无直接关系；
- 任意依赖该任务列表文件的评估命令都会失败。

## 建议处理

1. 确认 RoboTwin 资源是否完整下载（尤其 `task_config` 目录）。
2. 检查路径是否存在：
   - `third_party/RoboTwin/task_config/_eval_step_limit.yml`
3. 若仓库本应包含该文件但当前缺失：
   - 重新同步子模块/资产；
   - 或从同版本环境拷贝该文件到上述路径。
4. 文件补齐后，原命令可直接重试。

## 结论

此次失败是**配置文件缺失问题**，不是训练/推理逻辑错误，也不是显存或分布式通信问题。优先补齐 `RoboTwin/task_config/_eval_step_limit.yml` 后再重跑评估。

