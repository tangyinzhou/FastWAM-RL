# FastWAM 接入 RLinf 使用 GRPO 训练方案

本文档用于交接后续代码实现工作：在 RLinf 中新增 FastWAM policy，使用 LIBERO 模拟器和 actor-only GRPO 训练。

## 已确认需求

- 新 policy：FastWAM，代码位于 `FastWAM/`。
- RL 框架：RLinf，代码位于 `RLinf/`。
- 模拟器/环境：LIBERO。
- 训练任务 suite：`libero_10`。
- 训练算法：actor-only GRPO。
- FastWAM checkpoint：
  - `FastWAM/checkpoints/fastwam_release/libero_uncond_2cam224.pt`
- FastWAM 配置：保持 FastWAM 中 LIBERO 默认配置。
- 第一版 logprob 方案：使用最终 action 的 Gaussian surrogate，不做严格扩散路径 logprob。

## 关键结论

RLinf 当前已经支持 actor-only GRPO。可参考：

- `RLinf/examples/embodiment/config/libero_spatial_grpo_starvla.yaml`

该配置使用：

```yaml
algorithm:
  adv_type: grpo
  loss_type: actor

reward:
  use_reward_model: False

critic:
  use_critic_model: False
```

训练代码中 `GRPO` 不需要 value/critic。`RLinf/rlinf/workers/actor/fsdp_actor_worker.py` 中：

```python
compute_values = self.cfg.algorithm.adv_type == "gae"
```

因此 FastWAM 可以按 actor-only 方式接入，只需要实现 `logprobs`、`prev_logprobs` 和 `forward_inputs`。

## 选定的 logprob 方案

最初讨论过两种方案：

1. 严格扩散采样路径 logprob：记录 denoise chain，每步用 transition distribution 重算 logprob。
2. 最终 action 的 Gaussian surrogate：把 FastWAM 生成的 action chunk 当作 mean，再从 Gaussian 中采样实际执行动作。

最终选定第二种，原因是实现更快、更贴近 RLinf 现有 StarVLA OFT 工程实现。

### 具体定义

rollout 阶段：

1. FastWAM 按默认确定性推理生成 `mean_action_chunk`。
2. 训练模式下构造：

```python
dist = Normal(mean_action_chunk, torch.exp(actor_logstd))
executed_actions = dist.sample()
prev_logprobs = dist.log_prob(executed_actions)
```

3. 环境执行 `executed_actions`。
4. `forward_inputs` 中保存当前训练重算所需内容，包括环境观测、采样动作等。

actor update 阶段：

1. 用当前 FastWAM 参数对同一批 `forward_inputs` 重新生成 `mean_action_chunk`。
2. 对 rollout 时保存的 `executed_actions` 计算：

```python
logprobs = dist.log_prob(executed_actions)
```

3. GRPO 使用：

```python
ratio = exp(logprobs - prev_logprobs)
```

评估阶段：

- 使用 FastWAM 默认确定性推理。
- 不加 Gaussian noise。

注意：该方案不是 FastWAM 原生扩散路径 likelihood，而是 surrogate action distribution。后续如果需要更严格版本，再扩展为 denoise path logprob。

## StarVLA 参考实现

StarVLA OFT 中已有类似最终 action Gaussian surrogate：

- `RLinf/rlinf/models/embodiment/starvla/action_heads/oft.py`

核心模式：

```python
mean_actions = model.action_model.predict_action(action_queries)
dist = Normal(mean_actions, torch.exp(policy.actor_logstd).view(1, 1, -1))
executed_actions = dist.sample() if sample_actions else mean_actions
prev_logprobs = dist.log_prob(executed_actions).to(dtype=torch.float32)
```

FastWAM 第一版可以沿用这个模式。

## FastWAM 默认 LIBERO 配置

相关配置文件：

- `FastWAM/configs/sim_libero.yaml`
- `FastWAM/configs/task/libero_uncond_2cam224_1e-4.yaml`
- `FastWAM/configs/data/libero_2cam.yaml`
- `FastWAM/configs/model/fastwam.yaml`

已确认默认值：

- `EVALUATION.task_suite_name`: 原配置为 `libero_spatial`，RLinf 训练需要改为 `libero_10`。
- `replan_steps`: `10`
- `eval_num_inference_steps`: `10`
- `num_frames`: `33`
- `action_video_freq_ratio`: `4`
- 默认 action horizon 约为 `32`
- 输入 camera：2 camera
- 图像尺寸：224
- state dim：8
- action dim：7

FastWAM LIBERO 数据规范来自 `FastWAM/configs/data/libero_2cam.yaml`：

```yaml
shape_meta:
  images:
    - key: image
      shape: [3, 224, 224]
    - key: wrist_image
      shape: [3, 224, 224]
  action:
    - key: default
      raw_shape: 7
      shape: 7
  state:
    - key: default
      raw_shape: 8
      shape: 8
```

## RLinf LIBERO 观测格式

RLinf 的 LIBERO 环境已经可用，不需要新增环境。相关文件：

- `RLinf/rlinf/envs/libero/libero_env.py`
- `RLinf/examples/embodiment/config/env/libero_spatial.yaml`

`LiberoEnv._wrap_obs` 返回：

```python
obs = {
    "main_images": full_image_tensor,
    "wrist_images": wrist_image_tensor,
    "states": states,
    "task_descriptions": self.task_descriptions,
}
```

FastWAM wrapper 需要把这些字段转换为 FastWAM 的输入：

- `main_images` -> `image`
- `wrist_images` -> `wrist_image`
- `states` -> `state/default`
- `task_descriptions` -> prompt/instruction

## 建议新增/修改文件

### 1. 新增 FastWAM policy package

建议新增：

- `RLinf/rlinf/models/embodiment/fastwam/__init__.py`
- `RLinf/rlinf/models/embodiment/fastwam/fastwam_action_model.py`
- 可选：`RLinf/rlinf/models/embodiment/fastwam/utils.py`

核心类：

```python
class FastWAMForRLActionPrediction(nn.Module, BasePolicy):
    def __init__(...):
        ...

    def forward(self, forward_type=ForwardType.DEFAULT, **kwargs):
        ...

    def default_forward(
        self,
        forward_inputs: dict[str, torch.Tensor],
        compute_logprobs: bool = False,
        compute_entropy: bool = False,
        compute_values: bool = False,
        use_cache: bool = False,
    ) -> dict[str, torch.Tensor | None]:
        ...

    def predict_action_batch(
        self,
        env_obs: dict[str, Any],
        calculate_logprobs: bool = True,
        calculate_values: bool = False,
        return_obs: bool = True,
        mode: str = "train",
        **kwargs: Any,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        ...
```

### 2. 注册模型类型

修改：

- `RLinf/rlinf/config.py`
- `RLinf/rlinf/models/__init__.py`

新增模型类型：

```python
SupportedModel.FASTWAM = SupportedModel.register("fastwam", force=True)
```

并加入 `EMBODIED_MODEL`、builtin model registry。

### 3. 新增配置

建议新增：

- `RLinf/examples/embodiment/config/model/fastwam.yaml`
- `RLinf/examples/embodiment/config/libero_10_grpo_fastwam.yaml`

配置应包含：

```yaml
defaults:
  - env/libero_spatial@env.train
  - env/libero_spatial@env.eval
  - model/fastwam@actor.model
  - training_backend/fsdp@actor.fsdp_config
  - weight_syncer/patch_syncer@weight_syncer
  - override hydra/job_logging: stdout

algorithm:
  adv_type: grpo
  loss_type: actor
  reward_type: chunk_level
  logprob_type: chunk_level
  entropy_type: token_level

env:
  train:
    task_suite_name: libero_10
    group_size: ${algorithm.group_size}
  eval:
    task_suite_name: libero_10
    group_size: 1
    is_eval: True

actor:
  model:
    model_type: fastwam
    checkpoint_path: ${oc.env:REPO_PATH}/FastWAM/checkpoints/fastwam_release/libero_uncond_2cam224.pt
    action_dim: 7
    num_action_chunks: 32
    add_value_head: False

reward:
  use_reward_model: False

critic:
  use_critic_model: False
```

字段名可根据实际 wrapper 最终参数调整。

### 4. rollout worker model branch

检查：

- `RLinf/rlinf/workers/rollout/hf/huggingface_worker.py`

如果需要，让 `SupportedModel.FASTWAM` 走 embodied policy 分支，传入 `mode=train/eval`，类似 `OPENPI/GR00T/DREAMZERO` 等模型。

### 5. actor worker 特殊分支

检查：

- `RLinf/rlinf/workers/actor/fsdp_actor_worker.py`

理想情况下 FastWAM 不需要特殊分支，只要 `default_forward` 返回：

```python
{
    "logprobs": logprobs.float(),
    "entropy": entropy.float() or None,
    "values": None,
}
```

并且 `prev_logprobs` 形状与 `logprobs`、`loss_mask` 对齐即可。

## shape 对齐建议

RLinf actor loss 支持 `logprob_type: chunk_level`。为了简单，FastWAM 可以让：

- `actions`: `[B, T, D]`
- `prev_logprobs`: `[B, T, D]` 或按 RLinf 现有 chunk-level 逻辑要求 reshape
- `forward_inputs["action_for_logprob"]`: `[B, T, D]`

需要重点检查 `RolloutResult`、env worker 和 actor worker 对 chunk action 的 flatten/split 逻辑，确保最后进入 `policy_loss` 时 `logprobs` 与 `advantages` 可广播/匹配。

StarVLA OFT 的动作 shape 处理可作为参考：

- `RLinf/rlinf/models/embodiment/starvla/starvla_action_model.py`
- `RLinf/rlinf/models/embodiment/starvla/action_heads/oft.py`

## 实现注意事项

- FastWAM 当前部署 policy 在 `FastWAM/experiments/robotwin/fastwam_policy/deploy_policy.py`，可参考其加载模型、processor 和 normalizer 的逻辑。
- 该部署 policy 是 RoboTwin 版本，需要为 LIBERO 改输入图像格式。
- FastWAM 模型推理接口在：
  - `FastWAM/src/fastwam/models/wan22/fastwam_joint.py`
  - `infer_action(...)`
- FastWAM processor 在：
  - `FastWAM/src/fastwam/datasets/lerobot/processors/fastwam_processor.py`
- 需要加载 dataset stats，用于 action/state normalize/denormalize。若 checkpoint 目录内没有 stats，需要确认 stats 文件路径。
- actor-only 不需要 `prev_values`，可以返回 `None`。
- `actor_logstd` 建议作为 FastWAM wrapper 的可训练参数，初始化可参考 StarVLA：

```python
self.actor_logstd = nn.Parameter(torch.full((self.action_dim,), -2.5, dtype=policy_param_dtype))
```

## 后续可选增强

- 将 surrogate logprob 升级为扩散 denoise path logprob。
- 加 value head 后支持 GAE/PPO。
- 加 FastWAM install/Docker/e2e/docs。
- 支持 `libero_spatial/libero_object/libero_goal/libero_10` 多 suite 配置。

