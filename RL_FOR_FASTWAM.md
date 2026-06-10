# FastWAM RL Training Notes

This document describes the current RLinf integration for training FastWAM on
LIBERO with actor-only GRPO.

## Overview

The current setup trains FastWAM in RLinf using LIBERO simulation and GRPO. The
main configuration is:

- Training config: `RLinf/examples/embodiment/config/libero_10_grpo_fastwam.yaml`
- Model config: `RLinf/examples/embodiment/config/model/fastwam.yaml`
- Launch script: `RLinf/examples/embodiment/run_fastwam_libero_10_grpo.sh`
- RL wrapper: `RLinf/rlinf/models/embodiment/fastwam/fastwam_action_model.py`
- FastWAM training inference path: `FastWAM/src/fastwam/models/wan22/fastwam.py`

The current policy class uses the base `FastWAM` model, not `FastWAMJoint`.

## Launch

Run from the repository root:

```bash
./RLinf/examples/embodiment/run_fastwam_libero_10_grpo.sh
```

The script sets the main paths and environment variables:

- `REPO_PATH`
- `FASTWAM_SRC_PATH`
- `ROBOT_PLATFORM=LIBERO`
- `MUJOCO_GL=egl`
- `PYOPENGL_PLATFORM=egl`
- `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`

It also passes the default FastWAM checkpoint and dataset statistics:

- `FastWAM/checkpoints/fastwam_release/libero_uncond_2cam224.pt`
- `FastWAM/checkpoints/fastwam_release/libero_uncond_2cam224_dataset_stats.json`

Hydra overrides can be appended:

```bash
./RLinf/examples/embodiment/run_fastwam_libero_10_grpo.sh \
  runner.max_epochs=200 \
  actor.optim.lr=5.0e-6
```

## Current Training Setting

The current lightweight training setting is:

```yaml
algorithm:
  adv_type: grpo
  loss_type: actor
  group_size: 4
  rollout_epoch: 1
  update_epoch: 1
  reward_type: chunk_level
  logprob_type: chunk_level

env:
  train:
    total_num_envs: 16
    max_episode_steps: 384
    max_steps_per_rollout_epoch: 384
    video_cfg:
      save_video: False
  eval:
    total_num_envs: 16
    max_episode_steps: 384
    max_steps_per_rollout_epoch: 384

actor:
  micro_batch_size: 1
  global_batch_size: 192
```

FastWAM action settings:

```yaml
actor:
  model:
    action_dim: 7
    num_action_chunks: 32
    num_steps: 10
```

`num_steps=10` matches the FastWAM LIBERO eval default inference-step setting.

## Rollout, Trajectory, Group, and Batch

FastWAM outputs `num_action_chunks=32` actions per policy inference. Therefore
rollout lengths must be divisible by 32.

Current trajectory length:

```text
max_episode_steps = 384
num_action_chunks = 32
policy calls per trajectory = 384 / 32 = 12
```

Current per-iteration sampling:

```text
total_num_envs = 16
rollout_epoch = 1
trajectory count per iteration = 16
group_size = 4
GRPO groups per iteration = 16 / 4 = 4
```

Current chunk-level training samples:

```text
samples per iteration = total_num_envs * rollout_epoch * (max_episode_steps / num_action_chunks)
                      = 16 * 1 * (384 / 32)
                      = 192
```

This is why `actor.global_batch_size` is currently set to `192`: one training
iteration consumes exactly one rollout iteration worth of chunk-level samples.

With 4 actor ranks:

```text
batch per rank = global_batch_size / actor_world_size
               = 192 / 4
               = 48
```

`micro_batch_size=1` means each rank forwards/backwards one sample at a time and
uses gradient accumulation to realize the per-rank batch.

If any of these values change, keep this invariant in mind:

```text
global_batch_size ~= total_num_envs * rollout_epoch * (max_episode_steps / num_action_chunks)
```

Also ensure:

```text
max_steps_per_rollout_epoch % num_action_chunks == 0
max_episode_steps % num_action_chunks == 0
total_num_envs % group_size == 0
global_batch_size % actor_world_size == 0
```

## Reward

The current setup does not use a learned reward model:

```yaml
reward:
  use_reward_model: False

critic:
  use_critic_model: False
```

Reward comes from the LIBERO environment wrapper. The GRPO algorithm uses
environment rewards in `chunk_level` form and computes advantages from grouped
rollouts.

The current GRPO group size is 4, meaning that four trajectories form one
comparison group for relative advantage estimation.

## Logprob Approximation

FastWAM is a diffusion-style action model. The current RL integration uses a
Gaussian surrogate distribution over the final action chunk rather than a true
diffusion-path likelihood.

Rollout:

1. Run FastWAM `infer_action()` to produce `mean_action_chunk`.
2. Build `Normal(mean_action_chunk, exp(actor_logstd))`.
3. Sample the executed action chunk during training.
4. Store `prev_logprobs` and `forward_inputs`.

Training:

1. Re-run FastWAM on stored `forward_inputs` using `infer_action_for_training()`.
2. Recompute `mean_action_chunk`.
3. Compute `logprobs` for the executed rollout actions.
4. GRPO uses the ratio `exp(logprobs - prev_logprobs)`.

This is a surrogate policy distribution. It is not the exact likelihood of the
diffusion denoising path.

## Trainable Parameters

The RL wrapper first freezes all FastWAM parameters and then unfreezes
action-related parameters:

```python
for p in self.fastwam_model.parameters():
    p.requires_grad = False

for name, p in self.fastwam_model.named_parameters():
    if ("action" in name) or ("proprio_encoder" in name):
        p.requires_grad = True
```

Currently trainable:

- Full action expert parameters
- Action-related MoT parameters
- `proprio_encoder`
- `actor_logstd`

Currently frozen:

- `video_expert`
- `vae`
- `text_encoder`
- tokenizer

This means RL updates the full action branch, not only the last few layers.

## Memory-Saving Design

Two separate mechanisms are used.

### Selective Training Inference

`FastWAM.infer_action_for_training()` is used by the RL wrapper's
`default_forward()`.

It is not decorated with `@torch.no_grad()`. Inside it:

- VAE encode, video `pre_dit`, and `prefill_video_cache` run under
  `torch.no_grad()`.
- The action denoising loop keeps gradients enabled.
- `_predict_action_noise_with_cache()` is inlined because that helper itself is
  decorated with `@torch.no_grad()`.

As a result, gradients flow through the full action denoising chain, while the
large frozen video prefill path does not build an autograd graph.

This is different from stopping gradients through early denoising steps. The
current code keeps the full action denoising chain differentiable.

### FSDP Ignored Modules

The wrapper exposes `fsdp_ignored_modules()`:

```python
video_expert, vae, text_encoder
```

The RLinf FSDP strategy reads this method and passes the returned modules as
`ignored_modules` to FSDP.

This prevents frozen large modules, especially the 5B video expert, from being
included in FSDP flat parameter handles. This avoids unnecessary sharding,
all-gather, and optimizer state for frozen components.

## Why Not Train the Video Expert

The current recommendation is to keep `video_expert` frozen during GRPO.

Reasons:

- It is about 5B parameters, so training it greatly increases memory and
  communication cost.
- The current reward is sparse task success from LIBERO, not a video prediction
  loss.
- Updating the video expert with noisy RL signal risks destabilizing the visual
  representation.
- The current surrogate logprob directly optimizes action behavior, so the
  action branch is the most relevant first target.

If visual adaptation becomes necessary, prefer adding LoRA or a small
configurable trainable subset before fully unfreezing `video_expert`.

## Useful Debug Signals

Normal startup logs include:

- `Creating FastWAM model...`
- `Loading checkpoint: ...libero_uncond_2cam224.pt`
- `FastWAM model ready: action_dim=7, num_action_chunks=32`
- `Generating Rollout Epochs: 0/1`

Common config errors:

- `max_steps_per_rollout_epoch must be divisible by actor.model.num_action_chunks`
  means the rollout length is not divisible by 32.
- `X is not divisible by Y` in `run_training()` usually means
  `global_batch_size / actor_world_size` does not divide the rollout size on
  each actor rank.

For the current setting:

```text
max_steps_per_rollout_epoch = 384
num_action_chunks = 32
global_batch_size = 192
actor_world_size = 4
per-rank batch = 48
```

These values are mutually consistent.
