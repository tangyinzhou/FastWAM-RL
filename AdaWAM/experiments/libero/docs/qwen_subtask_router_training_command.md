# Qwen Subtask Router 训练命令

## 多行可读版本

```bash
python scripts/train_qwen_vlm_subtask_router.py \
  --dataset-dir /workspace/tangyinzhou/FastWAM-RL/AdaWAM/data/libero_10_v2_pin_lerobot_512_20av1 \
  --model-path /workspace/tangyinzhou/FastWAM-RL/AdaWAM/checkpoints/Qwen/Qwen2.5-VL-3B-Instruct \
  --output-dir /manifold-obs/tangyinzhou/FastWAM/evaluate_results/libero/qwen_vlm_subtask_router_$(date +%Y%m%d_%H%M%S) \
  --max-samples 0 \
  --frame-stride 4 \
  --camera-count 3 \
  --camera-keys image,wrist_image,front_image \
  --image-max-side 384 \
  --val-progress-low 0.1 \
  --val-progress-high 0.9 \
  --val-ratio 0.2 \
  --val-max-samples-per-rank 20 \
  --max-length 512 \
  --per-device-train-batch-size 1 \
  --gradient-accumulation-steps 2 \
  --no-gradient-checkpointing \
  --num-train-epochs 10 \
  --save-steps 100 \
  --eval-steps 100 \
  --logging-steps 2 \
  --eval-generate-json-acc \
  --eval-generate-max-samples 20 \
  --eval-generate-max-new-tokens 32 \
  --use-bf16 \
  --wandb \
  --wandb-project fast-wam-qwen-router \
  --wandb-run-name qwen25vl_router_$(date +%Y%m%d_%H%M%S) \
  --wandb-mode online
```

## 单行版本

```bash
python scripts/train_qwen_vlm_subtask_router.py --dataset-dir /workspace/tangyinzhou/FastWAM-RL/AdaWAM/data/libero_10_v2_pin_lerobot_512_20av1 --model-path /workspace/tangyinzhou/FastWAM-RL/AdaWAM/checkpoints/Qwen/Qwen2.5-VL-3B-Instruct --output-dir /manifold-obs/tangyinzhou/FastWAM/evaluate_results/libero/qwen_vlm_subtask_router_$(date +%Y%m%d_%H%M%S) --max-samples 0 --frame-stride 4 --camera-count 3 --camera-keys image,wrist_image,front_image --image-max-side 384 --val-progress-low 0.1 --val-progress-high 0.9 --val-ratio 0.2 --val-max-samples-per-rank 20 --max-length 512 --per-device-train-batch-size 1 --gradient-accumulation-steps 2 --no-gradient-checkpointing --num-train-epochs 10 --save-steps 100 --eval-steps 100 --logging-steps 2 --eval-generate-json-acc --eval-generate-max-samples 20 --eval-generate-max-new-tokens 32 --use-bf16 --wandb --wandb-project fast-wam-qwen-router --wandb-run-name qwen25vl_router_$(date +%Y%m%d_%H%M%S) --wandb-mode online
```

> 说明：`--camera-keys` 需要与你的数据集实际相机键一致。若当前数据只有两路（例如 `image,wrist_image`），请把 `--camera-count` 改为 `2` 且同步修改 `--camera-keys`。
