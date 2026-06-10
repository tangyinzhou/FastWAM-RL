import logging
import json
import inspect
import os
import re
from math import ceil
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn.functional as F
from accelerate import Accelerator
from omegaconf import DictConfig
from PIL import Image
from torch.optim.lr_scheduler import ConstantLR, CosineAnnealingLR, LinearLR, SequentialLR
from torch.utils.data import DataLoader

from .utils.fs import ensure_dir
from .utils.logging_config import get_logger, setup_logging
from .utils.pytorch_utils import set_global_seed
from .utils.samplers import ResumableEpochSampler
from .utils.video_io import save_mp4
from .utils.video_metrics import pil_frames_to_video_tensor, video_psnr, video_ssim

logger = get_logger(__name__)


class Wan22Trainer:
    def __init__(self, model, train_dataset, val_dataset=None, *, cfg: DictConfig):
        self.model = model
        self.train_dataset = train_dataset
        self.val_dataset = val_dataset
        self.cfg = cfg
        self.output_dir = str(cfg.output_dir)
        self.learning_rate = float(cfg.learning_rate)
        self.weight_decay = float(cfg.weight_decay)
        self.lr_warmup_ratio = float(cfg.get("lr_warmup_ratio", 0.05))
        if not (0.0 <= self.lr_warmup_ratio < 1.0):
            raise ValueError(
                f"`lr_warmup_ratio` must be in [0, 1), got {self.lr_warmup_ratio}."
            )
        self.batch_size = int(cfg.batch_size)
        self.num_workers = int(cfg.num_workers)
        self.num_epochs = int(cfg.num_epochs)
        max_steps = cfg.max_steps
        self.max_steps = int(max_steps) if max_steps is not None else None
        self.log_every = int(cfg.log_every)
        self.save_every = int(cfg.save_every)
        self.save_final_checkpoint = bool(cfg.get("save_final_checkpoint", True))
        self.eval_every = int(cfg.eval_every)
        self.eval_num_inference_steps = int(cfg.eval_num_inference_steps)
        eval_mode = cfg.get("eval_mode", None)
        if eval_mode is None:
            legacy_eval_use_full = cfg.get("eval_use_full_val", None)
            if legacy_eval_use_full is True:
                eval_mode = "full"
            elif cfg.get("eval_subset_size", None) is not None:
                eval_mode = "fixed_subset"
            else:
                # Keep original FastWAM behavior by default.
                eval_mode = "random_single"
        self.eval_mode = str(eval_mode).strip().lower()
        if self.eval_mode not in {"random_single", "fixed_subset", "full"}:
            raise ValueError(
                f"Unsupported eval_mode: {self.eval_mode}. "
                "Expected one of: ['random_single', 'fixed_subset', 'full']."
            )
        self.eval_subset_size = int(cfg.get("eval_subset_size", 64))
        self.eval_subset_seed = int(cfg.get("eval_subset_seed", 20260522))
        self.gradient_accumulation_steps = int(cfg.gradient_accumulation_steps)
        self.max_grad_norm = float(cfg.max_grad_norm)
        self.seed = int(cfg.seed)
        self.train_aux_head_only = bool(cfg.get("train_aux_head_only", False))
        self.train_routing_head_only = bool(cfg.get("train_routing_head_only", False)) or bool(
            cfg.get("model", {}).get("routing_heads", {}).get("train_only", False)
        )
        self.train_full_model = bool(cfg.get("train_full_model", False))
        self.train_aux_head_with_backbone = bool(cfg.get("train_aux_head_with_backbone", False))
        if self.train_aux_head_only and self.train_full_model:
            raise ValueError(
                "`train_aux_head_only=true` and `train_full_model=true` cannot be enabled together."
            )
        if self.train_routing_head_only and self.train_full_model:
            raise ValueError(
                "`train_routing_head_only=true` and `train_full_model=true` cannot be enabled together."
            )
        if self.train_aux_head_only and self.train_routing_head_only:
            raise ValueError(
                "`train_aux_head_only=true` and `train_routing_head_only=true` cannot be enabled together."
            )
        if self.train_aux_head_only and self.train_aux_head_with_backbone:
            raise ValueError(
                "`train_aux_head_only=true` and `train_aux_head_with_backbone=true` "
                "cannot be enabled together."
            )
        aux_cfg = cfg.get("model", {}).get("aux_head", {})
        self.aux_auto_pos_weight_is_subtask_first_frame = bool(
            aux_cfg.get("auto_pos_weight_is_subtask_first_frame", False)
        )
        self.aux_auto_pos_weight_min = float(aux_cfg.get("auto_pos_weight_min", 1.0))
        self.aux_auto_pos_weight_max = float(aux_cfg.get("auto_pos_weight_max", 100.0))
        
        self.resume = cfg.resume
        self.mixed_precision = str(cfg.mixed_precision).strip().lower()
        if self.mixed_precision not in {"no", "fp16", "bf16"}:
            raise ValueError(
                f"Unsupported mixed_precision: {cfg.mixed_precision}. "
                "Expected one of: ['no', 'fp16', 'bf16']."
            )
        self.wandb_enabled = bool(cfg.wandb.enabled)

        self.accelerator = Accelerator(
            gradient_accumulation_steps=self.gradient_accumulation_steps,
            mixed_precision=self.mixed_precision,
            step_scheduler_with_optimizer=False,
        )
        
        logger.info(
            "Accelerate training: distributed_type=%s zero_stage=%s world_size=%d process_index=%d cfg_mixed_precision=%s accelerator_mixed_precision=%s grad_accum=%d grad_clip=%.4f",
            self.accelerator.distributed_type,
            self.accelerator.state.deepspeed_plugin.deepspeed_config.get("zero_optimization", {}).get("stage", "unknown"),
            self.accelerator.num_processes,
            self.accelerator.process_index,
            self.mixed_precision,
            self.accelerator.mixed_precision,
            self.gradient_accumulation_steps,
            self.max_grad_norm,
        )
        logger.info("using accelerator.device=%s", self.accelerator.device)
        worker_init_fn = set_global_seed(self.seed, get_worker_init_fn=True)
        self._assert_dataset_length_consistent(self.train_dataset, "train_dataset")
        if self.val_dataset is not None:
            self._assert_dataset_length_consistent(self.val_dataset, "val_dataset")
        self._maybe_set_auto_aux_pos_weight()

        # Set train/freeze mode before optimizer/deepspeed initialization.
        self._apply_train_mode(self.model)
        if self.train_full_model:
            trainable_params = [p for p in self.model.parameters() if p.requires_grad]
            if len(trainable_params) == 0:
                raise ValueError("No trainable parameters found under `train_full_model=true`.")
        elif self.train_aux_head_only:
            if not hasattr(self.model, "get_aux_head_parameters"):
                raise ValueError("`train_aux_head_only=true` requires model.get_aux_head_parameters().")
            trainable_params = list(self.model.get_aux_head_parameters())
            if len(trainable_params) == 0:
                raise ValueError("No trainable aux-head parameters found.")
        elif self.train_routing_head_only:
            if not hasattr(self.model, "get_routing_head_parameters"):
                raise ValueError("`train_routing_head_only=true` requires model.get_routing_head_parameters().")
            trainable_params = list(self.model.get_routing_head_parameters())
            if len(trainable_params) == 0:
                raise ValueError("No trainable routing-head parameters found.")
        else:
            trainable_params = list(self.model.dit.parameters())
            proprio_encoder = getattr(self.model, "proprio_encoder", None)
            if proprio_encoder is not None:
                trainable_params.extend(list(proprio_encoder.parameters()))
            if self.train_aux_head_with_backbone and bool(getattr(self.model, "aux_head_enabled", False)):
                if not hasattr(self.model, "get_aux_head_parameters"):
                    raise ValueError("Aux head is enabled but model.get_aux_head_parameters() is missing.")
                trainable_params.extend(list(self.model.get_aux_head_parameters()))
            seen_param_ids = set()
            deduped_trainable_params = []
            for param in trainable_params:
                param_id = id(param)
                if param_id in seen_param_ids:
                    continue
                seen_param_ids.add(param_id)
                deduped_trainable_params.append(param)
            trainable_params = deduped_trainable_params
        self.optimizer = torch.optim.AdamW(
            trainable_params,
            lr=self.learning_rate,
            weight_decay=self.weight_decay,
            betas=(0.9, 0.95),
        )
        
        self.train_loader = self._build_loader(self.train_dataset, worker_init_fn=worker_init_fn)
        total_train_steps = self._estimate_total_train_steps()
        self.max_steps = total_train_steps
        warmup_steps = int(total_train_steps * self.lr_warmup_ratio)
        self.scheduler = self._build_scheduler(
            scheduler_type=cfg.lr_scheduler_type,
            total_train_steps=total_train_steps,
            warmup_steps=warmup_steps,
        )
        self.global_step = 0
        self.epoch = 0
        self.batch_in_epoch = 0

        self.checkpoint_root = os.path.join(self.output_dir, "checkpoints")
        self.weights_dir = os.path.join(self.checkpoint_root, "weights")
        self.state_dir = os.path.join(self.checkpoint_root, "state")
        self.eval_dir = os.path.join(self.output_dir, "eval")

        ensure_dir(self.output_dir)
        ensure_dir(self.checkpoint_root)
        ensure_dir(self.weights_dir)
        ensure_dir(self.state_dir)
        ensure_dir(self.eval_dir)

        self.model, self.optimizer, self.train_loader, self.scheduler = self.accelerator.prepare(
            self.model, self.optimizer, self.train_loader, self.scheduler
        )
        self.optimizer.zero_grad(set_to_none=True)
        self.wandb_run = None
        self._init_wandb()
        self._resume_or_load_checkpoint()

        val_size = len(self.val_dataset) if self.val_dataset is not None else len(self.train_dataset)
        logger.info("Train/val dataset size: %d/%d", len(self.train_dataset), val_size)

    def _init_wandb(self):
        if not self.wandb_enabled or not self.accelerator.is_main_process:
            return
        try:
            import wandb
        except ImportError as e:
            raise ImportError(
                "wandb logging is enabled in config (`wandb.enabled=true`) but wandb is not installed."
            ) from e

        self.wandb_run = wandb.init(
            entity=self.cfg.wandb.workspace,
            project=self.cfg.wandb.project,
            name=self.cfg.wandb.name,
            group=None if self.cfg.wandb.group in (None, "null", "") else str(self.cfg.wandb.group),
            mode=self.cfg.wandb.mode,
            dir=self.output_dir,
        )
        logger.info(
            "Initialized wandb run: workspace=%s project=%s name=%s",
            self.cfg.wandb.workspace,
            self.cfg.wandb.project,
            self.cfg.wandb.name,
        )

    def _wandb_log(self, payload: dict):
        if self.wandb_run is None:
            return
        self.wandb_run.log(payload, step=self.global_step)

    def _finish_wandb(self):
        if self.wandb_run is None:
            return
        self.wandb_run.finish()
        self.wandb_run = None

    def _build_loader(self, dataset, worker_init_fn=None):
        self.train_sampler = ResumableEpochSampler(
            dataset=dataset,
            seed=self.seed,
            batch_size=self.batch_size,
            num_processes=self.accelerator.num_processes,
        )
        return DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=False,
            sampler=self.train_sampler,
            num_workers=self.num_workers,
            pin_memory=torch.cuda.is_available(),
            worker_init_fn=worker_init_fn,
        )

    def _assert_dataset_length_consistent(self, dataset, dataset_name: str):
        if not hasattr(dataset, "__len__"):
            raise TypeError(f"`{dataset_name}` must implement __len__ for rank consistency checks.")

        local_length = len(dataset)
        gathered_lengths = self.accelerator.gather(
            torch.tensor([local_length], device=self.accelerator.device, dtype=torch.int64)
        ).reshape(-1)
        if torch.all(gathered_lengths == gathered_lengths[0]):
            return

        if self.accelerator.is_main_process:
            print(f"[dataset-check] {dataset_name} length mismatch across ranks after initialization:")
            for rank, rank_length in enumerate(gathered_lengths.cpu().tolist()):
                print(f"rank {rank}: {rank_length}")
        self.accelerator.wait_for_everyone()
        raise RuntimeError(
            f"{dataset_name} length mismatch across ranks: {gathered_lengths.cpu().tolist()}"
        )

    def _estimate_total_train_steps(self) -> int:
        if self.max_steps is not None:
            return max(int(self.max_steps), 1)

        if not hasattr(self.train_dataset, "__len__"):
            raise TypeError("`train_dataset` must implement __len__ when `max_steps` is None.")

        num_processes = max(int(self.accelerator.num_processes), 1)
        global_batch_size = max(self.batch_size * num_processes, 1)
        micro_steps_per_epoch = max(ceil(len(self.train_dataset) / global_batch_size), 1)
        opt_steps_per_epoch = max(
            ceil(micro_steps_per_epoch / self.gradient_accumulation_steps),
            1,
        )
        return max(opt_steps_per_epoch * self.num_epochs, 1)

    def _maybe_set_auto_aux_pos_weight(self) -> None:
        if not self.aux_auto_pos_weight_is_subtask_first_frame:
            return
        model = self.accelerator.unwrap_model(self.model)
        if not bool(getattr(model, "aux_head_enabled", False)):
            logger.warning(
                "`auto_pos_weight_is_subtask_first_frame=true` is ignored because aux head is disabled."
            )
            return
        current = getattr(model, "aux_pos_weight_is_subtask_first_frame", None)
        if current is not None:
            logger.info(
                "Skip auto pos_weight for `is_subtask_first_frame`: manual value already set to %.4f.",
                float(current),
            )
            return

        positive = 0.0
        negative = 0.0
        missing = 0
        fast_counts = self._estimate_binary_label_counts_from_lerobot_table(
            "annotation.is_subtask_first_frame"
        )
        if fast_counts is not None:
            positive, negative, missing = fast_counts
        else:
            logger.warning(
                "Falling back to sample-by-sample pos_weight estimation; "
                "this may decode videos and can be slow."
            )
            for idx in range(len(self.train_dataset)):
                sample = self.train_dataset[idx]
                label = sample.get("annotation.is_subtask_first_frame", sample.get("is_subtask_first_frame", None))
                if label is None:
                    missing += 1
                    continue
                label_tensor = torch.as_tensor(label).reshape(-1).to(dtype=torch.float32)
                positive += float((label_tensor > 0.5).sum().item())
                negative += float((label_tensor <= 0.5).sum().item())

        if positive <= 0.0 or negative <= 0.0:
            logger.warning(
                "Cannot auto-estimate pos_weight for `is_subtask_first_frame` "
                "(positive=%.0f, negative=%.0f, missing=%d). Keep pos_weight=None.",
                positive,
                negative,
                missing,
            )
            return
        ratio = negative / positive
        ratio = max(self.aux_auto_pos_weight_min, min(self.aux_auto_pos_weight_max, ratio))
        model.aux_pos_weight_is_subtask_first_frame = float(ratio)
        logger.info(
            "Auto-estimated pos_weight for `is_subtask_first_frame`: %.4f "
            "(positive=%.0f, negative=%.0f, missing=%d).",
            ratio,
            positive,
            negative,
            missing,
        )

    def _estimate_binary_label_counts_from_lerobot_table(
        self,
        label_key: str,
    ) -> tuple[float, float, int] | None:
        """Count binary labels from the loaded LeRobot table without decoding videos."""
        base_dataset = getattr(self.train_dataset, "lerobot_dataset", None)
        multi_dataset = getattr(base_dataset, "multi_dataset", None)
        datasets = getattr(multi_dataset, "_datasets", None)
        if not datasets:
            return None

        positive = 0.0
        negative = 0.0
        missing = 0
        for dataset in datasets:
            hf_dataset = getattr(dataset, "hf_dataset", None)
            if hf_dataset is None:
                return None
            column_names = getattr(hf_dataset, "column_names", None)
            if column_names is not None and label_key not in column_names:
                missing += len(hf_dataset)
                continue
            try:
                values = hf_dataset[label_key]
            except (KeyError, ValueError):
                missing += len(hf_dataset)
                continue
            label_tensor = torch.as_tensor(list(values), dtype=torch.float32).reshape(-1)
            positive += float((label_tensor > 0.5).sum().item())
            negative += float((label_tensor <= 0.5).sum().item())

        return positive, negative, missing

    def _build_scheduler(self, scheduler_type, total_train_steps: int, warmup_steps: int = 0):
        scheduler_type = str(scheduler_type).strip().lower()
        total_train_steps = max(int(total_train_steps), 1)
        warmup_steps = min(max(int(warmup_steps), 0), total_train_steps - 1)

        remaining_steps = max(total_train_steps - warmup_steps, 1)
        if scheduler_type == "cosine":
            main_scheduler = CosineAnnealingLR(
                self.optimizer,
                T_max=remaining_steps,
                eta_min=self.learning_rate * 0.01,
            )
        elif scheduler_type == "constant":
            main_scheduler = ConstantLR(self.optimizer, factor=1.0, total_iters=remaining_steps)
        else:
            raise ValueError(
                f"Unsupported lr_scheduler_type: {scheduler_type}. "
                "Expected one of: ['cosine', 'constant']."
            )

        if warmup_steps <= 0:
            return main_scheduler

        warmup_scheduler = LinearLR(
            self.optimizer,
            start_factor=1.0 / warmup_steps,
            end_factor=1.0,
            total_iters=warmup_steps,
        )
        return SequentialLR(
            self.optimizer,
            schedulers=[warmup_scheduler, main_scheduler],
            milestones=[warmup_steps],
        )
    
    def _estimate_eta(self):
        elapsed = max(time.perf_counter() - self.run_start_time, 1e-6)
        done_steps = max(self.global_step - self.run_start_step, 1)
        steps_per_sec = done_steps / elapsed
        remaining_steps = max(self.max_steps - self.global_step, 0)
        eta_seconds = int(remaining_steps / max(steps_per_sec, 1e-9))
        eta_h, eta_rem = divmod(eta_seconds, 3600)
        eta_m, eta_s = divmod(eta_rem, 60)
        return f"{eta_h:02d}:{eta_m:02d}:{eta_s:02d}", steps_per_sec

    def _resume_or_load_checkpoint(self):
        resume = self.resume
        if not resume:
            return
        resume_path = Path(str(resume))
        if resume_path.is_dir():
            logger.info("Resuming full training state from directory: %s", resume)
            self.load_training_state(str(resume_path))
            return
        if not resume_path.exists():
            raise FileNotFoundError(f"Resume checkpoint not found: {resume}")
        logger.info("Loading weight checkpoint only: %s", resume)
        self.accelerator.unwrap_model(self.model).load_checkpoint(str(resume_path), optimizer=None)
        logger.warning("Loaded .pt weights only; optimizer/scheduler/step were not restored under ZeRO2.")

    def _set_dit_only_train_mode(self):
        # Match DiffSynth's freeze_except("dit"): only DiT stays trainable/in-train-mode.
        if self.train_full_model:
            logger.info("Setting full model to train mode (all parameters trainable).")
        elif self.train_aux_head_only:
            logger.info("Setting aux head to train mode and freezing all base model components.")
        elif self.train_routing_head_only:
            logger.info("Setting routing heads to train mode and freezing all base model components.")
        else:
            logger.info("Setting DiT to train mode and freezing other model components.")
        model = self.accelerator.unwrap_model(self.model)
        self._apply_train_mode(model)

    def _apply_train_mode(self, model):
        if self.train_full_model:
            model.train()
            model.requires_grad_(True)
            return
        if self.train_routing_head_only:
            setattr(model, "routing_head_train_only", True)
        if bool(getattr(model, "aux_head_train_only", False)):
            if not hasattr(model, "set_aux_head_train_mode"):
                raise ValueError("Model does not implement `set_aux_head_train_mode`.")
            model.set_aux_head_train_mode()
            return
        if self.train_routing_head_only or bool(getattr(model, "routing_head_train_only", False)):
            if not hasattr(model, "set_routing_head_train_mode"):
                raise ValueError("Model does not implement `set_routing_head_train_mode`.")
            model.set_routing_head_train_mode()
            return
        model.eval()
        model.requires_grad_(False)
        model.dit.train()
        model.dit.requires_grad_(True)
        proprio_encoder = getattr(model, "proprio_encoder", None)
        if proprio_encoder is not None:
            proprio_encoder.train()
            proprio_encoder.requires_grad_(True)
        if self.train_aux_head_with_backbone and bool(getattr(model, "aux_head_enabled", False)):
            aux_modules = [
                getattr(model, "aux_transformer", None),
                getattr(model, "aux_image_proj", None),
                getattr(model, "aux_head_is_fine", None),
                getattr(model, "aux_head_is_subtask_first_frame", None),
                getattr(model, "aux_proprio_proj", None),
            ]
            for aux_module in aux_modules:
                if aux_module is not None:
                    aux_module.train()
                    aux_module.requires_grad_(True)
            aux_cls_token = getattr(model, "aux_cls_token", None)
            if aux_cls_token is not None:
                aux_cls_token.requires_grad_(True)

    @staticmethod
    def _to_batched_eval_sample(sample):
        def _as_batched_label(value):
            if value is None:
                return None
            if not isinstance(value, torch.Tensor):
                value = torch.as_tensor(value)
            if value.ndim == 0:
                value = value.unsqueeze(0)
            return value

        video = sample["video"]
        prompt = sample["prompt"]
        action = sample.get("action", None)
        proprio = sample.get("proprio", None)
        context = sample.get("context", None)
        context_mask = sample.get("context_mask", None)

        if not isinstance(video, torch.Tensor):
            raise TypeError(
                f"Expected tensor video for evaluation, got {type(video)}. "
                "Evaluation now expects `video` with shape [3,T,H,W] or [B,3,T,H,W]."
            )
        if video.ndim == 4:
            video = video.unsqueeze(0)
        if video.ndim != 5:
            raise ValueError(f"Expected video shape [3,T,H,W] or [B,3,T,H,W], got {tuple(video.shape)}")
        num_video_frames = video.shape[2]
        if num_video_frames <= 1:
            raise ValueError(f"`sample['video']` must have at least 2 frames for action evaluation, got {num_video_frames}")

        if isinstance(prompt, str):
            prompt = [prompt]
        elif isinstance(prompt, tuple):
            prompt = list(prompt)
        elif not isinstance(prompt, list):
            raise TypeError(f"Expected prompt type str/list[str], got {type(prompt)}")
        if len(prompt) != video.shape[0]:
            raise ValueError(f"Prompt batch mismatch: len(prompt)={len(prompt)} vs video batch={video.shape[0]}")
        
        action_horizon = None
        action = None
        if "action" in sample:
            action = sample["action"]
            if not isinstance(action, torch.Tensor):
                raise TypeError(
                    f"`sample['action']` must be a torch.Tensor, got {type(action)}"
                )
            if action.ndim == 2:
                action = action.unsqueeze(0)
            if action.ndim != 3:
                raise ValueError(f"`sample['action']` must be 3D [B, T, a_dim], got shape {tuple(action.shape)}")
            if action.shape[1] % (num_video_frames - 1) != 0:
                raise ValueError(f"`sample['action']` temporal dimension must be divisible by video frames-1={num_video_frames - 1}, got {action.shape[1]}")
            action_horizon = int(action.shape[1])

        proprio = None
        if "proprio" in sample:
            proprio = sample["proprio"]
            if not isinstance(proprio, torch.Tensor):
                raise TypeError(f"`sample['proprio']` must be a torch.Tensor, got {type(proprio)}")
            if proprio.ndim == 2:
                proprio = proprio.unsqueeze(0)
            if proprio.ndim != 3:
                raise ValueError(f"`sample['proprio']` must be 3D [B, T, d], got shape {tuple(proprio.shape)}")

        if context is not None or context_mask is not None:
            if context is None or context_mask is None:
                raise ValueError("`context` and `context_mask` must both exist in eval sample.")
            if context.ndim == 2:
                context = context.unsqueeze(0)
            if context_mask.ndim == 1:
                context_mask = context_mask.unsqueeze(0)
            if context.ndim != 3 or context_mask.ndim != 2:
                raise ValueError(
                    f"`context/context_mask` must be [B,L,D]/[B,L], got {tuple(context.shape)} and {tuple(context_mask.shape)}"
                )

        # Keep optional aux-head labels in eval sample so aux-head-only training
        # can compute validation loss without failing at evaluate() steps.
        aux_is_fine = _as_batched_label(sample.get("annotation.is_fine", None))
        aux_is_subtask_first_frame = _as_batched_label(sample.get("annotation.is_subtask_first_frame", None))
        routing_text_reasoning = _as_batched_label(sample.get("routing.text_reasoning", None))
        routing_video_reasoning = _as_batched_label(sample.get("routing.video_reasoning", None))

        batched = {
            "video": video,
            "prompt": prompt,
            "action": action,
            "proprio": proprio,
            "context": context,
            "context_mask": context_mask,
            "action_horizon": action_horizon,
        }
        if aux_is_fine is not None:
            batched["annotation.is_fine"] = aux_is_fine
        if aux_is_subtask_first_frame is not None:
            batched["annotation.is_subtask_first_frame"] = aux_is_subtask_first_frame
        if routing_text_reasoning is not None:
            batched["routing.text_reasoning"] = routing_text_reasoning
        if routing_video_reasoning is not None:
            batched["routing.video_reasoning"] = routing_video_reasoning
        return batched

    def _get_eval_indices(self) -> list[int]:
        if self.val_dataset is None:
            return []
        total = len(self.val_dataset)
        if total <= 0:
            return []
        if self.eval_mode == "full":
            return list(range(total))
        if self.eval_mode == "random_single":
            rng = torch.Generator(device="cpu").manual_seed(self.global_step + self.accelerator.process_index)
            return [torch.randint(0, total, (1,), generator=rng).item()]
        subset_size = max(1, min(self.eval_subset_size, total))
        rng = torch.Generator(device="cpu").manual_seed(self.eval_subset_seed)
        perm = torch.randperm(total, generator=rng).tolist()
        return perm[:subset_size]

    @torch.no_grad()
    def evaluate(self):
        if self.val_dataset is None:
            return None

        def _positive_prob_from_logits(logits: torch.Tensor) -> torch.Tensor:
            if logits.shape[-1] == 1:
                return torch.sigmoid(logits.squeeze(-1).float())
            return torch.softmax(logits.float(), dim=-1)[:, 1]

        model = self.accelerator.unwrap_model(self.model)
        was_dit_training = model.dit.training
        model.eval()

        all_eval_indices = self._get_eval_indices()
        if len(all_eval_indices) == 0:
            return None
        local_eval_indices = all_eval_indices[self.accelerator.process_index :: self.accelerator.num_processes]
        # Keep one local sample for expensive infer metrics.
        if len(local_eval_indices) == 0:
            infer_index = all_eval_indices[self.accelerator.process_index % len(all_eval_indices)]
        else:
            infer_index = local_eval_indices[0]
        sample = self._to_batched_eval_sample(self.val_dataset[infer_index])

        # 1. validation loss + aux-head metrics on fixed subset / full val set.
        # Layout:
        # [0] val_loss_sum, [1] sample_count,
        # [2] aux_fine_bce_sum, [3] aux_first_bce_sum, [4] aux_label_count,
        # [5:11] tp/fp/fn for fine and first,
        # [11] aux_fine_prob_sum, [12] aux_first_prob_sum, [13] aux_prob_count
        # [14] routing_text_correct, [15] routing_text_count,
        # [16:19] routing_text tp/fp/fn, [19] routing_text_prob_sum,
        # [20] routing_video_correct, [21] routing_video_count,
        # [22:25] routing_video tp/fp/fn, [25] routing_video_prob_sum
        local_eval_stats = torch.zeros((26,), device=self.accelerator.device, dtype=torch.float32)
        eval_iterator = local_eval_indices
        if self.accelerator.is_main_process:
            from tqdm.auto import tqdm

            eval_iterator = tqdm(
                local_eval_indices,
                desc=f"eval rank {self.accelerator.process_index} shard",
                total=len(local_eval_indices),
                dynamic_ncols=True,
                leave=False,
            )
        for eval_index in eval_iterator:
            eval_sample = self._to_batched_eval_sample(self.val_dataset[eval_index])
            with self.accelerator.autocast():
                loss_eval, _ = model.training_loss(eval_sample)
            local_eval_stats[0] += loss_eval.detach().float()
            local_eval_stats[1] += 1.0

            label_is_fine = eval_sample.get("annotation.is_fine", None)
            label_is_subtask_first_frame = eval_sample.get("annotation.is_subtask_first_frame", None)
            if (
                getattr(model, "aux_head_enabled", False)
                and label_is_fine is not None
                and label_is_subtask_first_frame is not None
                and eval_sample.get("context", None) is not None
                and eval_sample.get("context_mask", None) is not None
            ):
                eval_video = eval_sample["video"]
                input_image_eval = eval_video[:, :, 0]
                aux_pred_eval = model.predict_aux_heads(
                    input_image=input_image_eval,
                    context=eval_sample["context"],
                    context_mask=eval_sample["context_mask"],
                    proprio=eval_sample.get("proprio", None),
                    tiled=False,
                )
                if aux_pred_eval is not None:
                    logits_is_fine = aux_pred_eval["logits_is_fine"]
                    logits_is_subtask_first_frame = aux_pred_eval["logits_is_subtask_first_frame"]
                    target_is_fine = label_is_fine.to(
                        device=logits_is_fine.device,
                        dtype=logits_is_fine.dtype,
                    ).reshape_as(logits_is_fine)
                    target_is_subtask_first_frame = label_is_subtask_first_frame.to(
                        device=logits_is_subtask_first_frame.device,
                        dtype=logits_is_subtask_first_frame.dtype,
                    ).reshape_as(logits_is_subtask_first_frame)

                    pos_weight_is_fine = model._pos_weight_tensor(
                        getattr(model, "aux_pos_weight_is_fine", None),
                        device=logits_is_fine.device,
                        dtype=logits_is_fine.dtype,
                    )
                    pos_weight_is_subtask_first_frame = model._pos_weight_tensor(
                        getattr(model, "aux_pos_weight_is_subtask_first_frame", None),
                        device=logits_is_subtask_first_frame.device,
                        dtype=logits_is_subtask_first_frame.dtype,
                    )

                    fine_bce = F.binary_cross_entropy_with_logits(
                        logits_is_fine,
                        target_is_fine,
                        pos_weight=pos_weight_is_fine,
                    )
                    first_bce = F.binary_cross_entropy_with_logits(
                        logits_is_subtask_first_frame,
                        target_is_subtask_first_frame,
                        pos_weight=pos_weight_is_subtask_first_frame,
                    )
                    local_eval_stats[2] += fine_bce.detach().float()
                    local_eval_stats[3] += first_bce.detach().float()
                    local_eval_stats[4] += 1.0

                    pred_is_fine = aux_pred_eval["is_fine_pred"].reshape(-1).to(dtype=torch.int64)
                    gt_is_fine = target_is_fine.reshape(-1).to(dtype=torch.int64)
                    local_eval_stats[5] += ((pred_is_fine == 1) & (gt_is_fine == 1)).sum().float()
                    local_eval_stats[6] += ((pred_is_fine == 1) & (gt_is_fine == 0)).sum().float()
                    local_eval_stats[7] += ((pred_is_fine == 0) & (gt_is_fine == 1)).sum().float()

                    pred_is_first = aux_pred_eval["is_subtask_first_frame_pred"].reshape(-1).to(dtype=torch.int64)
                    gt_is_first = target_is_subtask_first_frame.reshape(-1).to(dtype=torch.int64)
                    local_eval_stats[8] += ((pred_is_first == 1) & (gt_is_first == 1)).sum().float()
                    local_eval_stats[9] += ((pred_is_first == 1) & (gt_is_first == 0)).sum().float()
                    local_eval_stats[10] += ((pred_is_first == 0) & (gt_is_first == 1)).sum().float()

                    local_eval_stats[11] += aux_pred_eval["is_fine_prob"].detach().float().sum()
                    local_eval_stats[12] += aux_pred_eval["is_subtask_first_frame_prob"].detach().float().sum()
                    local_eval_stats[13] += float(aux_pred_eval["is_fine_prob"].numel())

            label_text_reasoning = eval_sample.get("routing.text_reasoning", None)
            label_video_reasoning = eval_sample.get("routing.video_reasoning", None)
            if (
                getattr(model, "routing_heads_enabled", False)
                and label_text_reasoning is not None
                and label_video_reasoning is not None
                and eval_sample.get("context", None) is not None
                and eval_sample.get("context_mask", None) is not None
            ):
                with self.accelerator.autocast():
                    routing_logits = model._compute_routing_logits_from_first_frame(
                        video=eval_sample["video"],
                        context=eval_sample["context"],
                        context_mask=eval_sample["context_mask"],
                        proprio=eval_sample.get("proprio", None),
                        tiled=False,
                    )
                routing_pred = model._routing_logits_to_payload(routing_logits)

                pred_text = routing_pred["text_reasoning_head_pred"].reshape(-1).to(dtype=torch.int64)
                gt_text = label_text_reasoning.to(
                    device=pred_text.device,
                    dtype=torch.int64,
                ).reshape(-1)
                text_prob = _positive_prob_from_logits(
                    routing_logits["text_reasoning_head_logits"]
                ).to(device=local_eval_stats.device)
                local_eval_stats[14] += (pred_text == gt_text).sum().float()
                local_eval_stats[15] += float(gt_text.numel())
                local_eval_stats[16] += ((pred_text == 1) & (gt_text == 1)).sum().float()
                local_eval_stats[17] += ((pred_text == 1) & (gt_text == 0)).sum().float()
                local_eval_stats[18] += ((pred_text == 0) & (gt_text == 1)).sum().float()
                local_eval_stats[19] += text_prob.detach().float().sum()

                pred_video = routing_pred["video_reasoning_head_pred"].reshape(-1).to(dtype=torch.int64)
                gt_video = label_video_reasoning.to(
                    device=pred_video.device,
                    dtype=torch.int64,
                ).reshape(-1)
                video_prob = _positive_prob_from_logits(
                    routing_logits["video_reasoning_head_logits"]
                ).to(device=local_eval_stats.device)
                local_eval_stats[20] += (pred_video == gt_video).sum().float()
                local_eval_stats[21] += float(gt_video.numel())
                local_eval_stats[22] += ((pred_video == 1) & (gt_video == 1)).sum().float()
                local_eval_stats[23] += ((pred_video == 1) & (gt_video == 0)).sum().float()
                local_eval_stats[24] += ((pred_video == 0) & (gt_video == 1)).sum().float()
                local_eval_stats[25] += video_prob.detach().float().sum()

        gathered_eval_stats = self.accelerator.gather_for_metrics(local_eval_stats.unsqueeze(0))
        total_eval_stats = gathered_eval_stats.sum(dim=0)
        val_sample_count = max(float(total_eval_stats[1].item()), 1.0)
        val_loss = float((total_eval_stats[0] / val_sample_count).item())

        aux_is_fine_bce = None
        aux_is_subtask_first_frame_bce = None
        aux_is_fine_precision = None
        aux_is_fine_recall = None
        aux_is_subtask_first_frame_precision = None
        aux_is_subtask_first_frame_recall = None
        aux_is_fine_prob_mean = None
        aux_is_subtask_first_frame_prob_mean = None
        aux_count = float(total_eval_stats[4].item())
        if aux_count > 0:
            aux_is_fine_bce = float((total_eval_stats[2] / aux_count).item())
            aux_is_subtask_first_frame_bce = float((total_eval_stats[3] / aux_count).item())
            tp_fine = float(total_eval_stats[5].item())
            fp_fine = float(total_eval_stats[6].item())
            fn_fine = float(total_eval_stats[7].item())
            tp_first = float(total_eval_stats[8].item())
            fp_first = float(total_eval_stats[9].item())
            fn_first = float(total_eval_stats[10].item())
            aux_is_fine_precision = tp_fine / (tp_fine + fp_fine) if (tp_fine + fp_fine) > 0 else 0.0
            aux_is_fine_recall = tp_fine / (tp_fine + fn_fine) if (tp_fine + fn_fine) > 0 else 0.0
            aux_is_subtask_first_frame_precision = (
                tp_first / (tp_first + fp_first) if (tp_first + fp_first) > 0 else 0.0
            )
            aux_is_subtask_first_frame_recall = (
                tp_first / (tp_first + fn_first) if (tp_first + fn_first) > 0 else 0.0
            )
            aux_prob_count = max(float(total_eval_stats[13].item()), 1.0)
            aux_is_fine_prob_mean = float((total_eval_stats[11] / aux_prob_count).item())
            aux_is_subtask_first_frame_prob_mean = float((total_eval_stats[12] / aux_prob_count).item())

        routing_text_reasoning_accuracy = None
        routing_text_reasoning_precision = None
        routing_text_reasoning_recall = None
        routing_text_reasoning_prob_mean = None
        routing_video_reasoning_accuracy = None
        routing_video_reasoning_precision = None
        routing_video_reasoning_recall = None
        routing_video_reasoning_prob_mean = None
        routing_text_count = float(total_eval_stats[15].item())
        if routing_text_count > 0:
            routing_text_reasoning_accuracy = float((total_eval_stats[14] / routing_text_count).item())
            text_tp = float(total_eval_stats[16].item())
            text_fp = float(total_eval_stats[17].item())
            text_fn = float(total_eval_stats[18].item())
            routing_text_reasoning_precision = (
                text_tp / (text_tp + text_fp) if (text_tp + text_fp) > 0 else 0.0
            )
            routing_text_reasoning_recall = (
                text_tp / (text_tp + text_fn) if (text_tp + text_fn) > 0 else 0.0
            )
            routing_text_reasoning_prob_mean = float((total_eval_stats[19] / routing_text_count).item())

        routing_video_count = float(total_eval_stats[21].item())
        if routing_video_count > 0:
            routing_video_reasoning_accuracy = float((total_eval_stats[20] / routing_video_count).item())
            video_tp = float(total_eval_stats[22].item())
            video_fp = float(total_eval_stats[23].item())
            video_fn = float(total_eval_stats[24].item())
            routing_video_reasoning_precision = (
                video_tp / (video_tp + video_fp) if (video_tp + video_fp) > 0 else 0.0
            )
            routing_video_reasoning_recall = (
                video_tp / (video_tp + video_fn) if (video_tp + video_fn) > 0 else 0.0
            )
            routing_video_reasoning_prob_mean = float((total_eval_stats[25] / routing_video_count).item())
        
        prompt = sample["prompt"][0]
        video0 = sample["video"][0] # Tensor [3, T, H, W] in (-1, 1)
        action = sample["action"][0] if "action" in sample and sample["action"] is not None else None
        proprio = sample["proprio"][0, 0] if "proprio" in sample and sample["proprio"] is not None else None # from [1, T, d] to [d]
        input_image = video0[:, 0].unsqueeze(0)
        _, num_frames, _, _ = video0.shape

        # 2. inference and video saving
        infer_kwargs = {
            "input_image": input_image,
            "num_frames": num_frames,
            "action": action,
            "action_horizon": sample['action_horizon'],
            "proprio": proprio,
            "text_cfg_scale": 1.0,
            "action_cfg_scale": 1.0,
            "num_inference_steps": self.eval_num_inference_steps,
            "seed": 42,
            "tiled": False,
        }
        if sample["context"] is not None:
            infer_kwargs["prompt"] = None
            infer_kwargs["context"] = sample["context"][0]
            infer_kwargs["context_mask"] = sample["context_mask"][0]
        else:
            infer_kwargs["prompt"] = prompt

        pred = model.infer(
            **infer_kwargs,
        )
        
        pred_video = pred["video"]
        pred_action = pred.get("action", None)
        aux_pred = pred.get("aux_pred", None)

        # 3. inference metrics against GT video
        pred_video_tensor = pil_frames_to_video_tensor(pred_video)
        gt_video_tensor = ((video0.detach().float().cpu().clamp(-1.0, 1.0) + 1.0) * 0.5).contiguous()

        assert pred_video_tensor.shape == gt_video_tensor.shape, (
            "Eval infer prediction/GT shape mismatch: "
            f"pred={tuple(pred_video_tensor.shape)} vs gt={tuple(gt_video_tensor.shape)}"
        )

        psnr_rollout_vs_gt = video_psnr(pred=pred_video_tensor, target=gt_video_tensor)
        ssim_rollout_vs_gt = video_ssim(pred=pred_video_tensor, target=gt_video_tensor)

        action_l1 = None
        action_l2 = None
        if action is not None and pred_action is not None:
            if sample["proprio"] is None:
                raise ValueError("Eval sample must contain `proprio` for action denormalization.")
            proprio = sample["proprio"].detach().to(device="cpu", dtype=torch.float32)
            
            processor = self.val_dataset.lerobot_dataset.processor

            denorm_actions = {}
            action_meta = processor.shape_meta["action"]
            state_meta = processor.shape_meta["state"]
            for action_name, raw_action in (("pred", pred_action), ("gt", action)):
                if not isinstance(raw_action, torch.Tensor):
                    raise TypeError(f"{action_name} action must be a torch.Tensor, got {type(raw_action)}")
                if raw_action.ndim == 2:
                    action_btd = raw_action.unsqueeze(0)
                elif raw_action.ndim == 3 and raw_action.shape[0] == 1:
                    action_btd = raw_action
                else:
                    raise ValueError(
                        f"{action_name} action must have shape [T, D] or [1, T, D], got {tuple(raw_action.shape)}"
                    )
                action_btd = action_btd.detach().to(device="cpu", dtype=torch.float32)

                batch = {
                    "action": action_btd,
                    "state": proprio,
                }
                batch = processor.action_state_merger.backward(batch)
                batch = processor.normalizer.backward(batch)
                merged_batch = {
                    "action": {meta["key"]: batch["action"][meta["key"]].squeeze(0) for meta in action_meta},
                    "state": {meta["key"]: batch["state"][meta["key"]].squeeze(0) for meta in state_meta},
                }
                merged_batch = processor.action_state_merger.forward(merged_batch)
                denorm_action = merged_batch["action"].unsqueeze(0)
                if denorm_action.ndim != 3 or denorm_action.shape[0] != 1:
                    raise ValueError(
                        f"Denormalized {action_name} action must have shape [1, T, D], got {tuple(denorm_action.shape)}"
                    )
                denorm_actions[action_name] = denorm_action

            pred_action_denorm = denorm_actions["pred"]
            gt_action_denorm = denorm_actions["gt"]

            if pred_action_denorm.shape != gt_action_denorm.shape:
                raise ValueError(
                    "Predicted action/GT action shape mismatch after denormalization: "
                    f"pred={tuple(pred_action_denorm.shape)} vs gt={tuple(gt_action_denorm.shape)}"
                )
            action_diff = pred_action_denorm - gt_action_denorm
            action_l1 = action_diff.abs().mean().item()
            action_l2 = action_diff.pow(2).mean().item()

        # `aux_pred` from infer is returned for downstream usage, while aux metrics
        # above are computed on a fixed subset/full validation set to reduce variance.

        # 4. VAE reconstruction metrics against GT video
        gt_video_batch = video0.unsqueeze(0).to(device=model.device, dtype=model.torch_dtype)
        vae_latents = model._encode_video_latents(gt_video_batch, tiled=False)
        vae_recon_video = model._decode_latents(vae_latents, tiled=False)
        vae_video_tensor = pil_frames_to_video_tensor(vae_recon_video)

        assert vae_video_tensor.shape == gt_video_tensor.shape, (
            "Eval VAE reconstruction/GT shape mismatch: "
            f"vae={tuple(vae_video_tensor.shape)} vs gt={tuple(gt_video_tensor.shape)}"
        )

        psnr_decode_vs_gt = video_psnr(pred=vae_video_tensor, target=gt_video_tensor)
        ssim_decode_vs_gt = video_ssim(pred=vae_video_tensor, target=gt_video_tensor)

        psnr_rollout_vs_decode = video_psnr(pred=pred_video_tensor, target=vae_video_tensor)
        ssim_rollout_vs_decode = video_ssim(pred=pred_video_tensor, target=vae_video_tensor)

        stitched_video_tensor = torch.cat(
            [pred_video_tensor, vae_video_tensor, gt_video_tensor],
            dim=2,
        ).contiguous()
        stitched_frames = []
        for t in range(stitched_video_tensor.shape[1]):
            frame = (stitched_video_tensor[:, t].permute(1, 2, 0).clamp(0.0, 1.0).numpy() * 255.0).astype(np.uint8)
            stitched_frames.append(Image.fromarray(frame))

        video_path = os.path.join(
            self.eval_dir,
            f"step_{self.global_step:06d}_rank_{self.accelerator.process_index:03d}.mp4",
        )
        save_mp4(stitched_frames, video_path, fps=8)

        local_metrics = torch.tensor(
            [
                float(val_loss),
                float(psnr_rollout_vs_gt),
                float(ssim_rollout_vs_gt),
                float(psnr_rollout_vs_decode),
                float(ssim_rollout_vs_decode),
                float(psnr_decode_vs_gt),
                float(ssim_decode_vs_gt),
                float(action_l2) if action_l2 is not None else -1.0,
                float(action_l1) if action_l1 is not None else -1.0,
                float(aux_is_fine_bce) if aux_is_fine_bce is not None else -1.0,
                float(aux_is_subtask_first_frame_bce) if aux_is_subtask_first_frame_bce is not None else -1.0,
                float(aux_is_fine_precision) if aux_is_fine_precision is not None else -1.0,
                float(aux_is_fine_recall) if aux_is_fine_recall is not None else -1.0,
                float(aux_is_subtask_first_frame_precision)
                if aux_is_subtask_first_frame_precision is not None
                else -1.0,
                float(aux_is_subtask_first_frame_recall)
                if aux_is_subtask_first_frame_recall is not None
                else -1.0,
                float(aux_is_fine_prob_mean) if aux_is_fine_prob_mean is not None else -1.0,
                float(aux_is_subtask_first_frame_prob_mean)
                if aux_is_subtask_first_frame_prob_mean is not None
                else -1.0,
            ],
            device=self.accelerator.device,
            dtype=torch.float32,
        ).unsqueeze(0)
        gathered_metrics = self.accelerator.gather_for_metrics(local_metrics)
        mean_metrics = gathered_metrics[:, :7].mean(dim=0)
        action_l2_mean = gathered_metrics[:, 7].mean().item() if action_l2 is not None else None
        action_l1_mean = gathered_metrics[:, 8].mean().item() if action_l1 is not None else None
        aux_is_fine_bce_mean = gathered_metrics[:, 9].mean().item() if aux_is_fine_bce is not None else None
        aux_is_subtask_first_frame_bce_mean = (
            gathered_metrics[:, 10].mean().item() if aux_is_subtask_first_frame_bce is not None else None
        )
        aux_is_fine_precision_mean = (
            gathered_metrics[:, 11].mean().item() if aux_is_fine_precision is not None else None
        )
        aux_is_fine_recall_mean = (
            gathered_metrics[:, 12].mean().item() if aux_is_fine_recall is not None else None
        )
        aux_is_subtask_first_frame_precision_mean = (
            gathered_metrics[:, 13].mean().item()
            if aux_is_subtask_first_frame_precision is not None
            else None
        )
        aux_is_subtask_first_frame_recall_mean = (
            gathered_metrics[:, 14].mean().item()
            if aux_is_subtask_first_frame_recall is not None
            else None
        )
        aux_is_fine_prob_mean_global = (
            gathered_metrics[:, 15].mean().item() if aux_is_fine_prob_mean is not None else None
        )
        aux_is_subtask_first_frame_prob_mean_global = (
            gathered_metrics[:, 16].mean().item()
            if aux_is_subtask_first_frame_prob_mean is not None
            else None
        )

        if was_dit_training:
            self._set_dit_only_train_mode()

        result = {
            "val_loss": float(mean_metrics[0].item()),
            "psnr_rg": float(mean_metrics[1].item()),
            "ssim_rg": float(mean_metrics[2].item()),
            "psnr_rd": float(mean_metrics[3].item()),
            "ssim_rd": float(mean_metrics[4].item()),
            "psnr_dg": float(mean_metrics[5].item()),
            "ssim_dg": float(mean_metrics[6].item()),
            "video_path": video_path,
        }
        if action_l2_mean is not None:
            result["action_l2"] = float(action_l2_mean)
        if action_l1_mean is not None:
            result["action_l1"] = float(action_l1_mean)
        if aux_is_fine_bce_mean is not None:
            result["aux_is_fine_bce"] = float(aux_is_fine_bce_mean)
        if aux_is_subtask_first_frame_bce_mean is not None:
            result["aux_is_subtask_first_frame_bce"] = float(aux_is_subtask_first_frame_bce_mean)
        if aux_is_fine_precision_mean is not None:
            result["aux_is_fine_precision"] = float(aux_is_fine_precision_mean)
        if aux_is_fine_recall_mean is not None:
            result["aux_is_fine_recall"] = float(aux_is_fine_recall_mean)
        if aux_is_subtask_first_frame_precision_mean is not None:
            result["aux_is_subtask_first_frame_precision"] = float(aux_is_subtask_first_frame_precision_mean)
        if aux_is_subtask_first_frame_recall_mean is not None:
            result["aux_is_subtask_first_frame_recall"] = float(aux_is_subtask_first_frame_recall_mean)
        if aux_is_fine_prob_mean_global is not None:
            result["aux_is_fine_prob_mean"] = float(aux_is_fine_prob_mean_global)
        if aux_is_subtask_first_frame_prob_mean_global is not None:
            result["aux_is_subtask_first_frame_prob_mean"] = float(
                aux_is_subtask_first_frame_prob_mean_global
            )
        if routing_text_reasoning_accuracy is not None:
            result["routing_text_reasoning_accuracy"] = float(routing_text_reasoning_accuracy)
        if routing_text_reasoning_precision is not None:
            result["routing_text_reasoning_precision"] = float(routing_text_reasoning_precision)
        if routing_text_reasoning_recall is not None:
            result["routing_text_reasoning_recall"] = float(routing_text_reasoning_recall)
        if routing_text_reasoning_prob_mean is not None:
            result["routing_text_reasoning_prob_mean"] = float(routing_text_reasoning_prob_mean)
        if routing_video_reasoning_accuracy is not None:
            result["routing_video_reasoning_accuracy"] = float(routing_video_reasoning_accuracy)
        if routing_video_reasoning_precision is not None:
            result["routing_video_reasoning_precision"] = float(routing_video_reasoning_precision)
        if routing_video_reasoning_recall is not None:
            result["routing_video_reasoning_recall"] = float(routing_video_reasoning_recall)
        if routing_video_reasoning_prob_mean is not None:
            result["routing_video_reasoning_prob_mean"] = float(routing_video_reasoning_prob_mean)
        return result

    def _save_weights_checkpoint(self, step_tag: str):
        model = self.accelerator.unwrap_model(self.model)
        ckpt_path = os.path.join(self.weights_dir, f"{step_tag}.pt")
        model.save_checkpoint(ckpt_path, optimizer=None, step=self.global_step)
        return ckpt_path

    def _save_trainer_state(self, state_path: str):
        state_file = os.path.join(state_path, "trainer_state.json")
        payload = {
            "global_step": int(self.global_step),
            "epoch": int(self.epoch),
            "batch_in_epoch": int(self.batch_in_epoch),
        }
        with open(state_file, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=True, indent=2)

    def save_checkpoint(self):
        step_tag = f"step_{self.global_step:06d}"

        self.accelerator.wait_for_everyone()
        ckpt_path = None
        if self.accelerator.is_main_process:
            ckpt_path = self._save_weights_checkpoint(step_tag=step_tag)
        self.accelerator.wait_for_everyone()

        state_path = os.path.join(self.state_dir, step_tag)
        ensure_dir(state_path)
        self.accelerator.save_state(output_dir=state_path)
        if self.accelerator.is_main_process:
            self._save_trainer_state(state_path)
        self.accelerator.wait_for_everyone()

        return {"weights_path": ckpt_path, "state_path": state_path}

    def load_training_state(self, state_dir: str):
        self.accelerator.load_state(input_dir=state_dir)
        state_file = Path(state_dir) / "trainer_state.json"
        if state_file.exists():
            with open(state_file, "r", encoding="utf-8") as f:
                payload = json.load(f)
            self.global_step = int(payload["global_step"])

            if "epoch" in payload and "batch_in_epoch" in payload:
                self.epoch = int(payload["epoch"])
                self.batch_in_epoch = int(payload["batch_in_epoch"])
                self.train_sampler.set_epoch_offset(self.epoch)
                self.train_sampler.set_resume_batch_offset(self.batch_in_epoch)
                logger.info(
                    "Restored dataloader progress: epoch=%d batch_in_epoch=%d sample_offset=%d",
                    self.epoch,
                    self.batch_in_epoch,
                    self.batch_in_epoch * self.batch_size * self.accelerator.num_processes,
                )
            else:
                self.epoch = 0
                self.batch_in_epoch = 0
                self.train_sampler.clear_resume_batch_offset()
                logger.warning(
                    "State file does not contain `epoch`/`batch_in_epoch`; "
                    "optimizer/scheduler were restored, but dataloader progress resume is skipped."
                )
            self.accelerator.wait_for_everyone()
            return

        match = re.search(r"step[_-](\d+)$", str(state_dir).rstrip("/"))
        if match:
            self.global_step = int(match.group(1))
        else:
            self.global_step = 0
        self.epoch = 0
        self.batch_in_epoch = 0
        self.train_sampler.clear_resume_batch_offset()
        self.accelerator.wait_for_everyone()
        logger.info("Loaded accelerate training state from %s at step=%d", state_dir, self.global_step)
        logger.warning(
            "State file `%s` is missing; dataloader progress resume is skipped.",
            state_file,
        )

    def train(self):
        self._set_dit_only_train_mode()

        unwrapped_model = self.accelerator.unwrap_model(self.model)

        if self.max_steps is None:
            raise ValueError("`max_steps` must be set before entering the while-step training loop.")

        logger.info("Starting training with max_steps=%d.", self.max_steps)
        data_iter = iter(self.train_loader)
        self.run_start_step = self.global_step
        self.run_start_time = time.perf_counter()

        while self.global_step < self.max_steps:
            try:
                sample = next(data_iter)
                self.batch_in_epoch += 1
            except StopIteration:
                self.epoch += 1
                self.batch_in_epoch = 0
                self.train_sampler.clear_resume_batch_offset()
                data_iter = iter(self.train_loader)
                continue

            with self.accelerator.accumulate(self.model):
                train_model = self.model if hasattr(self.model, "training_loss") else self.accelerator.unwrap_model(self.model)

                with self.accelerator.autocast():
                    loss, loss_dict = train_model.training_loss(sample)
                self.accelerator.backward(loss)

                if self.accelerator.sync_gradients:
                    grad_norm = self.accelerator.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)
                    self.optimizer.step()
                    if not self.accelerator.optimizer_step_was_skipped:
                        self.scheduler.step()
                    self.optimizer.zero_grad(set_to_none=True)
                    self.global_step += 1
                    global_loss = float(
                        self.accelerator.gather(loss.detach().float().reshape(1)).mean().item()
                    )
                    global_loss_metrics = {}
                    for key, value in loss_dict.items():
                        metric_tensor = torch.tensor(float(value), device=loss.device, dtype=torch.float32).reshape(1)
                        global_loss_metrics[key] = float(
                            self.accelerator.gather(metric_tensor).mean().item()
                        )
                    global_grad_norm = None
                    if grad_norm is not None:
                        grad_norm_tensor = torch.tensor(grad_norm, device=loss.device, dtype=torch.float32)
                        global_grad_norm = float(self.accelerator.gather(grad_norm_tensor).mean().item())

                    current_lr = float(self.optimizer.param_groups[0]["lr"])

                    if self.log_every > 0 and self.global_step % self.log_every == 0 and self.accelerator.is_main_process:
                        eta_str, steps_per_sec = self._estimate_eta()
                        description = "[train] epoch=%d step=%d/%d loss=%.4f " % (
                            self.epoch,
                            self.global_step,
                            self.max_steps,
                            global_loss,
                        )
                        if global_loss_metrics:
                            detail_str = " ".join([f"{k}={v:.4f}" for k, v in sorted(global_loss_metrics.items())])
                            description += detail_str + " "
                        description += "lr=%.2e speed=%.2f step/s, %.2f samples/s eta=%s" % (
                            current_lr,
                            steps_per_sec,
                            steps_per_sec * self.batch_size * self.accelerator.num_processes,
                            eta_str,
                        )
                        logger.info(description)

                        wandb_payload = {
                            "train/loss": global_loss,
                            "train/lr": current_lr,
                            "performance/steps_per_sec": steps_per_sec,
                            "performance/samples_per_sec": steps_per_sec * self.batch_size * self.accelerator.num_processes,
                        }
                        if global_grad_norm is not None:
                            wandb_payload["train/grad_norm"] = global_grad_norm
                        for key, value in global_loss_metrics.items():
                            wandb_payload[f"train/{key}"] = value
                        self._wandb_log(wandb_payload)

                    if (
                        self.eval_every > 0
                        and self.val_dataset is not None
                        and self.global_step % self.eval_every == 0
                    ):
                        metrics = self.evaluate()
                        self.accelerator.wait_for_everyone()
                        if metrics is not None and self.accelerator.is_main_process:
                            description = "[eval] step=%d val_loss=%.4f infer_psnr=%.4f infer_ssim=%.4f" % (
                                self.global_step,
                                metrics["val_loss"],
                                metrics["psnr_rd"],
                                metrics["ssim_rd"],
                            )
                            if "action_l2" in metrics:
                                description += " action_l2=%.4f" % metrics["action_l2"]
                            if "action_l1" in metrics:
                                description += " action_l1=%.4f" % metrics["action_l1"]
                            if "aux_is_fine_precision" in metrics:
                                description += " aux_fine_pre=%.4f" % metrics["aux_is_fine_precision"]
                            if "aux_is_fine_recall" in metrics:
                                description += " aux_fine_rec=%.4f" % metrics["aux_is_fine_recall"]
                            if "aux_is_subtask_first_frame_precision" in metrics:
                                description += " aux_first_pre=%.4f" % metrics["aux_is_subtask_first_frame_precision"]
                            if "aux_is_subtask_first_frame_recall" in metrics:
                                description += " aux_first_rec=%.4f" % metrics["aux_is_subtask_first_frame_recall"]
                            if "routing_text_reasoning_accuracy" in metrics:
                                description += " text_acc=%.4f" % metrics["routing_text_reasoning_accuracy"]
                            if "routing_text_reasoning_precision" in metrics:
                                description += " text_pre=%.4f" % metrics["routing_text_reasoning_precision"]
                            if "routing_text_reasoning_recall" in metrics:
                                description += " text_rec=%.4f" % metrics["routing_text_reasoning_recall"]
                            if "routing_video_reasoning_accuracy" in metrics:
                                description += " video_acc=%.4f" % metrics["routing_video_reasoning_accuracy"]
                            if "routing_video_reasoning_precision" in metrics:
                                description += " video_pre=%.4f" % metrics["routing_video_reasoning_precision"]
                            if "routing_video_reasoning_recall" in metrics:
                                description += " video_rec=%.4f" % metrics["routing_video_reasoning_recall"]
                            logger.info(description)
                            eval_payload = {
                                "eval/val_loss": float(metrics["val_loss"]),
                                "eval/psnr_rg": float(metrics["psnr_rg"]),
                                "eval/ssim_rg": float(metrics["ssim_rg"]),
                                "eval/psnr_rd": float(metrics["psnr_rd"]),
                                "eval/ssim_rd": float(metrics["ssim_rd"]),
                                "eval/psnr_dg": float(metrics["psnr_dg"]),
                                "eval/ssim_dg": float(metrics["ssim_dg"]),
                            }
                            if "action_l2" in metrics:
                                eval_payload["eval/action_l2"] = float(metrics["action_l2"])
                            if "action_l1" in metrics:
                                eval_payload["eval/action_l1"] = float(metrics["action_l1"])
                            if "aux_is_fine_bce" in metrics:
                                eval_payload["eval/aux_is_fine_bce"] = float(metrics["aux_is_fine_bce"])
                            if "aux_is_subtask_first_frame_bce" in metrics:
                                eval_payload["eval/aux_is_subtask_first_frame_bce"] = float(
                                    metrics["aux_is_subtask_first_frame_bce"]
                                )
                            if "aux_is_fine_precision" in metrics:
                                eval_payload["eval/aux_is_fine_precision"] = float(
                                    metrics["aux_is_fine_precision"]
                                )
                            if "aux_is_fine_recall" in metrics:
                                eval_payload["eval/aux_is_fine_recall"] = float(
                                    metrics["aux_is_fine_recall"]
                                )
                            if "aux_is_subtask_first_frame_precision" in metrics:
                                eval_payload["eval/aux_is_subtask_first_frame_precision"] = float(
                                    metrics["aux_is_subtask_first_frame_precision"]
                                )
                            if "aux_is_subtask_first_frame_recall" in metrics:
                                eval_payload["eval/aux_is_subtask_first_frame_recall"] = float(
                                    metrics["aux_is_subtask_first_frame_recall"]
                                )
                            if "aux_is_fine_prob_mean" in metrics:
                                eval_payload["eval/aux_is_fine_prob_mean"] = float(
                                    metrics["aux_is_fine_prob_mean"]
                                )
                            if "aux_is_subtask_first_frame_prob_mean" in metrics:
                                eval_payload["eval/aux_is_subtask_first_frame_prob_mean"] = float(
                                    metrics["aux_is_subtask_first_frame_prob_mean"]
                                )
                            for key in (
                                "routing_text_reasoning_accuracy",
                                "routing_text_reasoning_precision",
                                "routing_text_reasoning_recall",
                                "routing_text_reasoning_prob_mean",
                                "routing_video_reasoning_accuracy",
                                "routing_video_reasoning_precision",
                                "routing_video_reasoning_recall",
                                "routing_video_reasoning_prob_mean",
                            ):
                                if key in metrics:
                                    eval_payload[f"eval/{key}"] = float(metrics[key])
                            self._wandb_log(eval_payload)

                    if self.save_every > 0 and self.global_step % self.save_every == 0:
                        ckpt_info = self.save_checkpoint()
                        if self.accelerator.is_main_process:
                            logger.info(
                                "[ckpt] step=%d weights=%s state=%s",
                                self.global_step,
                                ckpt_info["weights_path"],
                                ckpt_info["state_path"],
                            )

                    if self.global_step >= self.max_steps:
                        if self.save_final_checkpoint:
                            ckpt_info = self.save_checkpoint()
                            if self.accelerator.is_main_process:
                                logger.info(
                                    "[done] max_steps reached step=%d weights=%s state=%s",
                                    self.global_step,
                                    ckpt_info["weights_path"],
                                    ckpt_info["state_path"],
                                )
                        elif self.accelerator.is_main_process:
                            logger.info(
                                "[done] max_steps reached step=%d; final checkpoint disabled.",
                                self.global_step,
                            )
                        return

        if self.save_final_checkpoint:
            ckpt_info = self.save_checkpoint()
            if self.accelerator.is_main_process:
                logger.info(
                    "[done] training finished step=%d weights=%s state=%s",
                    self.global_step,
                    ckpt_info["weights_path"],
                    ckpt_info["state_path"],
                )
        elif self.accelerator.is_main_process:
            logger.info(
                "[done] training finished step=%d; final checkpoint disabled.",
                self.global_step,
            )
        
