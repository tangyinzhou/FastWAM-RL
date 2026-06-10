#!/usr/bin/env python3
"""
Supervised finetuning script for Qwen subtask-id routing.

Trains a causal LM to map:
  (task + candidate subtask list + optional progress context)
to:
  {"subtask_id": <int>}

Data source:
  <dataset_dir>/meta/libero10_planning.jsonl
"""

from __future__ import annotations

import argparse
import json
import math
import random
import inspect
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch
from torch.utils.data import Dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
)


SYSTEM_PROMPT = (
    "You are a robot subtask selector.\n"
    "Given the task and candidate subtasks, select exactly one candidate id for the NEXT subtask.\n"
    "Return strictly JSON only: {\"subtask_id\": <integer>} with no extra text."
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Finetune Qwen for subtask-id routing.")
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=Path("./data/libero_10_v2_pin_lerobot_512_20av1"),
    )
    parser.add_argument(
        "--model-path",
        type=str,
        default="/workspace/tangyinzhou/FastWAM-RL/AdaWAM/checkpoints/Qwen/Qwen3.5-0.8B",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("./runs/qwen_subtask_router"),
    )
    parser.add_argument("--max-samples", type=int, default=0, help="0 means use all.")
    parser.add_argument("--frame-stride", type=int, default=16)
    parser.add_argument(
        "--val-ratio",
        type=float,
        default=0.2,
        help="Validation sampling ratio within boundary pool only.",
    )
    parser.add_argument(
        "--val-progress-low",
        type=float,
        default=0.1,
        help="Validation split lower bound (inclusive) for progress-based split.",
    )
    parser.add_argument(
        "--val-progress-high",
        type=float,
        default=0.9,
        help="Validation split upper bound (inclusive) for progress-based split.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-length", type=int, default=1024)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--num-train-epochs", type=float, default=2.0)
    parser.add_argument("--warmup-ratio", type=float, default=0.03)
    parser.add_argument("--per-device-train-batch-size", type=int, default=2)
    parser.add_argument("--per-device-eval-batch-size", type=int, default=2)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=8)
    parser.add_argument("--logging-steps", type=int, default=10)
    parser.add_argument("--save-steps", type=int, default=200)
    parser.add_argument("--eval-steps", type=int, default=200)
    parser.add_argument("--save-total-limit", type=int, default=3)
    parser.add_argument("--use-bf16", action="store_true", default=False)
    parser.add_argument("--use-fp16", action="store_true", default=False)
    parser.add_argument("--gradient-checkpointing", action="store_true", default=True)
    parser.add_argument("--no-gradient-checkpointing", dest="gradient_checkpointing", action="store_false")
    parser.add_argument(
        "--include-progress-fields",
        action="store_true",
        default=True,
        help="Include completed_subtasks / remaining_subtasks / progress fields in user prompt.",
    )
    parser.add_argument("--no-include-progress-fields", dest="include_progress_fields", action="store_false")
    parser.add_argument("--wandb", action="store_true", default=False)
    parser.add_argument("--wandb-project", type=str, default="fast-wam-qwen-router")
    parser.add_argument("--wandb-run-name", type=str, default=None)
    parser.add_argument(
        "--wandb-mode",
        type=str,
        default="online",
        choices=["online", "offline", "disabled"],
    )
    parser.add_argument(
        "--val-max-samples-per-rank",
        type=int,
        default=0,
        help="If >0, keep at most this many validation samples per rank.",
    )
    parser.add_argument(
        "--eval-generate-json-acc",
        action="store_true",
        default=True,
        help="Whether to compute generate-then-parse JSON accuracy during eval.",
    )
    parser.add_argument(
        "--no-eval-generate-json-acc",
        dest="eval_generate_json_acc",
        action="store_false",
    )
    parser.add_argument(
        "--eval-generate-max-samples",
        type=int,
        default=0,
        help="If >0, cap generate-based eval to this many samples.",
    )
    parser.add_argument(
        "--eval-generate-max-new-tokens",
        type=int,
        default=32,
    )

    # LoRA options
    parser.add_argument("--use-lora", action="store_true", default=False)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument(
        "--lora-target-modules",
        type=str,
        default="q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj",
        help="Comma-separated module names.",
    )
    return parser.parse_args()


def seed_everything(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _format_candidates(candidates: list[str]) -> str:
    return "\n".join([f"{i}: {s}" for i, s in enumerate(candidates)])


def build_user_prompt(record: dict[str, Any], include_progress_fields: bool) -> str:
    task = str(record["task"])
    candidates = list(record["all_subtasks"])
    text = (
        f"Task:\n{task}\n\n"
        f"Candidate subtasks (id: text):\n{_format_candidates(candidates)}\n\n"
        "Select the subtask id that should be executed next."
    )
    if include_progress_fields:
        completed = record.get("completed_subtasks", [])
        remaining = record.get("remaining_subtasks", [])
        progress = record.get("subtask_progress", None)
        text += (
            f"\n\nCompleted subtasks:\n{completed}"
            f"\nRemaining subtasks:\n{remaining}"
            f"\nSubtask progress:\n{progress}"
        )
    return text


def build_target_json(record: dict[str, Any]) -> str:
    candidates = list(record["all_subtasks"])
    if "subtask_index" in record:
        subtask_id = int(record["subtask_index"])
    else:
        subtask_id = candidates.index(str(record["current_subtask"]))
    if subtask_id < 0 or subtask_id >= len(candidates):
        raise ValueError(f"subtask_id out of range: {subtask_id}, len={len(candidates)}")
    return json.dumps({"subtask_id": subtask_id}, ensure_ascii=False)


def load_planning_records(
    jsonl_path: Path,
    frame_stride: int,
    max_samples: int,
) -> list[dict[str, Any]]:
    if not jsonl_path.exists():
        raise FileNotFoundError(f"Planning file not found: {jsonl_path}")
    rows: list[dict[str, Any]] = []
    with jsonl_path.open("r", encoding="utf-8") as f:
        for line_idx, line in enumerate(f, start=1):
            line = line.strip()
            if line == "":
                continue
            record = json.loads(line)
            required = ["task", "all_subtasks", "current_subtask", "frame_index"]
            missing = [k for k in required if k not in record]
            if missing:
                raise KeyError(f"Missing keys at line {line_idx}: {missing}")
            if int(record["frame_index"]) % max(1, int(frame_stride)) != 0:
                continue
            rows.append(record)
            if max_samples > 0 and len(rows) >= max_samples:
                break
    if not rows:
        raise RuntimeError("No records loaded. Check frame_stride / max_samples.")
    return rows


def train_val_split(records: list[dict[str, Any]], val_ratio: float, seed: int) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    if not (0.0 <= val_ratio < 1.0):
        raise ValueError(f"val_ratio must be in [0,1), got {val_ratio}")
    ids = list(range(len(records)))
    rnd = random.Random(seed)
    rnd.shuffle(ids)
    val_n = int(math.floor(len(records) * val_ratio))
    val_set = set(ids[:val_n])
    train, val = [], []
    for idx, rec in enumerate(records):
        (val if idx in val_set else train).append(rec)
    if len(train) == 0:
        raise RuntimeError("Empty train set after split.")
    return train, val


def train_val_split_by_progress_boundary(
    records: list[dict[str, Any]],
    low: float,
    high: float,
    val_ratio: float,
    seed: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    if not (0.0 <= float(val_ratio) <= 1.0):
        raise ValueError(f"val_ratio must be in [0,1], got {val_ratio}")
    train: list[dict[str, Any]] = []
    val: list[dict[str, Any]] = []
    boundary_indices: list[int] = []
    missing_progress = 0
    for idx, rec in enumerate(records):
        # NOTE: The request mentioned "current_subtask", but in this dataset
        # the numeric progress field is `subtask_progress`. We keep a fallback.
        raw = rec.get("subtask_progress", rec.get("current_subtask", None))
        try:
            progress = float(raw)
        except (TypeError, ValueError):
            missing_progress += 1
            continue
        if progress <= float(low) or progress >= float(high):
            boundary_indices.append(idx)

    rng = random.Random(int(seed))
    boundary_indices = list(boundary_indices)
    rng.shuffle(boundary_indices)
    val_n = int(math.floor(len(boundary_indices) * float(val_ratio)))
    if float(val_ratio) > 0 and len(boundary_indices) > 0 and val_n == 0:
        val_n = 1
    val_idx_set = set(boundary_indices[:val_n])

    for idx, rec in enumerate(records):
        if idx in val_idx_set:
            val.append(rec)
        else:
            train.append(rec)

    print(
        f"Progress-boundary split: train={len(train)} val={len(val)} "
        f"(boundary_pool={len(boundary_indices)}, sampled_val={val_n}, "
        f"low<={low}, high>={high}, val_ratio={val_ratio}, missing_progress={missing_progress})"
    )
    if len(train) == 0:
        raise RuntimeError("Empty train set after progress-boundary split.")
    return train, val


def _resolve_rank_world_size() -> tuple[int, int]:
    rank = int(os.environ.get("RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    return rank, world_size


def subsample_val_per_rank(
    val_records: list[dict[str, Any]],
    *,
    max_samples_per_rank: int,
    seed: int,
) -> list[dict[str, Any]]:
    if max_samples_per_rank <= 0:
        return val_records
    rank, world_size = _resolve_rank_world_size()
    ids = list(range(len(val_records)))
    rnd = random.Random(int(seed))
    rnd.shuffle(ids)
    # Deterministic rank-sharding then cap per-rank size.
    rank_ids = ids[rank::max(1, world_size)]
    rank_ids = rank_ids[: int(max_samples_per_rank)]
    selected = [val_records[i] for i in rank_ids]
    print(
        f"Val per-rank subsample: rank={rank}/{world_size} "
        f"selected={len(selected)} from original_val={len(val_records)} "
        f"max_per_rank={max_samples_per_rank}"
    )
    return selected


class SubtaskSFTDataset(Dataset):
    def __init__(
        self,
        records: list[dict[str, Any]],
        tokenizer: AutoTokenizer,
        max_length: int,
        include_progress_fields: bool,
    ):
        self.samples = []
        skipped = 0
        for record in records:
            user_prompt = build_user_prompt(record, include_progress_fields=include_progress_fields)
            target = build_target_json(record)

            messages = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ]
            prefix_text = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
            full_text = prefix_text + target
            if tokenizer.eos_token is not None:
                full_text = full_text + tokenizer.eos_token

            prefix_ids = tokenizer(
                prefix_text,
                add_special_tokens=False,
                truncation=True,
                max_length=max_length,
            )["input_ids"]
            encoded = tokenizer(
                full_text,
                add_special_tokens=False,
                truncation=True,
                max_length=max_length,
            )
            input_ids = encoded["input_ids"]
            attention_mask = encoded["attention_mask"]
            if len(input_ids) <= len(prefix_ids):
                skipped += 1
                continue
            labels = input_ids.copy()
            for i in range(min(len(prefix_ids), len(labels))):
                labels[i] = -100
            self.samples.append(
                {
                    "input_ids": input_ids,
                    "attention_mask": attention_mask,
                    "labels": labels,
                }
            )
        if len(self.samples) == 0:
            raise RuntimeError("No valid samples after tokenization.")
        if skipped > 0:
            print(f"[warn] skipped {skipped} truncated-only samples.")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        return self.samples[idx]


@dataclass
class DataCollatorForCausalSFT:
    pad_token_id: int
    label_pad_token_id: int = -100

    def __call__(self, features: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        max_len = max(len(f["input_ids"]) for f in features)
        input_ids, attention_mask, labels = [], [], []
        for f in features:
            cur_len = len(f["input_ids"])
            pad_len = max_len - cur_len
            input_ids.append(f["input_ids"] + [self.pad_token_id] * pad_len)
            attention_mask.append(f["attention_mask"] + [0] * pad_len)
            labels.append(f["labels"] + [self.label_pad_token_id] * pad_len)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }


def _compute_generate_json_acc(
    *,
    model: torch.nn.Module,
    eval_dataset,
    tokenizer,
    max_new_tokens: int,
    max_samples: int,
) -> dict[str, float]:
    total = 0
    valid_gt = 0
    pred_valid = 0
    correct = 0
    model_device = next(model.parameters()).device

    with torch.no_grad():
        for i in range(len(eval_dataset)):
            if max_samples > 0 and total >= max_samples:
                break
            sample = eval_dataset[i]
            input_ids = sample["input_ids"]
            labels = sample["labels"]
            prompt_ids = [tid for tid, lab in zip(input_ids, labels) if int(lab) == -100]
            gt_ids = [int(lab) for lab in labels if int(lab) != -100]
            if len(prompt_ids) == 0 or len(gt_ids) == 0:
                continue

            inp = torch.tensor([prompt_ids], dtype=torch.long, device=model_device)
            attn = torch.ones_like(inp, dtype=torch.long, device=model_device)
            generated = model.generate(
                input_ids=inp,
                attention_mask=attn,
                do_sample=False,
                max_new_tokens=int(max_new_tokens),
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
            out_ids = generated[0, inp.shape[1] :].detach().cpu().tolist()

            pred_text = tokenizer.decode(out_ids, skip_special_tokens=True)
            gt_text = tokenizer.decode(gt_ids, skip_special_tokens=True)
            pred_id = _extract_subtask_id_from_text(pred_text)
            gt_id = _extract_subtask_id_from_text(gt_text)

            total += 1
            if gt_id is not None:
                valid_gt += 1
                if pred_id is not None:
                    pred_valid += 1
                if pred_id is not None and int(pred_id) == int(gt_id):
                    correct += 1

    metrics = {
        "generate_json_total": float(total),
        "generate_json_valid_gt": float(valid_gt),
        "generate_json_pred_valid": float(pred_valid),
    }
    if valid_gt > 0:
        metrics["generate_subtask_id_acc"] = float(correct) / float(valid_gt)
    else:
        metrics["generate_subtask_id_acc"] = 0.0
    return metrics


class JsonEvalTrainer(Trainer):
    def __init__(
        self,
        *args,
        json_eval_enabled: bool = False,
        json_eval_tokenizer=None,
        json_eval_max_new_tokens: int = 32,
        json_eval_max_samples: int = 0,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.json_eval_enabled = bool(json_eval_enabled)
        self.json_eval_tokenizer = json_eval_tokenizer
        self.json_eval_max_new_tokens = int(json_eval_max_new_tokens)
        self.json_eval_max_samples = int(json_eval_max_samples)

    def evaluate(
        self,
        eval_dataset=None,
        ignore_keys=None,
        metric_key_prefix: str = "eval",
        **kwargs,
    ):
        metrics = super().evaluate(
            eval_dataset=eval_dataset,
            ignore_keys=ignore_keys,
            metric_key_prefix=metric_key_prefix,
            **kwargs,
        )
        if not self.json_eval_enabled or self.json_eval_tokenizer is None:
            return metrics

        target_eval_dataset = eval_dataset if eval_dataset is not None else self.eval_dataset
        if target_eval_dataset is None or len(target_eval_dataset) == 0:
            return metrics

        extra = _compute_generate_json_acc(
            model=self.model,
            eval_dataset=target_eval_dataset,
            tokenizer=self.json_eval_tokenizer,
            max_new_tokens=self.json_eval_max_new_tokens,
            max_samples=self.json_eval_max_samples,
        )
        prefixed = {f"{metric_key_prefix}_{k}": v for k, v in extra.items()}
        metrics.update(prefixed)
        self.log(prefixed)
        return metrics


def maybe_wrap_lora(model: torch.nn.Module, args: argparse.Namespace) -> torch.nn.Module:
    if not args.use_lora:
        return model
    try:
        from peft import LoraConfig, TaskType, get_peft_model
    except Exception as exc:
        raise ImportError(
            "LoRA requested but `peft` is not installed. "
            "Install with: pip install peft"
        ) from exc

    target_modules = [x.strip() for x in args.lora_target_modules.split(",") if x.strip()]
    lora_cfg = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=int(args.lora_r),
        lora_alpha=int(args.lora_alpha),
        lora_dropout=float(args.lora_dropout),
        target_modules=target_modules,
        bias="none",
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()
    return model


def _extract_subtask_id_from_text(text: str) -> int | None:
    text = str(text).strip()
    if text == "":
        return None
    try:
        payload = json.loads(text)
        if isinstance(payload, dict) and "subtask_id" in payload:
            return int(payload["subtask_id"])
    except Exception:
        pass
    match = re.search(r'"subtask_id"\s*:\s*(-?\d+)', text)
    if match:
        return int(match.group(1))
    match = re.search(r"(-?\d+)", text)
    if match:
        return int(match.group(1))
    return None


def _build_compute_metrics(tokenizer):
    def compute_metrics(eval_pred):
        preds = eval_pred.predictions
        labels = eval_pred.label_ids

        preds = np.asarray(preds)
        labels = np.asarray(labels)
        if preds.ndim == 3:
            pred_ids = preds.argmax(axis=-1)
        else:
            pred_ids = preds

        total_tokens = 0
        correct_tokens = 0
        total_samples = 0
        exact_match = 0
        valid_id_samples = 0
        correct_id_samples = 0

        for i in range(labels.shape[0]):
            mask = labels[i] != -100
            if not np.any(mask):
                continue
            gt_ids = labels[i][mask]
            pr_ids = pred_ids[i][mask]

            total_samples += 1
            total_tokens += int(gt_ids.shape[0])
            correct_tokens += int((gt_ids == pr_ids).sum())
            if np.array_equal(gt_ids, pr_ids):
                exact_match += 1

            gt_text = tokenizer.decode(gt_ids.tolist(), skip_special_tokens=True)
            pr_text = tokenizer.decode(pr_ids.tolist(), skip_special_tokens=True)
            gt_subtask_id = _extract_subtask_id_from_text(gt_text)
            pr_subtask_id = _extract_subtask_id_from_text(pr_text)
            if gt_subtask_id is not None:
                valid_id_samples += 1
                if pr_subtask_id is not None and int(pr_subtask_id) == int(gt_subtask_id):
                    correct_id_samples += 1

        metrics = {
            "token_acc": (correct_tokens / total_tokens) if total_tokens > 0 else 0.0,
            "sequence_exact_match": (exact_match / total_samples) if total_samples > 0 else 0.0,
        }
        if valid_id_samples > 0:
            metrics["subtask_id_acc"] = correct_id_samples / valid_id_samples
        return metrics

    return compute_metrics


def main() -> None:
    args = parse_args()
    seed_everything(int(args.seed))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.wandb:
        os.environ.setdefault("WANDB_PROJECT", str(args.wandb_project))
        os.environ.setdefault("WANDB_MODE", str(args.wandb_mode))

    planning_path = args.dataset_dir / "meta" / "libero10_planning.jsonl"
    records = load_planning_records(
        planning_path,
        frame_stride=int(args.frame_stride),
        max_samples=int(args.max_samples),
    )
    train_records, val_records = train_val_split_by_progress_boundary(
        records,
        low=float(args.val_progress_low),
        high=float(args.val_progress_high),
        val_ratio=float(args.val_ratio),
        seed=int(args.seed),
    )
    val_records = subsample_val_per_rank(
        val_records,
        max_samples_per_rank=int(args.val_max_samples_per_rank),
        seed=int(args.seed),
    )
    print(
        f"Loaded records={len(records)} train={len(train_records)} val={len(val_records)} "
        f"from {planning_path}"
    )

    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    torch_dtype = torch.bfloat16 if args.use_bf16 else (torch.float16 if args.use_fp16 else torch.float32)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        trust_remote_code=True,
        torch_dtype=torch_dtype,
    )
    if args.gradient_checkpointing:
        model.gradient_checkpointing_enable()
        model.config.use_cache = False
    model = maybe_wrap_lora(model, args)

    train_ds = SubtaskSFTDataset(
        records=train_records,
        tokenizer=tokenizer,
        max_length=int(args.max_length),
        include_progress_fields=bool(args.include_progress_fields),
    )
    val_ds = None
    if len(val_records) > 0:
        val_ds = SubtaskSFTDataset(
            records=val_records,
            tokenizer=tokenizer,
            max_length=int(args.max_length),
            include_progress_fields=bool(args.include_progress_fields),
        )
    print(f"Tokenized train samples={len(train_ds)} val samples={(len(val_ds) if val_ds is not None else 0)}")

    collator = DataCollatorForCausalSFT(pad_token_id=int(tokenizer.pad_token_id))
    train_arg_kwargs = {
        "output_dir": str(args.output_dir),
        "learning_rate": float(args.learning_rate),
        "weight_decay": float(args.weight_decay),
        "num_train_epochs": float(args.num_train_epochs),
        "warmup_ratio": float(args.warmup_ratio),
        "per_device_train_batch_size": int(args.per_device_train_batch_size),
        "per_device_eval_batch_size": int(args.per_device_eval_batch_size),
        "gradient_accumulation_steps": int(args.gradient_accumulation_steps),
        "logging_steps": int(args.logging_steps),
        "save_steps": int(args.save_steps),
        "save_total_limit": int(args.save_total_limit),
        "bf16": bool(args.use_bf16),
        "fp16": bool(args.use_fp16),
        "eval_steps": int(args.eval_steps),
        "save_strategy": "steps",
        "report_to": (["wandb"] if args.wandb and args.wandb_mode != "disabled" else "none"),
        "remove_unused_columns": False,
    }
    if args.wandb and args.wandb_run_name is not None:
        train_arg_kwargs["run_name"] = str(args.wandb_run_name)
    ta_params = inspect.signature(TrainingArguments.__init__).parameters
    eval_value = "steps" if val_ds is not None else "no"
    if "eval_strategy" in ta_params:
        train_arg_kwargs["eval_strategy"] = eval_value
    elif "evaluation_strategy" in ta_params:
        train_arg_kwargs["evaluation_strategy"] = eval_value
    train_args = TrainingArguments(**train_arg_kwargs)

    trainer_kwargs = {
        "model": model,
        "args": train_args,
        "train_dataset": train_ds,
        "eval_dataset": val_ds,
        "data_collator": collator,
        "compute_metrics": _build_compute_metrics(tokenizer),
    }
    trainer_params = inspect.signature(Trainer.__init__).parameters
    if "tokenizer" in trainer_params:
        trainer_kwargs["tokenizer"] = tokenizer
    elif "processing_class" in trainer_params:
        trainer_kwargs["processing_class"] = tokenizer
    if "preprocess_logits_for_metrics" in trainer_params:
        trainer_kwargs["preprocess_logits_for_metrics"] = (
            lambda logits, labels: logits[0] if isinstance(logits, tuple) else logits
        )
    trainer = JsonEvalTrainer(
        **trainer_kwargs,
        json_eval_enabled=bool(args.eval_generate_json_acc),
        json_eval_tokenizer=tokenizer,
        json_eval_max_new_tokens=int(args.eval_generate_max_new_tokens),
        json_eval_max_samples=int(args.eval_generate_max_samples),
    )
    trainer.train()

    trainer.save_model(str(args.output_dir / "final"))
    tokenizer.save_pretrained(str(args.output_dir / "final"))
    print(f"Saved model/tokenizer to: {args.output_dir / 'final'}")


if __name__ == "__main__":
    main()
