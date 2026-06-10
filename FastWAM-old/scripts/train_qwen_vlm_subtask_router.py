#!/usr/bin/env python3
"""
Supervised finetuning script for Qwen VLM subtask-id routing.

Trains a vision-language model to map:
  (multi-camera current frames + task text + candidate subtasks + optional progress context)
to:
  {"subtask_id": <int>}

Data source:
  <dataset_dir>/meta/libero10_planning.jsonl
  <dataset_dir>/meta/info.json
  <dataset_dir>/videos/...
"""

from __future__ import annotations

import argparse
import inspect
import json
import math
import os
import random
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional
from fractions import Fraction

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from transformers import AutoProcessor, Trainer, TrainingArguments

try:
    from transformers import AutoModelForImageTextToText
except Exception:  # pragma: no cover - fallback for older transformers
    AutoModelForImageTextToText = None
from transformers import AutoModelForCausalLM

try:
    from transformers import AutoModelForVision2Seq
except Exception:  # pragma: no cover - fallback for older transformers
    AutoModelForVision2Seq = None

try:
    import av
except Exception:  # pragma: no cover - optional backend
    av = None

try:
    import cv2
except Exception:  # pragma: no cover - optional backend
    cv2 = None

if av is None and cv2 is None:
    raise ImportError("At least one video backend is required: install `av` or `opencv-python`.")


SYSTEM_PROMPT = (
    "You are a robot subtask selector.\n"
    "Given current multi-camera observations, the task instruction, and candidate subtasks, "
    "select exactly one candidate id for the NEXT subtask.\n"
    "Return strictly JSON only: {\"subtask_id\": <integer>} with no extra text."
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Finetune Qwen VLM for subtask-id routing.")
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=Path("./data/libero_10_v2_pin_lerobot_512_20av1"),
    )
    parser.add_argument(
        "--model-path",
        type=str,
        required=True,
        help="Qwen VLM checkpoint path (for example Qwen2.5-VL-*).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("./runs/qwen_vlm_subtask_router"),
    )
    parser.add_argument("--max-samples", type=int, default=0, help="0 means use all.")
    parser.add_argument("--frame-stride", type=int, default=16)
    parser.add_argument(
        "--camera-keys",
        type=str,
        default="",
        help=(
            "Comma-separated camera keys under observation.images.* (for example "
            "'image,wrist_image,front_image'). Empty means auto infer from meta/info.json."
        ),
    )
    parser.add_argument(
        "--camera-count",
        type=int,
        default=3,
        help="When --camera-keys is empty, keep at most this many inferred cameras.",
    )
    parser.add_argument(
        "--image-max-side",
        type=int,
        default=384,
        help="Resize each camera image by long side before processor.",
    )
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
    parser.add_argument("--per-device-train-batch-size", type=int, default=1)
    parser.add_argument("--per-device-eval-batch-size", type=int, default=1)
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


def build_user_prompt(record: dict[str, Any], include_progress_fields: bool, camera_keys: list[str]) -> str:
    task = str(record["task"])
    candidates = list(record["all_subtasks"])
    camera_text = ", ".join(camera_keys)
    text = (
        f"Task:\n{task}\n\n"
        f"Current camera observations in order:\n{camera_text}\n\n"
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


def _parse_episode_index(record: dict[str, Any]) -> int:
    if "episode_index" in record:
        return int(record["episode_index"])
    episode_id = str(record.get("episode_id", "")).strip()
    match = re.search(r"(\d+)$", episode_id)
    if not match:
        raise ValueError(f"Cannot parse episode index from record: {record}")
    return int(match.group(1))


def load_dataset_meta(dataset_dir: Path) -> dict[str, Any]:
    info_path = dataset_dir / "meta" / "info.json"
    if not info_path.exists():
        raise FileNotFoundError(f"Missing dataset info: {info_path}")
    with info_path.open("r", encoding="utf-8") as f:
        return json.load(f)


def resolve_camera_keys(meta_info: dict[str, Any], camera_keys_arg: str, camera_count: int) -> list[str]:
    if str(camera_keys_arg).strip() != "":
        keys = [x.strip() for x in str(camera_keys_arg).split(",") if x.strip()]
        if not keys:
            raise ValueError("--camera-keys provided but empty after parsing.")
        return keys

    features = meta_info.get("features", {})
    inferred: list[str] = []
    prefix = "observation.images."
    for feature_key in sorted(features.keys()):
        if feature_key.startswith(prefix):
            inferred.append(feature_key[len(prefix) :])
    if not inferred:
        raise RuntimeError("No observation.images.* camera keys found in meta/info.json.")
    if int(camera_count) > 0:
        inferred = inferred[: int(camera_count)]
    return inferred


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
    rank_ids = ids[rank::max(1, world_size)]
    rank_ids = rank_ids[: int(max_samples_per_rank)]
    selected = [val_records[i] for i in rank_ids]
    print(
        f"Val per-rank subsample: rank={rank}/{world_size} "
        f"selected={len(selected)} from original_val={len(val_records)} "
        f"max_per_rank={max_samples_per_rank}"
    )
    return selected


def _resize_keep_aspect(image_rgb: np.ndarray, max_side: int) -> np.ndarray:
    if max_side <= 0:
        return image_rgb
    h, w = int(image_rgb.shape[0]), int(image_rgb.shape[1])
    long_side = max(h, w)
    if long_side <= max_side:
        return image_rgb
    scale = float(max_side) / float(long_side)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    pil = Image.fromarray(image_rgb.astype(np.uint8), mode="RGB")
    pil = pil.resize((new_w, new_h), resample=Image.BILINEAR)
    return np.asarray(pil, dtype=np.uint8)


class EpisodeFrameReader:
    def __init__(self, dataset_dir: Path, meta_info: dict[str, Any], camera_keys: list[str], image_max_side: int):
        self.dataset_dir = Path(dataset_dir)
        self.meta_info = meta_info
        self.camera_keys = list(camera_keys)
        self.image_max_side = int(image_max_side)
        self.chunks_size = int(meta_info.get("chunks_size", 1000))
        self.video_path_tmpl = str(meta_info.get("video_path", ""))
        if self.video_path_tmpl == "":
            raise ValueError("meta/info.json missing `video_path`.")
        self._caps: dict[str, Any] = {}
        self._av_containers: dict[str, Any] = {}
        self._av_streams: dict[str, Any] = {}

        if av is not None:
            self._decode_backend = "pyav"
        elif cv2 is not None:
            self._decode_backend = "opencv"
        else:  # pragma: no cover
            raise RuntimeError("No available video decoder backend.")
        print(f"EpisodeFrameReader backend={self._decode_backend}")

    def _video_abs_path(self, episode_index: int, camera_key: str) -> Path:
        episode_chunk = int(episode_index) // max(1, int(self.chunks_size))
        video_key = f"observation.images.{camera_key}"
        rel = self.video_path_tmpl.format(
            episode_chunk=episode_chunk,
            video_key=video_key,
            episode_index=int(episode_index),
        )
        return self.dataset_dir / rel

    def _get_cap(self, path: Path):
        if cv2 is None:
            raise RuntimeError("OpenCV backend unavailable.")
        key = str(path)
        cap = self._caps.get(key, None)
        if cap is None:
            cap = cv2.VideoCapture(key)
            if not cap.isOpened():
                raise FileNotFoundError(f"Failed to open video: {path}")
            self._caps[key] = cap
        return cap

    def _get_av_container(self, path: Path) -> tuple[Any, Any]:
        if av is None:
            raise RuntimeError("PyAV backend unavailable.")
        key = str(path)
        container = self._av_containers.get(key, None)
        stream = self._av_streams.get(key, None)
        if container is None or stream is None:
            container = av.open(key)
            if len(container.streams.video) == 0:
                raise RuntimeError(f"No video stream in file: {path}")
            stream = container.streams.video[0]
            self._av_containers[key] = container
            self._av_streams[key] = stream
        return container, stream

    def _frame_index_from_pts(self, pts: int | None, stream: Any) -> Optional[int]:
        if pts is None:
            return None
        time_base = getattr(stream, "time_base", None)
        avg_rate = getattr(stream, "average_rate", None)
        if time_base is None or avg_rate is None:
            return None
        try:
            seconds = float(pts * time_base)
            fps = float(avg_rate)
            return int(round(seconds * fps))
        except Exception:
            return None

    def _seek_pts_from_frame_index(self, frame_index: int, stream: Any) -> Optional[int]:
        time_base = getattr(stream, "time_base", None)
        avg_rate = getattr(stream, "average_rate", None)
        if time_base is None or avg_rate is None:
            return None
        try:
            fps = Fraction(avg_rate)
            sec = Fraction(int(frame_index), 1) / fps
            pts = int(sec / Fraction(time_base))
            return pts
        except Exception:
            return None

    def _read_frame_pyav(self, path: Path, frame_index: int) -> np.ndarray:
        container, stream = self._get_av_container(path)
        seek_pts = self._seek_pts_from_frame_index(frame_index=frame_index, stream=stream)
        if seek_pts is not None:
            container.seek(max(0, int(seek_pts)), stream=stream, backward=True, any_frame=False)
        else:
            container.seek(0, stream=stream, backward=True, any_frame=True)

        fallback_rgb: Optional[np.ndarray] = None
        for frame in container.decode(stream):
            rgb = frame.to_ndarray(format="rgb24")
            if fallback_rgb is None:
                fallback_rgb = rgb
            decoded_index = self._frame_index_from_pts(frame.pts, stream=stream)
            if decoded_index is None or decoded_index >= int(frame_index):
                return rgb
        if fallback_rgb is not None:
            return fallback_rgb
        raise RuntimeError(f"PyAV decode produced no frames for {path}")

    def _read_frame_opencv(self, path: Path, frame_index: int) -> np.ndarray:
        cap = self._get_cap(path)
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_index))
        ok, frame_bgr = cap.read()
        if not ok:
            raise RuntimeError(f"OpenCV failed to decode frame_index={frame_index} from {path}")
        return cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)

    def read_frame(self, episode_index: int, frame_index: int, camera_key: str) -> Image.Image:
        video_path = self._video_abs_path(episode_index=episode_index, camera_key=camera_key)
        frame_rgb: Optional[np.ndarray] = None
        decode_errors: list[str] = []

        if self._decode_backend == "pyav":
            try:
                frame_rgb = self._read_frame_pyav(path=video_path, frame_index=int(frame_index))
            except Exception as exc:
                decode_errors.append(f"pyav={exc}")
                if cv2 is not None:
                    frame_rgb = self._read_frame_opencv(path=video_path, frame_index=int(frame_index))
        else:
            try:
                frame_rgb = self._read_frame_opencv(path=video_path, frame_index=int(frame_index))
            except Exception as exc:
                decode_errors.append(f"opencv={exc}")
                if av is not None:
                    frame_rgb = self._read_frame_pyav(path=video_path, frame_index=int(frame_index))

        if frame_rgb is None:
            detail = " | ".join(decode_errors) if decode_errors else "unknown decode error"
            raise RuntimeError(
                f"Failed to decode frame (episode_index={episode_index}, frame_index={frame_index}, cam={camera_key}) "
                f"from {video_path}; detail: {detail}"
            )

        frame_rgb = _resize_keep_aspect(frame_rgb, max_side=int(self.image_max_side))
        return Image.fromarray(frame_rgb, mode="RGB")

    def close(self) -> None:
        for cap in self._caps.values():
            try:
                cap.release()
            except Exception:
                pass
        self._caps.clear()
        for container in self._av_containers.values():
            try:
                container.close()
            except Exception:
                pass
        self._av_containers.clear()
        self._av_streams.clear()


class VLSubtaskSFTDataset(Dataset):
    def __init__(
        self,
        records: list[dict[str, Any]],
        camera_keys: list[str],
        include_progress_fields: bool,
        frame_reader: EpisodeFrameReader,
    ):
        self.records = records
        self.camera_keys = list(camera_keys)
        self.include_progress_fields = bool(include_progress_fields)
        self.frame_reader = frame_reader

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        record = self.records[idx]
        episode_index = _parse_episode_index(record)
        frame_index = int(record["frame_index"])
        images: list[Image.Image] = []
        for cam_key in self.camera_keys:
            image = self.frame_reader.read_frame(
                episode_index=episode_index,
                frame_index=frame_index,
                camera_key=cam_key,
            )
            images.append(image)
        user_prompt = build_user_prompt(
            record=record,
            include_progress_fields=self.include_progress_fields,
            camera_keys=self.camera_keys,
        )
        target = build_target_json(record)
        return {
            "user_prompt": user_prompt,
            "target_text": target,
            "images": images,
        }


@dataclass
class DataCollatorForQwenVLSubtaskSFT:
    processor: Any
    max_length: int
    system_prompt: str = SYSTEM_PROMPT
    label_pad_token_id: int = -100

    def _build_user_content(self, user_prompt: str, n_images: int) -> list[dict[str, Any]]:
        content: list[dict[str, Any]] = [{"type": "text", "text": user_prompt}]
        for _ in range(int(n_images)):
            content.append({"type": "image"})
        return content

    def __call__(self, features: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        full_texts: list[str] = []
        prefix_texts: list[str] = []
        batch_images: list[list[Image.Image]] = []
        tokenizer = self.processor.tokenizer
        eos_token = tokenizer.eos_token if tokenizer.eos_token is not None else ""

        for feature in features:
            user_prompt = str(feature["user_prompt"])
            target_text = str(feature["target_text"])
            images = list(feature["images"])
            messages = [
                {"role": "system", "content": self.system_prompt},
                {"role": "user", "content": self._build_user_content(user_prompt=user_prompt, n_images=len(images))},
            ]
            prefix_text = self.processor.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
            full_text = prefix_text + target_text + eos_token
            prefix_texts.append(prefix_text)
            full_texts.append(full_text)
            batch_images.append(images)

        full_inputs = self.processor(
            text=full_texts,
            images=batch_images,
            padding=True,
            truncation=False,
            return_tensors="pt",
        )
        prefix_inputs = self.processor(
            text=prefix_texts,
            images=batch_images,
            padding=True,
            truncation=False,
            return_tensors="pt",
        )

        labels = full_inputs["input_ids"].clone()
        labels[full_inputs["attention_mask"] == 0] = int(self.label_pad_token_id)
        prefix_lengths = prefix_inputs["attention_mask"].sum(dim=1).tolist()
        for i, pre_len in enumerate(prefix_lengths):
            labels[i, : int(pre_len)] = int(self.label_pad_token_id)
        full_inputs["labels"] = labels
        return full_inputs


def maybe_wrap_lora(model: torch.nn.Module, args: argparse.Namespace) -> torch.nn.Module:
    if not args.use_lora:
        return model
    try:
        from peft import LoraConfig, TaskType, get_peft_model
    except Exception as exc:
        raise ImportError(
            "LoRA requested but `peft` is not installed. Install with: pip install peft"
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


def _build_generate_eval_metrics(
    *,
    model: torch.nn.Module,
    processor: Any,
    eval_dataset: Dataset,
    max_new_tokens: int,
    max_samples: int,
) -> dict[str, float]:
    total = 0
    valid_gt = 0
    pred_valid = 0
    correct = 0
    model_device = next(model.parameters()).device
    tokenizer = processor.tokenizer

    with torch.no_grad():
        for i in range(len(eval_dataset)):
            if max_samples > 0 and total >= max_samples:
                break
            sample = eval_dataset[i]
            user_prompt = str(sample["user_prompt"])
            gt_text = str(sample["target_text"])
            images = list(sample["images"])
            messages = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": [{"type": "text", "text": user_prompt}] + [{"type": "image"} for _ in images],
                },
            ]
            prefix_text = processor.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
            model_inputs = processor(
                text=[prefix_text],
                images=[images],
                return_tensors="pt",
            )
            model_inputs = {k: v.to(model_device) if hasattr(v, "to") else v for k, v in model_inputs.items()}
            generated = model.generate(
                **model_inputs,
                do_sample=False,
                max_new_tokens=int(max_new_tokens),
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
            prompt_len = int(model_inputs["input_ids"].shape[1])
            out_ids = generated[0, prompt_len:].detach().cpu().tolist()
            pred_text = tokenizer.decode(out_ids, skip_special_tokens=True)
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
        "generate_subtask_id_acc": (float(correct) / float(valid_gt)) if valid_gt > 0 else 0.0,
    }
    return metrics


class JsonEvalTrainer(Trainer):
    def __init__(
        self,
        *args,
        json_eval_enabled: bool = False,
        json_eval_processor=None,
        json_eval_max_new_tokens: int = 32,
        json_eval_max_samples: int = 0,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.json_eval_enabled = bool(json_eval_enabled)
        self.json_eval_processor = json_eval_processor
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
        if not self.json_eval_enabled or self.json_eval_processor is None:
            return metrics

        target_eval_dataset = eval_dataset if eval_dataset is not None else self.eval_dataset
        if target_eval_dataset is None or len(target_eval_dataset) == 0:
            return metrics

        extra = _build_generate_eval_metrics(
            model=self.model,
            processor=self.json_eval_processor,
            eval_dataset=target_eval_dataset,
            max_new_tokens=self.json_eval_max_new_tokens,
            max_samples=self.json_eval_max_samples,
        )
        prefixed = {f"{metric_key_prefix}_{k}": v for k, v in extra.items()}
        metrics.update(prefixed)
        self.log(prefixed)
        return metrics


def _load_vlm_model(model_path: str, torch_dtype: torch.dtype):
    if AutoModelForImageTextToText is not None:
        try:
            return AutoModelForImageTextToText.from_pretrained(
                model_path,
                trust_remote_code=True,
                torch_dtype=torch_dtype,
            )
        except Exception:
            pass
    if AutoModelForVision2Seq is not None:
        try:
            return AutoModelForVision2Seq.from_pretrained(
                model_path,
                trust_remote_code=True,
                torch_dtype=torch_dtype,
            )
        except Exception:
            pass
    return AutoModelForCausalLM.from_pretrained(
        model_path,
        trust_remote_code=True,
        torch_dtype=torch_dtype,
    )


def main() -> None:
    args = parse_args()
    world_size_env = int(os.environ.get("WORLD_SIZE", "1"))
    visible_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
    if visible_gpus > 1 and world_size_env <= 1:
        raise RuntimeError(
            "Detected multiple visible GPUs but WORLD_SIZE=1. "
            "Please launch with torchrun for DDP instead of plain `python` "
            "to avoid DataParallel runtime issues on Qwen VL models.\n"
            "Example:\n"
            "  torchrun --nproc_per_node=2 scripts/train_qwen_vlm_subtask_router.py ..."
        )
    seed_everything(int(args.seed))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.wandb:
        os.environ.setdefault("WANDB_PROJECT", str(args.wandb_project))
        os.environ.setdefault("WANDB_MODE", str(args.wandb_mode))

    meta_info = load_dataset_meta(args.dataset_dir)
    camera_keys = resolve_camera_keys(
        meta_info=meta_info,
        camera_keys_arg=str(args.camera_keys),
        camera_count=int(args.camera_count),
    )
    print(f"Using camera keys: {camera_keys}")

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

    processor = AutoProcessor.from_pretrained(args.model_path, trust_remote_code=True)
    tokenizer = processor.tokenizer
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    torch_dtype = torch.bfloat16 if args.use_bf16 else (torch.float16 if args.use_fp16 else torch.float32)
    model = _load_vlm_model(model_path=args.model_path, torch_dtype=torch_dtype)
    if args.gradient_checkpointing:
        model.gradient_checkpointing_enable()
        if hasattr(model, "config"):
            model.config.use_cache = False
    model = maybe_wrap_lora(model, args)

    frame_reader = EpisodeFrameReader(
        dataset_dir=args.dataset_dir,
        meta_info=meta_info,
        camera_keys=camera_keys,
        image_max_side=int(args.image_max_side),
    )

    train_ds = VLSubtaskSFTDataset(
        records=train_records,
        camera_keys=camera_keys,
        include_progress_fields=bool(args.include_progress_fields),
        frame_reader=frame_reader,
    )
    val_ds = None
    if len(val_records) > 0:
        val_ds = VLSubtaskSFTDataset(
            records=val_records,
            camera_keys=camera_keys,
            include_progress_fields=bool(args.include_progress_fields),
            frame_reader=frame_reader,
        )
    print(f"Prepared train samples={len(train_ds)} val samples={(len(val_ds) if val_ds is not None else 0)}")

    collator = DataCollatorForQwenVLSubtaskSFT(
        processor=processor,
        max_length=int(args.max_length),
    )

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
        trainer_kwargs["processing_class"] = processor
    if "preprocess_logits_for_metrics" in trainer_params:
        trainer_kwargs["preprocess_logits_for_metrics"] = (
            lambda logits, labels: logits[0] if isinstance(logits, tuple) else logits
        )
    trainer = JsonEvalTrainer(
        **trainer_kwargs,
        json_eval_enabled=bool(args.eval_generate_json_acc),
        json_eval_processor=processor,
        json_eval_max_new_tokens=int(args.eval_generate_max_new_tokens),
        json_eval_max_samples=int(args.eval_generate_max_samples),
    )
    try:
        trainer.train()
        trainer.save_model(str(args.output_dir / "final"))
        processor.save_pretrained(str(args.output_dir / "final"))
        print(f"Saved model/processor to: {args.output_dir / 'final'}")
    finally:
        frame_reader.close()


if __name__ == "__main__":
    main()
