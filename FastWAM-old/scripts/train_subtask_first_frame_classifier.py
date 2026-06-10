#!/usr/bin/env python3
"""Train a standalone classifier for annotation.is_subtask_first_frame.

The model consumes current task id, current subtask id, robot state, and a short
history of observation images. Positives and negatives are balanced within each
(task, subtask) group after an episode-level train/validation split.
"""

from __future__ import annotations

import argparse
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import av
import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn as nn
from PIL import Image
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm


def _ensure_torchvision_nms_stub() -> None:
    """Avoid torchvision import failure when optional C++ ops are unavailable."""
    try:
        torch._C._dispatch_has_kernel_for_dispatch_key("torchvision::nms", "Meta")
    except RuntimeError:
        try:
            lib = torch.library.Library("torchvision", "DEF")
            lib.define("nms(Tensor dets, Tensor scores, float iou_threshold) -> Tensor")
        except RuntimeError:
            pass


_ensure_torchvision_nms_stub()

from torchvision import models, transforms

try:
    import wandb

    HAS_WANDB = True
except Exception:
    wandb = None
    HAS_WANDB = False


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train a task/subtask/obs classifier for is_subtask_first_frame."
    )
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=Path("./data/libero_10_v2_pin_lerobot_512_20av1"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("./runs/subtask_first_frame_classifier"),
    )
    parser.add_argument("--camera-keys", type=str, default="image,wrist_image")
    parser.add_argument("--history-len", type=int, default=3)
    parser.add_argument("--history-stride", type=int, default=2)
    parser.add_argument("--tile-size", type=int, default=112)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--model-type", type=str, default="auto", choices=["auto", "resnet", "vit"])
    parser.add_argument("--model-variant", type=str, default="vit_b_16")
    parser.add_argument("--pretrained", action="store_true")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-train-groups", type=int, default=0)
    parser.add_argument("--save-every", type=int, default=5)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--no-augment", action="store_true")
    parser.add_argument("--num-gpus", type=int, default=1)
    parser.add_argument("--wandb-enabled", action="store_true")
    parser.add_argument("--wandb-project", type=str, default="fast-wam")
    parser.add_argument("--wandb-name", type=str, default=None)
    parser.add_argument("--wandb-mode", type=str, default="online", choices=["online", "offline", "disabled"])
    return parser.parse_args()


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def parse_camera_keys(camera_keys: str) -> list[str]:
    keys = [key.strip() for key in camera_keys.split(",") if key.strip()]
    if not keys:
        raise ValueError("At least one camera key is required.")
    return keys


def load_meta_info(dataset_dir: Path) -> dict[str, Any]:
    path = dataset_dir / "meta" / "info.json"
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def load_episode_lengths(dataset_dir: Path) -> dict[int, int]:
    path = dataset_dir / "meta" / "episodes.jsonl"
    lengths: dict[int, int] = {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            lengths[int(row["episode_index"])] = int(row["length"])
    return lengths


def _to_float_list(value: Any) -> list[float]:
    if hasattr(value, "as_py"):
        value = value.as_py()
    if isinstance(value, np.ndarray):
        return value.astype(np.float32).tolist()
    return [float(x) for x in value]


def load_records(dataset_dir: Path) -> list[dict[str, Any]]:
    data_root = dataset_dir / "data"
    parquet_paths = sorted(data_root.glob("chunk-*/*.parquet"))
    if not parquet_paths:
        raise FileNotFoundError(f"No parquet files found under {data_root}")

    columns = [
        "episode_index",
        "frame_index",
        "task_index",
        "annotation.language.language_instruction",
        "annotation.current_subtask",
        "annotation.is_subtask_first_frame",
        "observation.state",
    ]
    records: list[dict[str, Any]] = []
    for path in parquet_paths:
        table = pq.read_table(path, columns=columns)
        data = table.to_pydict()
        for i in range(table.num_rows):
            records.append(
                {
                    "episode_index": int(data["episode_index"][i]),
                    "frame_index": int(data["frame_index"][i]),
                    "task_index": int(data["task_index"][i]),
                    "task": str(data["annotation.language.language_instruction"][i]),
                    "current_subtask": str(data["annotation.current_subtask"][i]),
                    "label": int(data["annotation.is_subtask_first_frame"][i]),
                    "state": _to_float_list(data["observation.state"][i]),
                }
            )
    return records


def build_subtask_map(records: list[dict[str, Any]]) -> dict[str, int]:
    subtasks = sorted({str(record["current_subtask"]) for record in records})
    return {subtask: idx for idx, subtask in enumerate(subtasks)}


def split_by_episode(
    records: list[dict[str, Any]],
    val_ratio: float,
    seed: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    episodes = sorted({int(record["episode_index"]) for record in records})
    rng = random.Random(seed)
    rng.shuffle(episodes)
    val_count = max(1, int(round(len(episodes) * val_ratio)))
    val_episodes = set(episodes[:val_count])
    train_records = [record for record in records if int(record["episode_index"]) not in val_episodes]
    val_records = [record for record in records if int(record["episode_index"]) in val_episodes]
    return train_records, val_records


def balance_by_task_subtask(
    records: list[dict[str, Any]],
    seed: int,
    max_groups: int = 0,
) -> list[dict[str, Any]]:
    grouped: dict[tuple[int, str], dict[int, list[dict[str, Any]]]] = defaultdict(
        lambda: {0: [], 1: []}
    )
    for record in records:
        key = (int(record["task_index"]), str(record["current_subtask"]))
        grouped[key][int(record["label"])].append(record)

    rng = random.Random(seed)
    balanced: list[dict[str, Any]] = []
    dropped_groups = 0
    used_groups = 0
    for key in sorted(grouped.keys()):
        pos = grouped[key][1]
        neg = grouped[key][0]
        if not pos or not neg:
            dropped_groups += 1
            continue
        if max_groups > 0 and used_groups >= max_groups:
            break
        n = min(len(pos), len(neg))
        balanced.extend(rng.sample(pos, n))
        balanced.extend(rng.sample(neg, n))
        used_groups += 1

    rng.shuffle(balanced)
    print(
        "Balanced samples:",
        len(balanced),
        "labels=",
        dict(Counter(int(r["label"]) for r in balanced)),
        "dropped_groups=",
        dropped_groups,
    )
    return balanced


def json_safe(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    return value


def flatten_metrics(prefix: str, metrics: dict[str, float]) -> dict[str, float]:
    return {f"{prefix}/{key}": float(value) for key, value in metrics.items()}


def summarize_records(name: str, records: list[dict[str, Any]]) -> None:
    labels = Counter(int(record["label"]) for record in records)
    groups = {(int(record["task_index"]), str(record["current_subtask"])) for record in records}
    episodes = {int(record["episode_index"]) for record in records}
    print(
        f"{name}: samples={len(records)} episodes={len(episodes)} "
        f"groups={len(groups)} labels={dict(labels)}"
    )


class SequentialAvFrameReader:
    """AV1-friendly reader that avoids fragile random seek.

    PyAV can decode these videos sequentially on this machine, while random seek
    and OpenCV frame access can fail for the AV1 files. Each worker owns its
    reader, so keeping one open container per video path is safe.
    """

    def __init__(self, dataset_dir: Path, meta_info: dict[str, Any], camera_keys: list[str]) -> None:
        self.dataset_dir = Path(dataset_dir)
        self.camera_keys = list(camera_keys)
        self.chunks_size = int(meta_info.get("chunks_size", 1000))
        self.video_path_tmpl = str(meta_info.get("video_path", ""))
        if not self.video_path_tmpl:
            raise ValueError("meta/info.json is missing `video_path`.")
        self._states: dict[str, dict[str, Any]] = {}

    def _video_abs_path(self, episode_index: int, camera_key: str) -> Path:
        episode_chunk = int(episode_index) // max(1, self.chunks_size)
        video_key = f"observation.images.{camera_key}"
        rel = self.video_path_tmpl.format(
            episode_chunk=episode_chunk,
            video_key=video_key,
            episode_index=int(episode_index),
        )
        return self.dataset_dir / rel

    def _open_state(self, path: Path) -> dict[str, Any]:
        key = str(path)
        old_state = self._states.pop(key, None)
        if old_state is not None:
            old_state["container"].close()
        container = av.open(str(path))
        stream = container.streams.video[0]
        state = {
            "container": container,
            "stream": stream,
            "decoder": container.decode(stream),
            "next_index": 0,
        }
        self._states[key] = state
        return state

    def read_frame(self, episode_index: int, frame_index: int, camera_key: str) -> Image.Image:
        path = self._video_abs_path(episode_index, camera_key)
        key = str(path)
        state = self._states.get(key)
        if state is None or int(frame_index) < int(state["next_index"]):
            state = self._open_state(path)

        while int(state["next_index"]) <= int(frame_index):
            try:
                frame = next(state["decoder"])
            except StopIteration as exc:
                raise RuntimeError(
                    f"Could not decode frame {frame_index} from {path}; "
                    f"video ended at frame {state['next_index']}."
                ) from exc
            current_index = int(state["next_index"])
            state["next_index"] = current_index + 1
            if current_index == int(frame_index):
                return Image.fromarray(frame.to_ndarray(format="rgb24"), mode="RGB")

        raise RuntimeError(f"Unexpected decode state for frame {frame_index} from {path}")

    def close(self) -> None:
        for state in self._states.values():
            state["container"].close()
        self._states.clear()


class FirstFrameDataset(Dataset):
    def __init__(
        self,
        records: list[dict[str, Any]],
        dataset_dir: Path,
        meta_info: dict[str, Any],
        camera_keys: list[str],
        episode_lengths: dict[int, int],
        subtask_to_idx: dict[str, int],
        transform: transforms.Compose,
        history_len: int,
        history_stride: int,
        tile_size: int,
    ) -> None:
        self.records = records
        self.dataset_dir = dataset_dir
        self.meta_info = meta_info
        self.camera_keys = camera_keys
        self.episode_lengths = episode_lengths
        self.subtask_to_idx = subtask_to_idx
        self.transform = transform
        self.history_len = int(history_len)
        self.history_stride = int(history_stride)
        self.tile_size = int(tile_size)
        self._frame_reader: SequentialAvFrameReader | None = None

    @property
    def frame_reader(self) -> SequentialAvFrameReader:
        if self._frame_reader is None:
            self._frame_reader = SequentialAvFrameReader(
                self.dataset_dir,
                self.meta_info,
                self.camera_keys,
            )
        return self._frame_reader

    def __len__(self) -> int:
        return len(self.records)

    def _history_indices(self, episode_index: int, frame_index: int) -> list[int]:
        length = self.episode_lengths.get(int(episode_index), frame_index + 1)
        indices = []
        for offset in reversed(range(self.history_len)):
            idx = int(frame_index) - offset * self.history_stride
            idx = max(0, min(idx, max(0, int(length) - 1)))
            indices.append(idx)
        return indices

    def _make_image_grid(self, record: dict[str, Any]) -> Image.Image:
        episode_index = int(record["episode_index"])
        frame_indices = self._history_indices(episode_index, int(record["frame_index"]))
        width = self.tile_size * len(self.camera_keys)
        height = self.tile_size * len(frame_indices)
        canvas = Image.new("RGB", (width, height))

        for row, frame_index in enumerate(frame_indices):
            for col, camera_key in enumerate(self.camera_keys):
                image = self.frame_reader.read_frame(episode_index, frame_index, camera_key)
                image = image.resize((self.tile_size, self.tile_size), Image.BILINEAR)
                canvas.paste(image, (col * self.tile_size, row * self.tile_size))
        return canvas

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        record = self.records[idx]
        image = self.transform(self._make_image_grid(record))
        state = torch.as_tensor(record["state"], dtype=torch.float32)
        return {
            "image": image,
            "state": state,
            "task_id": torch.tensor(int(record["task_index"]), dtype=torch.long),
            "subtask_id": torch.tensor(
                self.subtask_to_idx[str(record["current_subtask"])],
                dtype=torch.long,
            ),
            "label": torch.tensor(float(record["label"]), dtype=torch.float32),
        }


class FirstFrameClassifier(nn.Module):
    def __init__(
        self,
        model_type: str,
        model_variant: str,
        num_tasks: int,
        num_subtasks: int,
        state_dim: int,
        pretrained: bool,
    ) -> None:
        super().__init__()
        model_type = self._resolve_model_type(model_type, model_variant)
        backbone, visual_dim = self._create_backbone(model_type, model_variant, pretrained)
        self.backbone = backbone

        emb_dim = 32
        self.task_emb = nn.Embedding(num_tasks, emb_dim)
        self.subtask_emb = nn.Embedding(num_subtasks, emb_dim)
        self.state_mlp = nn.Sequential(
            nn.LayerNorm(state_dim),
            nn.Linear(state_dim, 64),
            nn.ReLU(inplace=True),
        )
        self.head = nn.Sequential(
            nn.Linear(visual_dim + emb_dim * 2 + 64, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.2),
            nn.Linear(256, 1),
        )

    @staticmethod
    def _resolve_model_type(model_type: str, model_variant: str) -> str:
        if model_type != "auto":
            return model_type
        if model_variant.startswith("resnet"):
            return "resnet"
        if model_variant.startswith("vit_"):
            return "vit"
        raise ValueError(
            f"Cannot infer model type from variant `{model_variant}`. "
            "Please pass --model-type resnet or --model-type vit."
        )

    @staticmethod
    def _create_backbone(
        model_type: str,
        model_variant: str,
        pretrained: bool,
    ) -> tuple[nn.Module, int]:
        model_fn = getattr(models, model_variant, None)
        if model_fn is None:
            raise ValueError(f"Unsupported torchvision model: {model_variant}")
        weights = "DEFAULT" if pretrained else None
        backbone = model_fn(weights=weights)

        if model_type == "resnet":
            if not hasattr(backbone, "fc"):
                raise ValueError(f"`{model_variant}` is not a ResNet-style model with .fc")
            visual_dim = int(backbone.fc.in_features)
            backbone.fc = nn.Identity()
            return backbone, visual_dim

        if model_type == "vit":
            if hasattr(backbone, "heads") and hasattr(backbone.heads, "head"):
                visual_dim = int(backbone.heads.head.in_features)
                backbone.heads.head = nn.Identity()
                return backbone, visual_dim
            if hasattr(backbone, "head"):
                visual_dim = int(backbone.head.in_features)
                backbone.head = nn.Identity()
                return backbone, visual_dim
            raise ValueError(f"`{model_variant}` is not a supported ViT-style torchvision model")

        raise ValueError(f"Unsupported model_type: {model_type}")

    def forward(
        self,
        image: torch.Tensor,
        state: torch.Tensor,
        task_id: torch.Tensor,
        subtask_id: torch.Tensor,
    ) -> torch.Tensor:
        visual = self.backbone(image)
        features = torch.cat(
            [
                visual,
                self.task_emb(task_id),
                self.subtask_emb(subtask_id),
                self.state_mlp(state),
            ],
            dim=1,
        )
        return self.head(features).squeeze(1)


def move_batch(batch: dict[str, torch.Tensor], device: torch.device) -> dict[str, torch.Tensor]:
    return {key: value.to(device, non_blocking=True) for key, value in batch.items()}


def binary_metrics(logits: torch.Tensor, labels: torch.Tensor) -> dict[str, float]:
    probs = torch.sigmoid(logits)
    preds = (probs >= 0.5).to(labels.dtype)
    tp = torch.logical_and(preds == 1, labels == 1).sum().item()
    tn = torch.logical_and(preds == 0, labels == 0).sum().item()
    fp = torch.logical_and(preds == 1, labels == 0).sum().item()
    fn = torch.logical_and(preds == 0, labels == 1).sum().item()
    total = max(1, tp + tn + fp + fn)
    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    f1 = 2 * precision * recall / max(1e-12, precision + recall)
    return {
        "accuracy": (tp + tn) / total,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "tp": float(tp),
        "tn": float(tn),
        "fp": float(fp),
        "fn": float(fn),
    }


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None,
    epoch: int,
    phase: str,
) -> dict[str, float]:
    is_train = optimizer is not None
    model.train(is_train)
    total_loss = 0.0
    all_logits = []
    all_labels = []
    pbar = tqdm(loader, desc=f"{phase} epoch {epoch}", dynamic_ncols=True)

    for batch in pbar:
        batch = move_batch(batch, device)
        with torch.set_grad_enabled(is_train):
            logits = model(
                batch["image"],
                batch["state"],
                batch["task_id"],
                batch["subtask_id"],
            )
            loss = criterion(logits, batch["label"])
            if is_train:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()

        total_loss += float(loss.item())
        all_logits.append(logits.detach().cpu())
        all_labels.append(batch["label"].detach().cpu())
        if all_logits:
            metrics = binary_metrics(torch.cat(all_logits), torch.cat(all_labels))
            pbar.set_postfix(loss=f"{loss.item():.4f}", f1=f"{metrics['f1']:.3f}")

    logits = torch.cat(all_logits) if all_logits else torch.empty(0)
    labels = torch.cat(all_labels) if all_labels else torch.empty(0)
    metrics = binary_metrics(logits, labels) if len(labels) else {}
    metrics["loss"] = total_loss / max(1, len(loader))
    return metrics


def save_checkpoint(
    path: Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    epoch: int,
    args: argparse.Namespace,
    subtask_to_idx: dict[str, int],
    metrics: dict[str, Any],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    model_to_save = model.module if isinstance(model, nn.DataParallel) else model
    torch.save(
        {
            "epoch": epoch,
            "model_state_dict": model_to_save.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict() if scheduler else None,
            "args": json_safe(vars(args)),
            "subtask_to_idx": subtask_to_idx,
            "metrics": metrics,
        },
        path,
    )
    print(f"Saved checkpoint: {path}")


def main() -> None:
    args = parse_args()
    seed_everything(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    meta_info = load_meta_info(args.dataset_dir)
    episode_lengths = load_episode_lengths(args.dataset_dir)
    camera_keys = parse_camera_keys(args.camera_keys)

    records = load_records(args.dataset_dir)
    subtask_to_idx = build_subtask_map(records)
    num_tasks = max(int(record["task_index"]) for record in records) + 1
    state_dim = len(records[0]["state"])

    summarize_records("raw", records)
    train_raw, val_raw = split_by_episode(records, args.val_ratio, args.seed)
    train_records = balance_by_task_subtask(train_raw, args.seed, args.max_train_groups)
    val_records = balance_by_task_subtask(val_raw, args.seed + 1)
    summarize_records("train_balanced", train_records)
    summarize_records("val_balanced", val_records)

    if not train_records or not val_records:
        raise RuntimeError("Balanced train/val split is empty.")

    normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    train_tfms = [
        transforms.Resize((args.image_size, args.image_size)),
        transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.10),
        transforms.ToTensor(),
        normalize,
    ]
    if args.no_augment:
        train_tfms = [transforms.Resize((args.image_size, args.image_size)), transforms.ToTensor(), normalize]
    val_tfms = [transforms.Resize((args.image_size, args.image_size)), transforms.ToTensor(), normalize]

    train_ds = FirstFrameDataset(
        train_records,
        args.dataset_dir,
        meta_info,
        camera_keys,
        episode_lengths,
        subtask_to_idx,
        transforms.Compose(train_tfms),
        args.history_len,
        args.history_stride,
        args.tile_size,
    )
    val_ds = FirstFrameDataset(
        val_records,
        args.dataset_dir,
        meta_info,
        camera_keys,
        episode_lengths,
        subtask_to_idx,
        transforms.Compose(val_tfms),
        args.history_len,
        args.history_stride,
        args.tile_size,
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        drop_last=True,
        persistent_workers=args.num_workers > 0,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        drop_last=False,
        persistent_workers=args.num_workers > 0,
    )

    model = FirstFrameClassifier(
        model_type=args.model_type,
        model_variant=args.model_variant,
        num_tasks=num_tasks,
        num_subtasks=len(subtask_to_idx),
        state_dim=state_dim,
        pretrained=args.pretrained,
    ).to(device)
    if device.type == "cuda" and args.num_gpus > 1:
        model = nn.DataParallel(model, device_ids=list(range(min(args.num_gpus, torch.cuda.device_count()))))

    criterion = nn.BCEWithLogitsLoss()
    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = CosineAnnealingLR(optimizer, T_max=max(1, args.epochs), eta_min=args.lr * 0.01)

    config_path = args.output_dir / "run_config.json"
    with config_path.open("w", encoding="utf-8") as f:
        json.dump(
            {
                "args": json_safe(vars(args)),
                "num_tasks": num_tasks,
                "num_subtasks": len(subtask_to_idx),
                "state_dim": state_dim,
                "camera_keys": camera_keys,
                "subtask_to_idx": subtask_to_idx,
            },
            f,
            indent=2,
            ensure_ascii=False,
        )

    if args.wandb_enabled and args.wandb_mode != "disabled":
        if not HAS_WANDB:
            raise ImportError("wandb is not installed, but --wandb-enabled was passed.")
        wandb.init(
            project=args.wandb_project,
            name=args.wandb_name,
            mode=args.wandb_mode,
            config={
                "args": json_safe(vars(args)),
                "num_tasks": num_tasks,
                "num_subtasks": len(subtask_to_idx),
                "state_dim": state_dim,
                "train_samples": len(train_records),
                "val_samples": len(val_records),
                "camera_keys": camera_keys,
            },
            tags=["subtask_first_frame", str(args.model_variant), f"history_{args.history_len}"],
        )

    best_f1 = -math.inf
    history: list[dict[str, Any]] = []
    for epoch in range(1, args.epochs + 1):
        train_metrics = run_epoch(model, train_loader, criterion, device, optimizer, epoch, "train")
        val_metrics = run_epoch(model, val_loader, criterion, device, None, epoch, "val")
        scheduler.step()

        row = {
            "epoch": epoch,
            "train": train_metrics,
            "val": val_metrics,
            "lr": optimizer.param_groups[0]["lr"],
        }
        history.append(row)
        with (args.output_dir / "metrics.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

        if args.wandb_enabled and HAS_WANDB and wandb.run is not None:
            wandb.log(
                {
                    "epoch": epoch,
                    "lr": float(row["lr"]),
                    **flatten_metrics("train", train_metrics),
                    **flatten_metrics("val", val_metrics),
                },
                step=epoch,
            )

        print(
            f"Epoch {epoch}: train_loss={train_metrics['loss']:.4f} "
            f"train_f1={train_metrics['f1']:.4f} val_loss={val_metrics['loss']:.4f} "
            f"val_acc={val_metrics['accuracy']:.4f} val_f1={val_metrics['f1']:.4f} "
            f"val_precision={val_metrics['precision']:.4f} val_recall={val_metrics['recall']:.4f}"
        )

        is_best = val_metrics["f1"] > best_f1
        if is_best:
            best_f1 = val_metrics["f1"]
            if args.wandb_enabled and HAS_WANDB and wandb.run is not None:
                wandb.run.summary["best_val_f1"] = float(best_f1)
                wandb.run.summary["best_epoch"] = int(epoch)
            save_checkpoint(
                args.output_dir / "best_model.pt",
                model,
                optimizer,
                scheduler,
                epoch,
                args,
                subtask_to_idx,
                row,
            )
        if epoch % args.save_every == 0:
            save_checkpoint(
                args.output_dir / f"checkpoint_epoch_{epoch:03d}.pt",
                model,
                optimizer,
                scheduler,
                epoch,
                args,
                subtask_to_idx,
                row,
            )

    with (args.output_dir / "history.json").open("w", encoding="utf-8") as f:
        json.dump(history, f, indent=2, ensure_ascii=False)
    if args.wandb_enabled and HAS_WANDB and wandb.run is not None:
        wandb.finish()
    print(f"Training complete. Best val F1={best_f1:.4f}. Output: {args.output_dir}")


if __name__ == "__main__":
    main()
