#!/usr/bin/env python3
"""Find the best probability threshold for a trained first-frame classifier."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader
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

from torchvision import transforms

from train_subtask_first_frame_classifier import (
    FirstFrameClassifier,
    FirstFrameDataset,
    balance_by_task_subtask,
    binary_metrics,
    build_subtask_map,
    json_safe,
    load_episode_lengths,
    load_meta_info,
    load_records,
    parse_camera_keys,
    split_by_episode,
    summarize_records,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Sweep thresholds and find the best validation accuracy."
    )
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--dataset-dir", type=Path, default=None)
    parser.add_argument("--output-json", type=Path, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--raw-val", action="store_true", help="Use natural validation distribution instead of balanced val.")
    parser.add_argument("--threshold-steps", type=int, default=1001)
    return parser.parse_args()


def _arg(saved_args: dict[str, Any], key: str, default: Any) -> Any:
    return saved_args.get(key, default)


def threshold_metrics(probs: torch.Tensor, labels: torch.Tensor, threshold: float) -> dict[str, float]:
    logits_like = torch.logit(probs.clamp(1e-6, 1 - 1e-6))
    metrics = binary_metrics(logits_like - torch.logit(torch.tensor(float(threshold)).clamp(1e-6, 1 - 1e-6)), labels)
    metrics["threshold"] = float(threshold)
    return metrics


def find_best_threshold(
    probs: torch.Tensor,
    labels: torch.Tensor,
    threshold_steps: int,
) -> dict[str, float]:
    if threshold_steps < 2:
        raise ValueError("--threshold-steps must be >= 2")

    best: dict[str, float] | None = None
    for threshold in torch.linspace(0.0, 1.0, steps=threshold_steps).tolist():
        metrics = threshold_metrics(probs, labels, float(threshold))
        if best is None:
            best = metrics
            continue
        better_accuracy = metrics["accuracy"] > best["accuracy"]
        same_accuracy_better_f1 = (
            metrics["accuracy"] == best["accuracy"] and metrics["f1"] > best["f1"]
        )
        if better_accuracy or same_accuracy_better_f1:
            best = metrics

    assert best is not None
    return best


def main() -> None:
    args = parse_args()
    checkpoint = torch.load(args.checkpoint, map_location="cpu")
    saved_args = checkpoint.get("args", {})

    dataset_dir = args.dataset_dir or Path(_arg(saved_args, "dataset_dir", "./data/libero_10_v2_pin_lerobot_512_20av1"))
    camera_keys = parse_camera_keys(str(_arg(saved_args, "camera_keys", "image,wrist_image")))
    history_len = int(_arg(saved_args, "history_len", 3))
    history_stride = int(_arg(saved_args, "history_stride", 2))
    tile_size = int(_arg(saved_args, "tile_size", 112))
    image_size = int(_arg(saved_args, "image_size", 224))
    val_ratio = float(_arg(saved_args, "val_ratio", 0.1))
    seed = int(_arg(saved_args, "seed", 42))
    batch_size = int(args.batch_size or _arg(saved_args, "batch_size", 64))
    num_workers = int(args.num_workers if args.num_workers is not None else _arg(saved_args, "num_workers", 8))
    model_type = str(_arg(saved_args, "model_type", "auto"))
    model_variant = str(_arg(saved_args, "model_variant", "resnet18"))

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    meta_info = load_meta_info(dataset_dir)
    episode_lengths = load_episode_lengths(dataset_dir)
    records = load_records(dataset_dir)
    subtask_to_idx = checkpoint.get("subtask_to_idx") or build_subtask_map(records)
    num_tasks = max(int(record["task_index"]) for record in records) + 1
    state_dim = len(records[0]["state"])

    _, val_raw = split_by_episode(records, val_ratio, seed)
    val_records = val_raw if args.raw_val else balance_by_task_subtask(val_raw, seed + 1)
    summarize_records("threshold_val_raw" if args.raw_val else "threshold_val_balanced", val_records)

    normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    val_transform = transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            normalize,
        ]
    )
    val_dataset = FirstFrameDataset(
        val_records,
        dataset_dir,
        meta_info,
        camera_keys,
        episode_lengths,
        subtask_to_idx,
        val_transform,
        history_len,
        history_stride,
        tile_size,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
        drop_last=False,
        persistent_workers=num_workers > 0,
    )

    model = FirstFrameClassifier(
        model_type=model_type,
        model_variant=model_variant,
        num_tasks=num_tasks,
        num_subtasks=len(subtask_to_idx),
        state_dim=state_dim,
        pretrained=False,
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(device)
    model.eval()

    probs = []
    labels = []
    with torch.no_grad():
        for batch in tqdm(val_loader, desc="collect validation probs", dynamic_ncols=True):
            image = batch["image"].to(device, non_blocking=True)
            state = batch["state"].to(device, non_blocking=True)
            task_id = batch["task_id"].to(device, non_blocking=True)
            subtask_id = batch["subtask_id"].to(device, non_blocking=True)
            logits = model(image, state, task_id, subtask_id)
            probs.append(torch.sigmoid(logits).cpu())
            labels.append(batch["label"].cpu())

    all_probs = torch.cat(probs)
    all_labels = torch.cat(labels)
    best = find_best_threshold(all_probs, all_labels, args.threshold_steps)
    default = threshold_metrics(all_probs, all_labels, 0.5)
    result = {
        "checkpoint": str(args.checkpoint),
        "dataset_dir": str(dataset_dir),
        "split": "raw_val" if args.raw_val else "balanced_val",
        "num_samples": int(all_labels.numel()),
        "positive_count": int((all_labels == 1).sum().item()),
        "negative_count": int((all_labels == 0).sum().item()),
        "best": best,
        "threshold_0.5": default,
        "config": {
            "model_type": model_type,
            "model_variant": model_variant,
            "camera_keys": camera_keys,
            "history_len": history_len,
            "history_stride": history_stride,
            "tile_size": tile_size,
            "image_size": image_size,
            "val_ratio": val_ratio,
            "seed": seed,
            "batch_size": batch_size,
            "num_workers": num_workers,
        },
    }

    print(json.dumps(result, indent=2, ensure_ascii=False))
    output_json = args.output_json
    if output_json is None:
        output_json = args.checkpoint.parent / "best_threshold.json"
    output_json.parent.mkdir(parents=True, exist_ok=True)
    with output_json.open("w", encoding="utf-8") as f:
        json.dump(json_safe(result), f, indent=2, ensure_ascii=False)
    print(f"Saved threshold result: {output_json}")


if __name__ == "__main__":
    main()
