#!/usr/bin/env python3
"""
ResNet子任务分类器推理脚本

使用训练好的模型对observation进行子任务分类
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms

from train_resnet_subtask_classifier import ResNetClassifier, EpisodeFrameReader, _resize_keep_aspect

try:
    import av
except Exception:
    av = None

try:
    import cv2
except Exception:
    cv2 = None


def parse_args():
    parser = argparse.ArgumentParser(description="ResNet子任务分类器推理")
    
    parser.add_argument(
        "--checkpoint",
        type=Path,
        required=True,
        help="模型checkpoint路径"
    )
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        help="数据集根目录（如果需要从视频读取图像）"
    )
    parser.add_argument(
        "--image",
        type=Path,
        help="单张图像路径（如果不从数据集读取）"
    )
    parser.add_argument(
        "--episode-index",
        type=int,
        help="episode索引"
    )
    parser.add_argument(
        "--frame-index",
        type=int,
        help="帧索引"
    )
    parser.add_argument(
        "--camera-keys",
        type=str,
        default="image,wrist_image",
        help="使用的相机列表，逗号分隔"
    )
    parser.add_argument(
        "--image-size",
        type=int,
        default=224,
        help="输入图像大小"
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=5,
        help="显示top-k预测结果"
    )
    parser.add_argument(
        "--gpu-id",
        type=int,
        default=0,
        help="GPU ID"
    )
    
    return parser.parse_args()


def load_model(checkpoint_path: Path, device: torch.device):
    """加载模型"""
    print(f"加载模型: {checkpoint_path}")
    
    checkpoint = torch.load(checkpoint_path, map_location=device)
    
    # 获取模型配置
    args = checkpoint.get("args", {})
    num_classes = args.get("num_classes", 0)
    resnet_variant = args.get("resnet_variant", "resnet50")
    pretrained = args.get("pretrained", False)
    
    if num_classes == 0:
        raise ValueError("checkpoint中未找到num_classes信息")
    
    # 创建模型
    camera_keys = args.get("camera_keys", "image,wrist_image")
    if isinstance(camera_keys, str):
        camera_keys = [k.strip() for k in camera_keys.split(",") if k.strip()]
    in_channels = 3 * len(camera_keys)
    
    model = ResNetClassifier(
        num_classes=num_classes,
        resnet_variant=resnet_variant,
        pretrained=False,  # 加载checkpoint时不需要预训练权重
        in_channels=in_channels
    )
    
    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(device)
    model.eval()
    
    # 加载标签映射
    label_to_idx = checkpoint.get("label_to_idx", {})
    idx_to_label = checkpoint.get("idx_to_label", {})
    
    # 转换idx_to_label的key为int
    idx_to_label = {int(k): v for k, v in idx_to_label.items()}
    
    print(f"模型: {resnet_variant}")
    print(f"类别数: {num_classes}")
    print(f"训练epoch: {checkpoint.get('epoch', 'unknown')}")
    if "metrics" in checkpoint:
        metrics = checkpoint["metrics"]
        print(f"训练准确率: {metrics['train']['accuracy']:.2f}%")
        print(f"验证准确率: {metrics['val']['accuracy']:.2f}%")
    
    return model, label_to_idx, idx_to_label, camera_keys


def _parse_episode_index(episode_id: str) -> int:
    """从episode_id解析索引"""
    episode_id = str(episode_id).strip()
    match = re.search(r"(\d+)$", episode_id)
    if not match:
        raise ValueError(f"无法从episode_id解析索引: {episode_id}")
    return int(match.group(1))
    if "episode_index" in record:
        return int(record["episode_index"])
    episode_id = str(record.get("episode_id", "")).strip()
    match = re.search(r"(\d+)$", episode_id)
    if not match:
        raise ValueError(f"无法从记录中解析episode index: {record}")
    return int(match.group(1))


def load_images_from_video(
    episode_index: int,
    frame_index: int,
    camera_keys: list[str],
    dataset_dir: Path,
    image_size: int
):
    """从视频中读取并加载图像"""
    # 加载元数据
    meta_info_path = dataset_dir / "meta" / "info.json"
    with open(meta_info_path, "r", encoding="utf-8") as f:
        meta_info = json.load(f)
    
    # 创建帧读取器
    frame_reader = EpisodeFrameReader(dataset_dir, meta_info, camera_keys, image_size)
    
    # 读取帧
    images = []
    for cam_key in camera_keys:
        img = frame_reader.read_frame(episode_index, frame_index, cam_key)
        images.append(img)
    
    frame_reader.close()
    
    return images


def preprocess_images(images: list[Image.Image], camera_keys: list[str], image_size: int):
    """预处理图像"""
    transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    processed = []
    for img in images:
        processed.append(transform(img))
    
    # 合并多个相机的图像
    if len(processed) == 1:
        image_tensor = processed[0].unsqueeze(0)  # [1, 3, H, W]
    else:
        image_tensor = torch.cat(processed, dim=0).unsqueeze(0)  # [1, 3*C, H, W]
    
    return image_tensor


def predict(
    model: nn.Module,
    image_tensor: torch.Tensor,
    device: torch.device,
    idx_to_label: dict,
    top_k: int = 5
):
    """进行预测"""
    image_tensor = image_tensor.to(device)
    
    with torch.no_grad():
        outputs = model(image_tensor)
        probabilities = torch.nn.functional.softmax(outputs[0], dim=0)
        top_probs, top_indices = torch.topk(probabilities, min(top_k, len(probabilities)))
    
    results = []
    for prob, idx in zip(top_probs.cpu().numpy(), top_indices.cpu().numpy()):
        label = idx_to_label.get(int(idx), f"unknown_{idx}")
        results.append({
            "rank": len(results) + 1,
            "subtask": label,
            "probability": float(prob),
            "confidence": f"{prob * 100:.2f}%"
        })
    
    return results


def main():
    args = parse_args()
    
    # 设置设备
    device = torch.device(f"cuda:{args.gpu_id}" if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}")
    
    # 加载模型
    model, label_to_idx, idx_to_label, camera_keys = load_model(args.checkpoint, device)
    
    # 图像变换
    if args.image is not None:
        # 从单张图像文件加载
        print(f"\n从图像文件加载: {args.image}")
        img = Image.open(args.image).convert("RGB")
        img = img.resize((args.image_size, args.image_size), Image.BILINEAR)
        
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        
        image_tensor = transform(img).unsqueeze(0).to(device)
        print(f"图像大小: {image_tensor.shape}")
        
    elif args.dataset_dir is not None and args.episode_index is not None and args.frame_index is not None:
        # 从数据集视频中加载
        print(f"\n从数据集视频中加载:")
        print(f"  数据集目录: {args.dataset_dir}")
        print(f"  Episode索引: {args.episode_index}")
        print(f"  帧索引: {args.frame_index}")
        print(f"  使用相机: {camera_keys}")
        
        images = load_images_from_video(
            args.episode_index,
            args.frame_index,
            camera_keys,
            args.dataset_dir,
            args.image_size
        )
        
        print(f"加载了 {len(images)} 张图像，每张大小: {images[0].size}")
        
        image_tensor = preprocess_images(images, camera_keys, args.image_size)
        image_tensor = image_tensor.to(device)
        print(f"输入张量形状: {image_tensor.shape}")
        
    else:
        print("\n错误: 请指定 --image 或 (--dataset-dir --episode-index --frame-index)")
        return
    
    # 进行预测
    print(f"\n进行Top-{args.top_k}预测...")
    print("=" * 60)
    
    results = predict(model, image_tensor, device, idx_to_label, args.top_k)
    
    print("\n预测结果:")
    print("-" * 60)
    for result in results:
        print(f"{result['rank']}. {result['subtask']}")
        print(f"   置信度: {result['confidence']} (probability: {result['probability']:.4f})")
    print("-" * 60)
    
    print(f"\n最可能的子任务: {results[0]['subtask']}")
    print(f"置信度: {results[0]['confidence']}")


if __name__ == "__main__":
    main()
