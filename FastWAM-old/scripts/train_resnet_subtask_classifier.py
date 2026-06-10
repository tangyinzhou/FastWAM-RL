#!/usr/bin/env python3
"""
基于ResNet的子任务分类器训练脚本（支持多GPU分布式训练）

功能：给定当前observation（图像），对当前正在执行的子任务进行分类
数据源：
  - observation images: <dataset_dir>/videos/chunk-*/observation.images.*/episode_*.mp4
  - labels: <dataset_dir>/meta/libero10_planning.jsonl
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
import torch.multiprocessing as mp  # 仅在非torchrun模式下使用
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import Dataset, DataLoader, DistributedSampler
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torchvision import models, transforms
from tqdm import tqdm

try:
    import av
except Exception:
    av = None

try:
    import cv2
except Exception:
    cv2 = None

if av is None and cv2 is None:
    raise ImportError("至少需要一个视频后端: 安装 `av` 或 `opencv-python`")

try:
    import wandb
    HAS_WANDB = True
except Exception:
    wandb = None
    HAS_WANDB = False


def init_wandb(args, num_classes, label_to_idx, gpu_count):
    """初始化wandb"""
    if not HAS_WANDB or not args.wandb_enabled:
        return False
    
    try:
        wandb.init(
            project=args.wandb_project,
            name=args.wandb_name,
            config=vars(args),
            mode=args.wandb_mode,
            tags=[
                f"resnet_{args.resnet_variant}",
                f"cameras_{len(args.camera_keys.split(','))}",
                f"batch_{args.batch_size}",
                f"gpu_{gpu_count}"
            ]
        )
        
        # 记录额外信息
        wandb.config.update({
            "num_classes": num_classes,
            "num_subtasks": len(label_to_idx),
            "subtasks": list(label_to_idx.keys()),
            "gpu_count": gpu_count
        })
        
        return True
    except Exception as e:
        print(f"WandB初始化失败: {e}")
        return False


def parse_args():
    parser = argparse.ArgumentParser(description="训练ResNet子任务分类器")
    
    # 数据路径参数
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=Path("./data/libero_10_v2_pin_lerobot_512_20av1"),
        help="数据集根目录"
    )
    parser.add_argument(
        "--task-filter",
        type=str,
        default="",
        help="仅训练指定任务（空字符串表示训练所有任务）"
    )
    
    # 分布式训练参数
    parser.add_argument(
        "--num-gpus",
        type=int,
        default=1,
        help="使用的GPU数量"
    )
    parser.add_argument(
       ("--world-size"),
        type=int,
        default=1,
        help="分布式训练的世界大小（通常等于num_gpus）"
    )
    parser.add_argument(
        "--dist-url",
        type=str,
        default="env://",
        help="分布式训练的URL"
    )
    parser.add_argument(
        "--dist-backend",
        type=str,
        default="nccl",
        help="分布式训练后端"
    )
    
    # 模型参数
    parser.add_argument(
        "--model-type",
        type=str,
        default="vit",
        choices=["vit", "deit", "swin", "convnext", "resnet"],
        help="模型类型"
    )
    parser.add_argument(
        "--model-variant",
        type=str,
        default="vit_b_16",
        help="模型变体 (vit: vit_b_16/vit_b_32/vit_l_16/vit_l_32, deit: deit_base_patch16_224, swin: swin_v2_b/swin_v2_s, convnext: convnext_base/convnext_small, resnet: resnet50/resnet34)"
    )
    parser.add_argument(
        "--resnet-variant",
        type=str,
        default=None,
        help="ResNet变体（已废弃，请使用--model-variant）"
    )
    parser.add_argument(
        "--camera-keys",
        type=str,
        default="image,wrist_image",
        help="使用的相机列表，逗号分隔"
    )
    parser.add_argument(
        "--num-classes",
        type=int,
        default=0,
        help="子任务类别数（0表示自动检测）"
    )
    parser.add_argument(
        "--pretrained",
        action="store_true",
        help="使用ImageNet预训练权重"
    )
    
    # 训练参数
    parser.add_argument(
        "--batch-size",
        type=int,
        default=128,
        help="总的批大小（所有GPU的总和）"
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=50,
        help="训练轮数"
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=1e-4,
        help="学习率"
    )
    parser.add_argument(
        "--weight-decay",
        type=float,
        default=1e-4,
        help="权重衰减"
    )
    parser.add_argument(
        "--image-size",
        type=int,
        default=224,
        help="输入图像大小"
    )
    
    # 数据采样参数
    parser.add_argument(
        "--frame-stride",
        type=int,
        default=4,
        help="视频帧采样间隔"
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=0,
        help="最大样本数（0表示使用全部）"
    )
    parser.add_argument(
        "--val-ratio",
        type=float,
        default=0.1,
        help="验证集比例"
    )
    
    # 输出参数
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("./runs/resnet_subtask_classifier"),
        help="输出目录"
    )
    parser.add_argument(
        "--save-frequency",
        type=int,
        default=5,
        help="保存checkpoint频率（每N个epoch）"
    )
    
    # 其他
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="随机种子"
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=4,
        help="数据加载线程数（每GPU）"
    )
    parser.add_argument(
        "--pin-memory",
        action="store_true",
        default=True,
        help="使用pin_memory加速数据加载"
    )
    parser.add_argument(
        "--wandb-enabled",
        action="store_true",
        help="启用wandb日志记录"
    )
    parser.add_argument(
        "--wandb-project",
        type=str,
        default="resnet-subtask-classifier",
        help="WandB项目名称"
    )
    parser.add_argument(
        "--wandb-name",
        type=str,
        default=None,
        help="WandB运行名称（默认自动生成）"
    )
    parser.add_argument(
        "--wandb-mode",
        type=str,
        default="online",
        choices=["online", "offline", "disabled"],
        help="WandB模式"
    )
    
    return parser.parse_args()


def setup_ddp(rank, world_size, dist_url, dist_backend):
    """初始化分布式训练环境"""
    if dist.is_initialized():
        return
    
    # 从环境变量获取分布式配置（torchrun会设置这些变量）
    if dist_url == "env://":
        rank = int(os.environ.get("RANK", rank))
        world_size = int(os.environ.get("WORLD_SIZE", world_size))
        local_rank = int(os.environ.get("LOCAL_RANK", rank))
    else:
        local_rank = rank
    
    torch.cuda.set_device(local_rank)
    
    print(f"[Rank {rank}/World {world_size}] 初始化分布式训练: backend={dist_backend}")
    
    dist.init_process_group(
        backend=dist_backend,
        init_method=dist_url if dist_url != "env://" else f"env://",
        world_size=world_size,
        rank=rank
    )


def cleanup_ddp():
    """清理分布式训练环境"""
    if dist.is_initialized():
        dist.destroy_process_group()


def is_main_process():
    """判断是否为主进程"""
    if not dist.is_initialized():
        return True
    return dist.get_rank() == 0


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def _resize_keep_aspect(image_rgb: np.ndarray, max_side: int) -> np.ndarray:
    """保持长宽比的图像缩放"""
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
    """视频帧读取器"""
    
    def __init__(self, dataset_dir: Path, meta_info: dict, camera_keys: list[str], image_max_side: int):
        self.dataset_dir = Path(dataset_dir)
        self.meta_info = meta_info
        self.camera_keys = list(camera_keys)
        self.image_max_side = int(image_max_side)
        self.chunks_size = int(meta_info.get("chunks_size", 1000))
        self.video_path_tmpl = str(meta_info.get("video_path", ""))
        if self.video_path_tmpl == "":
            raise ValueError("meta/info.json缺少`video_path`")
        
        self._caps = {}
        self._av_containers = {}
        self._av_streams = {}
        
        if av is not None:
            self._decode_backend = "pyav"
        elif cv2 is not None:
            self._decode_backend = "opencv"
        else:
            raise RuntimeError("没有可用的视频解码器")
        
        if is_main_process():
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
    
    def _get_cap(self, path):
        if cv2 is None:
            raise RuntimeError("OpenCV后端不可用")
        key = str(path)
        cap = self._caps.get(key, None)
        if cap is None:
            cap = cv2.VideoCapture(key)
            if not cap.isOpened():
                raise FileNotFoundError(f"无法打开视频: {path}")
            self._caps[key] = cap
        return cap
    
    def _get_av_container(self, path):
        if av is None:
            raise RuntimeError("PyAV后端不可用")
        key = str(path)
        container = self._av_containers.get(key, None)
        stream = self._av_streams.get(key, None)
        if container is None or stream is None:
            container = av.open(key)
            if len(container.streams.video) == 0:
                raise RuntimeError(f"文件中没有视频流: {path}")
            stream = container.streams.video[0]
            self._av_containers[key] = container
            self._av_streams[key] = stream
        return container, stream
    
    def _read_frame_pyav(self, path: Path, frame_index: int):
        container, stream = self._get_av_container(path)
        # 简单的seek策略
        time_base = getattr(stream, "time_base", None)
        avg_rate = getattr(stream, "average_rate", None)
        if time_base is not None and avg_rate is not None:
            fps = float(avg_rate)
            sec = float(frame_index) / fps
            pts = int(sec / float(time_base))
            container.seek(max(0, pts), stream=stream, backward=True, any_frame=False)
        
        for frame in container.decode(stream):
            rgb = frame.to_ndarray(format="rgb24")
            return rgb
        raise RuntimeError(f"PyAV解码失败: {path}")
    
    def _read_frame_opencv(self, path: Path, frame_index: int):
        cap = self._get_cap(path)
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_index))
        ok, frame_bgr = cap.read()
        if not ok:
            raise RuntimeError(f"OpenCV解码失败: {path}")
        return cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    
    def read_frame(self, episode_index: int, frame_index: int, camera_key: str) -> Image.Image:
        video_path = self._video_abs_path(episode_index=episode_index, camera_key=camera_key)
        frame_rgb = None
        decode_errors = []
        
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
            detail = " | ".join(decode_errors) if decode_errors else "未知解码错误"
            raise RuntimeError(
                f"无法解码帧 (episode_index={episode_index}, frame_index={frame_index}, cam={camera_key}) "
                f"from {video_path}; 详情: {detail}"
            )
        
        frame_rgb = _resize_keep_aspect(frame_rgb, max_side=int(self.image_max_side))
        return Image.fromarray(frame_rgb, mode="RGB")
    
    def close(self):
        for cap in self._caps.values():
            cap.release()
        for container in self._av_containers.values():
            container.close()


class SubtaskDataset(Dataset):
    """子任务分类数据集（每个worker独立创建视频读取器）"""
    
    def __init__(
        self,
        records: list[dict],
        dataset_dir: Path,
        meta_info: dict,
        camera_keys: list[str],
        label_to_idx: dict,
        transform: transforms.Compose,
        image_size: int
    ):
        self.records = records
        self.dataset_dir = dataset_dir
        self.meta_info = meta_info
        self.camera_keys = camera_keys
        self.label_to_idx = label_to_idx
        self.transform = transform
        self.image_size = image_size
        self._frame_reader = None  # 延迟初始化，每个worker独立创建
    
    @property
    def frame_reader(self):
        """延迟初始化视频读取器，确保每个worker有独立的实例"""
        if self._frame_reader is None:
            self._frame_reader = EpisodeFrameReader(
                self.dataset_dir, 
                self.meta_info, 
                self.camera_keys, 
                self.image_size
            )
        return self._frame_reader
    
    def __len__(self):
        return len(self.records)
    
    def _parse_episode_index(self, record: dict) -> int:
        if "episode_index" in record:
            return int(record["episode_index"])
        episode_id = str(record.get("episode_id", "")).strip()
        match = re.search(r"(\d+)$", episode_id)
        if not match:
            raise ValueError(f"无法从记录中解析episode index: {record}")
        return int(match.group(1))
    
    def __getitem__(self, idx):
        record = self.records[idx]
        
        # 读取所有相机的图像
        episode_index = self._parse_episode_index(record)
        frame_index = int(record["frame_index"])
        
        images_pil = []
        for cam_key in self.camera_keys:
            img = self.frame_reader.read_frame(episode_index, frame_index, cam_key)
            images_pil.append(img)
        
        # 合并多个相机的图像（空间拼接方式）
        if len(images_pil) == 1:
            # 单相机：直接处理
            img_transformed = self.transform(images_pil[0])
        else:
            # 多相机：先空间拼接，然后统一处理
            # 将多张图片在宽维度上拼接：[H, W1+W2, C]
            import torch.nn.functional as F
            
            # 先将PIL图像转换为tensor（不归一化）
            to_tensor = transforms.ToTensor()
            imgs_tensor = [to_tensor(img) for img in images_pil]  # 每个是 [C, H, W]
            
            # 检查尺寸
            h, w = imgs_tensor[0].shape[1], imgs_tensor[0].shape[2]
            for img_t in imgs_tensor:
                assert img_t.shape[1:] == (h, w), f"所有图像尺寸必须相同，但得到 {img_t.shape[1:]} vs ({h}, {w})"
            
            # 在宽度维度上拼接：[C, H, W*N]
            concatenated = torch.cat(imgs_tensor, dim=2)  # [C, H, W*N]
            
            # 调整大小到目标尺寸
            # 由于拼接后宽度变为N倍，我们需要相应缩放
            concat_pil = transforms.ToPILImage()(concatenated)
            
            # 现在应用变换（包含resize和归一化）
            img_transformed = self.transform(concat_pil)
        
        # 获取标签
        subtask = str(record["current_subtask"])
        label = self.label_to_idx[subtask]
        
        return {
            "image": img_transformed,
            "label": torch.tensor(label, dtype=torch.long),
            "subtask_text": subtask,
            "task": str(record.get("task", ""))
        }
    
    def __del__(self):
        """析构函数，关闭视频读取器"""
        if self._frame_reader is not None:
            try:
                self._frame_reader.close()
            except Exception:
                pass


def load_planning_records(
    jsonl_path: Path,
    frame_stride: int,
    max_samples: int,
    task_filter: str = ""
) -> list[dict]:
    """从planning.jsonl加载记录并筛选任务"""
    if not jsonl_path.exists():
        raise FileNotFoundError(f"规划文件未找到: {jsonl_path}")
    
    rows = []
    with jsonl_path.open("r", encoding="utf-8") as f:
        for line_idx, line in enumerate(f, start=1):
            line = line.strip()
            if line == "":
                continue
            record = json.loads(line)
            
            # 筛选任务
            if task_filter and str(record.get("task", "")) != task_filter:
                continue
            
            # 检查必需字段
            required = ["task", "current_subtask", "frame_index", "episode_id"]
            missing = [k for k in required if k not in record]
            if missing:
                raise KeyError(f"第{line_idx}行缺少字段: {missing}")
            
            # 按帧间隔采样
            if int(record["frame_index"]) % max(1, int(frame_stride)) != 0:
                continue
            
            rows.append(record)
            if max_samples > 0 and len(rows) >= max_samples:
                break
    
    if not rows:
        raise RuntimeError("没有加载记录。请检查frame_stride/max_samples/task_filter。")
    
    return rows


def build_label_map(records: list[dict]) -> dict:
    """构建子任务标签映射"""
    subtasks = sorted(set(str(r["current_subtask"]) for r in records))
    label_to_idx = {subtask: idx for idx, subtask in enumerate(subtasks)}
    idx_to_label = {idx: subtask for subtask, idx in label_to_idx.items()}
    if is_main_process():
        print(f"发现{len(subtasks)}个唯一的子任务类别:")
        for idx, subtask in enumerate(subtasks):
            print(f"  {idx}: {subtask}")
    return label_to_idx, idx_to_label


def train_val_split(
    records: list[dict],
    val_ratio: float,
    seed: int
) -> tuple[list[dict], list[dict]]:
    """按一定比例划分训练集和验证集"""
    if not (0.0 <= float(val_ratio) <= 1.0):
        raise ValueError(f"val_ratio必须在[0,1]范围内，得到{val_ratio}")
    
    random.Random(seed).shuffle(records)
    val_size = int(len(records) * val_ratio)
    train_records = records[val_size:]
    val_records = records[:val_size]
    
    if is_main_process():
        print(f"数据集划分: 训练集={len(train_records)} 验证集={len(val_records)} (val_ratio={val_ratio})")
    
    return train_records, val_records


class ImageClassifier(nn.Module):
    """支持的模型类型：ViT, DeiT, Swin, ConvNeXt, ResNet"""
    
    def __init__(self, num_classes: int, model_type: str = "vit", model_variant: str = "vit_b_16", pretrained: bool = False, in_channels: int = 3):
        super().__init__()
        
        self.model_type = model_type
        self.in_channels = in_channels
        
        # 根据模型类型创建backbone
        if model_type == "vit":
            self.backbone = self._create_vit(model_variant, num_classes, pretrained, in_channels)
        elif model_type == "deit":
            self.backbone = self._create_deit(model_variant, num_classes, pretrained, in_channels)
        elif model_type == "swin":
            self.backbone = self._create_swin(model_variant, num_classes, pretrained, in_channels)
        elif model_type == "convnext":
            self.backbone = self._create_convnext(model_variant, num_classes, pretrained, in_channels)
        elif model_type == "resnet":
            self.backbone = self._create_resnet(model_variant, num_classes, pretrained, in_channels)
        else:
            raise ValueError(f"不支持的模型类型: {model_type}")
    
    def _create_vit(self, variant: str, num_classes: int, pretrained: bool, in_channels: int):
        """创建ViT模型"""
        variant_map = {
            "vit_b_16": models.vit_b_16,
            "vit_b_32": models.vit_b_32,
            "vit_l_16": models.vit_l_16,
            "vit_l_32": models.vit_l_32,
            "vit_h_14": models.vit_h_14,
        }
        
        if variant not in variant_map:
            raise ValueError(f"不支持的ViT变体: {variant}，可选: {list(variant_map.keys())}")
        
        model_fn = variant_map[variant]
        weights = "DEFAULT" if pretrained else None
        model = model_fn(weights=weights)
        
        # 替换分类头
        if hasattr(model, 'heads'):
            num_features = model.heads.head.in_features
            model.heads.head = nn.Linear(num_features, num_classes)
        else:
            num_features = model.head.in_features
            model.head = nn.Linear(num_features, num_classes)
        
        #ViT不支持多通道输入，需要使用投影层
        if in_channels != 3:
            self.input_projection = nn.Conv2d(in_channels, 3, kernel_size=1)
        else:
            self.input_projection = nn.Identity()
        
        return model
    
    def _create_deit(self, variant: str, num_classes: int, pretrained: bool, in_channels: int):
        """创建DeiT模型（数据高效的ViT）"""
        variant_map = {
            "deit_base_patch16_224": models.deit_base_patch16_224,
            "deit_small_patch16_224": models.deit_small_patch16_224,
            "deit_tiny_patch16_224": models.deit_tiny_patch16_224,
        }
        
        if variant not in variant_map:
            raise ValueError(f"不支持的DeiT变体: {variant}，可选: {list(variant_map.keys())}")
        
        model_fn = variant_map[variant]
        weights = "DEFAULT" if pretrained else None
        model = model_fn(weights=weights)
        
        # 替换分类头
        num_features = model.head.in_features
        model.head = nn.Linear(num_features, num_classes)
        
        if in_channels != 3:
            self.input_projection = nn.Conv2d(in_channels, 3, kernel_size=1)
        else:
            self.input_projection = nn.Identity()
        
        return model
    
    def _create_swin(self, variant: str, num_classes: int, pretrained: bool, in_channels: int):
        """创建Swin Transformer"""
        # 动态检查可用的Swin模型
        variant_map = {}
        if hasattr(models, 'swin_v2_t'):
            variant_map["swin_v2_t"] = models.swin_v2_t
        if hasattr(models, 'swin_v2_s'):
            variant_map["swin_v2_s"] = models.swin_v2_s
        if hasattr(models, 'swin_v2_b'):
            variant_map["swin_v2_b"] = models.swin_v2_b
        if hasattr(models, 'swin_v2_l'):
            variant_map["swin_v2_l"] = models.swin_v2_l
        
        if variant not in variant_map:
            available = list(variant_map.keys())
            raise ValueError(f"不支持的Swin变体: {variant}，可选: {available}")
        
        model_fn = variant_map[variant]
        weights = "DEFAULT" if pretrained else None
        model = model_fn(weights=weights)
        
        # 替换分类头
        num_features = model.head.in_features
        model.head = nn.Linear(num_features, num_classes)
        
        if in_channels != 3:
            # Swin的patch embedding需要修改
            original_conv = model.features[0][0]
            model.features[0][0] = nn.Conv2d(
                in_channels, 
                original_conv.out_channels,
                kernel_size=original_conv.kernel_size,
                stride=original_conv.stride,
                padding=original_conv.padding,
                bias=False
            )
            # 复制权重（如果是3的倍数）
            if in_channels % 3 == 0 and pretrained:
                with torch.no_grad():
                    for i in range(in_channels // 3):
                        model.features[0][0].weight[:, i*3:(i+1)*3, :, :] = original_conv.weight
            self.input_projection = nn.Identity()
        else:
            self.input_projection = nn.Identity()
        
        return model
    
    def _create_convnext(self, variant: str, num_classes: int, pretrained: bool, in_channels: int):
        """创建ConvNeXt"""
        variant_map = {
            "convnext_tiny": models.convnext_tiny,
            "convnext_small": models.convnext_small,
            "convnext_base": models.convnext_base,
            "convnext_large": models.convnext_large,
        }
        
        if variant not in variant_map:
            raise ValueError(f"不支持的ConvNeXt变体: {variant}，可选: {list(variant_map.keys())}")
        
        model_fn = variant_map[variant]
        weights = "DEFAULT" if pretrained else None
        model = model_fn(weights=weights)
        
        # 替换分类头
        num_features = model.classifier[2].in_features
        model.classifier[2] = nn.Linear(num_features, num_classes)
        
        # 修改第一层以适应多相机输入
        if in_channels != 3:
            original_conv = model.features[0][0]
            model.features[0][0] = nn.Conv2d(
                in_channels, 
                original_conv.out_channels,
                kernel_size=original_conv.kernel_size,
                stride=original_conv.stride,
                padding=original_conv.padding,
                bias=False
            )
            if in_channels % 3 == 0 and pretrained:
                with torch.no_grad():
                    for i in range(in_channels // 3):
                        model.features[0][0].weight[:, i*3:(i+1)*3, :, :] = original_conv.weight
            self.input_projection = nn.Identity()
        else:
            self.input_projection = nn.Identity()
        
        return model
    
    def _create_resnet(self, variant: str, num_classes: int, pretrained: bool, in_channels: int):
        """创建ResNet（保持向后兼容）"""
        resnet_fn = getattr(models, variant, None)
        if resnet_fn is None:
            raise ValueError(f"不支持的ResNet变体: {variant}")
        
        if pretrained:
            model = resnet_fn(weights="DEFAULT")
            # 修改第一层卷积以适应多相机输入
            original_conv1 = model.conv1
            model.conv1 = nn.Conv2d(
                in_channels, 
                original_conv1.out_channels, 
                kernel_size=original_conv1.kernel_size,
                stride=original_conv1.stride,
                padding=original_conv1.padding,
                bias=False
            )
            if in_channels % 3 == 0 and pretrained:
                with torch.no_grad():
                    for i in range(in_channels // 3):
                        model.conv1.weight[:, i*3:(i+1)*3, :, :] = original_conv1.weight
        else:
            model = resnet_fn(weights=None)
            model.conv1 = nn.Conv2d(
                in_channels, 64, kernel_size=7, stride=2, padding=3, bias=False
            )
        
        # 替换分类头
        num_features = model.fc.in_features
        model.fc = nn.Linear(num_features, num_classes)
        
        self.input_projection = nn.Identity()
        return model
    
    def forward(self, x):
        # 对ViT/DeiT应用input projection
        x = self.input_projection(x)
        return self.backbone(x)


def train_one_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    epoch: int,
    log_freq: int = 100
) -> dict:
    """训练一个epoch"""
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0
    
    if is_main_process():
        pbar = tqdm(dataloader, desc=f"Epoch {epoch} [训练]")
    else:
        pbar = dataloader
    
    for batch_idx, batch in enumerate(pbar):
        images = batch["image"].to(device, non_blocking=True)
        labels = batch["label"].to(device, non_blocking=True)
        
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        
        # 计算指标
        total_loss += loss.item()
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()
        
        if is_main_process():
            pbar.set_postfix({
                "loss": f"{loss.item():.4f}",
                "acc": f"{100.*correct/total:.2f}%"
            })
            
            # 记录到wandb（前N个batch）
            if HAS_WANDB and wandb.run is not None and batch_idx < log_freq:
                wandb.log({
                    "train/batch_loss": loss.item(),
                    "train/batch_accuracy": 100. * correct / total,
                    "train/step": epoch * len(dataloader) + batch_idx
                })
            
            # 记录每100个batch
            if HAS_WANDB and wandb.run is not None and batch_idx > 0 and batch_idx % log_freq == 0:
                wandb.log({
                    "train/loss_interval": total_loss / (batch_idx + 1),
                    "train/accuracy_interval": 100. * correct / total,
                    "epoch": epoch,
                    "batch": batch_idx
                })
            pbar.set_postfix({
                "loss": f"{loss.item():.4f}",
                "acc": f"{100.*correct/total:.2f}%"
            })
    
    # 在分布式训练中，聚合所有进程的指标
    if dist.is_initialized():
        total_loss_tensor = torch.tensor(total_loss).cuda()
        correct_tensor = torch.tensor(correct).cuda()
        total_tensor = torch.tensor(total).cuda()
        
        dist.all_reduce(total_loss_tensor, op=dist.ReduceOp.SUM)
        dist.all_reduce(correct_tensor, op=dist.ReduceOp.SUM)
        dist.all_reduce(total_tensor, op=dist.ReduceOp.SUM)
        
        world_size = dist.get_world_size()
        total_loss = total_loss_tensor.item() / (len(dataloader) * world_size)
        correct = correct_tensor.item()
        total = total_tensor.item()
    
    avg_loss = total_loss / len(dataloader) if len(dataloader) > 0 else 0.0
    accuracy = 100. * correct / total if total > 0 else 0.0
    
    return {"loss": avg_loss, "accuracy": accuracy}


def evaluate(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    idx_to_label: dict
) -> dict:
    """评估模型"""
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    
    # 按类别统计准确率
    class_correct = {}
    class_total = {}
    
    if is_main_process():
        pbar = tqdm(dataloader, desc="[验证]")
    else:
        pbar = dataloader
    
    with torch.no_grad():
        for batch in pbar:
            images = batch["image"].to(device, non_blocking=True)
            labels = batch["label"].to(device, non_blocking=True)
            
            outputs = model(images)
            loss = criterion(outputs, labels)
            
            total_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
            
            # 收集所有进程的统计信息（仅在主进程）
            if is_main_process():
                labels_np = labels.cpu().numpy()
                predicted_np = predicted.cpu().numpy()
                for i in range(labels.size(0)):
                    label = labels_np[i]
                    if label not in class_total:
                        class_total[label] = 0
                        class_correct[label] = 0
                    class_total[label] += 1
                    if predicted_np[i] == label:
                        class_correct[label] += 1
            
            if is_main_process():
                pbar.set_postfix({
                    "loss": f"{loss.item():.4f}",
                    "acc": f"{100.*correct/total:.2f}%"
                })
    
    # 在分布式训练中，聚合所有进程的指标
    if dist.is_initialized():
        total_loss_tensor = torch.tensor(total_loss).cuda()
        correct_tensor = torch.tensor(correct).cuda()
        total_tensor = torch.tensor(total).cuda()
        
        dist.all_reduce(total_loss_tensor, op=dist.ReduceOp.SUM)
        dist.all_reduce(correct_tensor, op=dist.ReduceOp.SUM)
        dist.all_reduce(total_tensor, op=dist.ReduceOp.SUM)
        
        world_size = dist.get_world_size()
        total_loss = total_loss_tensor.item() / (len(dataloader) * world_size)
        correct = correct_tensor.item()
        total = total_tensor.item()
    
    avg_loss = total_loss / len(dataloader) if len(dataloader) > 0 else 0.0
    accuracy = 100. * correct / total if total > 0 else 0.0
    
    # 打印每类准确率（仅在主进程）
    if is_main_process():
        print("\n各类别准确率:")
        for label in sorted(class_total.keys()):
            if label in idx_to_label:
                subtask = idx_to_label[label]
                acc = 100. * class_correct[label] / class_total[label] if class_total[label] > 0 else 0
                print(f"  [{label}] {subtask}: {acc:.2f}% ({class_correct[label]}/{class_total[label]})")
    
    return {"loss": avg_loss, "accuracy": accuracy}


def save_checkpoint(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    epoch: int,
    metrics: dict,
    output_dir: Path,
    label_to_idx: dict,
    idx_to_label: dict,
    args,
    is_best: bool = False
):
    """保存checkpoint（仅在主进程执行）"""
    if not is_main_process():
        return
    
    # 如果是DDP模型，需要获取原始模型
    if isinstance(model, DDP):
        model_state = model.module.state_dict()
    else:
        model_state = model.state_dict()
    
    checkpoint = {
        "epoch": epoch,
        "model_state_dict": model_state,
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict() if scheduler else None,
        "metrics": metrics,
        "label_to_idx": label_to_idx,
        "idx_to_label": idx_to_label,
        "args": vars(args)
    }
    
    # 保存常规checkpoint
    checkpoint_path = output_dir / f"checkpoint_epoch_{epoch:03d}.pt"
    torch.save(checkpoint, checkpoint_path)
    print(f"已保存checkpoint: {checkpoint_path}")
    
    # 保存最佳模型
    if is_best:
        best_path = output_dir / "best_model.pt"
        torch.save(checkpoint, best_path)
        print(f"已保存最佳模型: {best_path}")
    
    # 保存标签映射
    label_map_path = output_dir / "label_map.json"
    with open(label_map_path, "w", encoding="utf-8") as f:
        json.dump({
            "label_to_idx": label_to_idx,
            "idx_to_label": {str(k): v for k, v in idx_to_label.items()}
        }, f, indent=2, ensure_ascii=False)


def train_worker(rank, args):
    """单个GPU的训练工作函数"""
    # 初始化分布式环境
    if args.num_gpus > 1:
        setup_ddp(rank, args.num_gpus, args.dist_url, args.dist_backend)
    
    # 从环境变量获取local_rank（torchrun设置）
    if dist.is_initialized():
        local_rank = int(os.environ.get("LOCAL_RANK", rank))
        device = torch.device(f"cuda:{local_rank}")
    else:
        device = torch.device(f"cuda:{rank}")
    world_size = args.num_gpus if args.num_gpus > 1 else 1
    
    if is_main_process():
        print(f"使用设备: {device}, World size: {world_size}, Rank: {rank}")
    
    # 创建输出目录（仅主进程）
    if is_main_process():
        args.output_dir.mkdir(parents=True, exist_ok=True)
    
    # 1. 加载元数据
    meta_info_path = args.dataset_dir / "meta" / "info.json"
    if not meta_info_path.exists():
        raise FileNotFoundError(f"元数据文件未找到: {meta_info_path}")
    with open(meta_info_path, "r", encoding="utf-8") as f:
        meta_info = json.load(f)
    
    # 2. 解析相机keys
    camera_keys = [k.strip() for k in args.camera_keys.split(",") if k.strip()]
    if not camera_keys:
        raise ValueError("未指定相机keys")
    
    if is_main_process():
        print(f"使用相机: {camera_keys}")
    
    # 3. 加载planning记录
    planning_path = args.dataset_dir / "meta" / "libero10_planning.jsonl"
    records = load_planning_records(
        planning_path,
        frame_stride=args.frame_stride,
        max_samples=args.max_samples,
        task_filter=args.task_filter
    )
    
    if is_main_process():
        print(f"加载了{len(records)}条记录")
    
    # 4. 构建标签映射
    label_to_idx, idx_to_label = build_label_map(records)
    num_classes = len(label_to_idx)
    
    if args.num_classes > 0 and args.num_classes != num_classes:
        if is_main_process():
            print(f"警告: 指定的num_classes={args.num_classes}与检测到的{num_classes}不一致，使用检测值")
    args.num_classes = num_classes
    
    # 5. 划分训练集和验证集
    train_records, val_records = train_val_split(records, args.val_ratio, args.seed)
    
    # 6. 创建数据变换
    train_transform = transforms.Compose([
        transforms.Resize((args.image_size, args.image_size)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    val_transform = transforms.Compose([
        transforms.Resize((args.image_size, args.image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    # 7. 创建数据集（每个worker将独立创建视频读取器避免冲突）
    train_dataset = SubtaskDataset(
        train_records, 
        args.dataset_dir, 
        meta_info, 
        camera_keys, 
        label_to_idx, 
        train_transform,
        args.image_size
    )
    val_dataset = SubtaskDataset(
        val_records, 
        args.dataset_dir, 
        meta_info, 
        camera_keys, 
        label_to_idx, 
        val_transform,
        args.image_size
    )
    
    # 9. 创建数据加载器（支持分布式）
    batch_size_per_gpu = args.batch_size // world_size
    
    train_sampler = None
    val_sampler = None
    
    if args.num_gpus > 1:
        train_sampler = DistributedSampler(train_dataset, num_replicas=world_size, rank=rank, shuffle=True)
        val_sampler = DistributedSampler(val_dataset, num_replicas=world_size, rank=rank, shuffle=False)
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size_per_gpu,
        shuffle=(train_sampler is None),
        sampler=train_sampler,
        num_workers=args.num_workers,
        pin_memory=args.pin_memory,
        drop_last=True
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size_per_gpu,
        shuffle=False,
        sampler=val_sampler,
        num_workers=args.num_workers,
        pin_memory=args.pin_memory,
        drop_last=False
    )
    
    if is_main_process():
        print(f"批次大小: 每GPU={batch_size_per_gpu}, 总计={args.batch_size}")
    
    # 10. 创建模型
    # 现在采用空间拼接方式，输入始终是3通道（只是宽度增加）
    # 所以不需要修改模型的输入通道数
    in_channels = 3  # 始终使用3通道（RGB），只是图像会更宽
    
    # 处理deprecated参数
    model_variant = args.model_variant
    if args.resnet_variant is not None:
        if args.model_type == "resnet":
            model_variant = args.resnet_variant
        else:
            print(f"警告: --resnet-{variant}已废弃，使用--model-variant {model_variant}")
    
    # 由于使用空间拼接，不需要特殊的in_channels处理
    # ImageClassifier会自动处理in_channels=3的情况
    
    model = ImageClassifier(
        num_classes=args.num_classes,
        model_type=args.model_type,
        model_variant=model_variant,
        pretrained=args.pretrained,
        in_channels=in_channels  # 固定为3，因为是空间拼接
    )
    model = model.to(device)
    
    # 打印图像拼接信息
    num_cameras = len(camera_keys)
    if is_main_process():
        print(f"图像拼接方式: 空间拼接（宽度方向）")
        print(f"相机数量: {num_cameras}")
        print(f"输入形状: [{args.batch_size}, 3, {args.image_size}, {args.image_size * num_cameras}]")
        print(f"模型: {args.model_type} ({model_variant}), 类别数: {args.num_classes}")
    
    # 11. 优化器和损失函数
    criterion = nn.CrossEntropyLoss()
    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)
    
    # 11. 优化器和损失函数
    criterion = nn.CrossEntropyLoss()
    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)
    
    # 12. 初始化wandb（仅主进程）
    wandb_initialized = False
    if is_main_process() and args.wandb_enabled:
        wandb_initialized = init_wandb(args, args.num_classes, label_to_idx, world_size)
    
    # 13. 训练循环
    best_val_acc = 0.0
    
    if is_main_process():
        print(f"\n开始训练，共{args.epochs}个epoch")
        print("=" * 60)
    
    for epoch in range(1, args.epochs + 1):
        # 设置epoch（用于分布式采样器的shuffle）
        if train_sampler is not None:
            train_sampler.set_epoch(epoch)
        
        if is_main_process():
            print(f"\nEpoch {epoch}/{args.epochs}")
            print("-" * 60)
        
        # 同步所有进程
        if dist.is_initialized():
            dist.barrier()
        
        # 训练
        train_metrics = train_one_epoch(
            model, train_loader, criterion, optimizer, device, epoch, 
            log_freq=max(1, len(train_loader) // 10)  # 每10%的batch记录一次
        )
        
        # 验证
        val_metrics = evaluate(model, val_loader, criterion, device, idx_to_label)
        
        # 更新学习率
        scheduler.step()
        current_lr = optimizer.param_groups[0]["lr"]
        
        # 记录到wandb（仅主进程）
        if is_main_process() and wandb_initialized:
            wandb.log({
                "train/epoch_loss": train_metrics['loss'],
                "train/epoch_accuracy": train_metrics['accuracy'],
                "val/epoch_loss": val_metrics['loss'],
                "val/epoch_accuracy": val_metrics['accuracy'],
                "learning_rate": current_lr,
                "epoch": epoch
            })
        
        # 打印总结（仅主进程）
        if is_main_process():
            print(f"\nEpoch {epoch} 总结:")
            print(f"  训练 - Loss: {train_metrics['loss']:.4f}, Acc: {train_metrics['accuracy']:.2f}%")
            print(f"  验证 - Loss: {val_metrics['loss']:.4f}, Acc: {val_metrics['accuracy']:.2f}%")
            print(f"  学习率: {current_lr:.2e}")
            
            # 保存checkpoint
            is_best = val_metrics['accuracy'] > best_val_acc
            if is_best:
                best_val_acc = val_metrics['accuracy']
                print(f"  *** 新的最佳验证准确率: {best_val_acc:.2f}% ***")
                
                # 记录到wandb
                if wandb_initialized:
                    wandb.run.summary["best_val_accuracy"] = best_val_acc
                    wandb.run.summary["best_epoch"] = epoch
            
            if epoch % args.save_frequency == 0 or is_best:
                save_checkpoint(
                    model, optimizer, scheduler, epoch,
                    {"train": train_metrics, "val": val_metrics},
                    args.output_dir, label_to_idx, idx_to_label, args, is_best
                )
    
    # 关闭wandb（仅主进程）
    if is_main_process() and wandb_initialized:
        wandb.finish()
    
    if is_main_process():
        print("\n训练完成！")
        print(f"最佳验证准确率: {best_val_acc:.2f}%")
        print(f"模型保存在: {args.output_dir}")
    
    # 清理分布式环境
    if dist.is_initialized():
        cleanup_ddp()


def main():
    args = parse_args()
    
    # 设置随机种子
    seed_everything(args.seed)
    
    # 检测是否使用torchrun（通过环境变量）
    use_torchrun = "RANK" in os.environ and "WORLD_SIZE" in os.environ
    
    if use_torchrun:
        # 使用torchrun启动（从环境变量获取配置）
        rank = int(os.environ.get("RANK", 0))
        num_gpus = int(os.environ.get("WORLD_SIZE", 1))
        
        # 更新args
        if args.num_gpus != 1:  # 保持默认值，使用torchrun的配置
            args.num_gpus = max(args.num_gpus, num_gpus)
        
        if rank == 0:
            print(f"使用torchrun启动分布式训练: {num_gpus} GPUs")
        
        train_worker(rank=rank, args=args)
    else:
        # 根据GPU数量决定训练方式
        if args.num_gpus > 1:
            # 多GPU分布式训练（使用mp.spawn）
            if is_main_process():
                print(f"启动{args.num_gpus}卡分布式训练（mp.spawn）")
            
            # 使用mp.spawn启动多进程
            mp.spawn(train_worker, args=(args,), nprocs=args.num_gpus, join=True)
        else:
            # 单GPU训练
            train_worker(rank=0, args=args)


if __name__ == "__main__":
    main()
