import hashlib
import os
from typing import Optional
import time
import numpy as np
import traceback
import torch
import torchvision.transforms.functional as transforms_F
from contextlib import contextmanager

from omegaconf import DictConfig, OmegaConf

from hydra.utils import instantiate
from .base_lerobot_dataset import BaseLerobotDataset
from .utils.normalizer import save_dataset_stats_to_json, load_dataset_stats_from_json
from ..dataset_utils import ResizeSmallestSideAspectPreserving, CenterCrop, Normalize
from fastwam.utils.logging_config import get_logger
from fastwam.utils import misc, pytorch_utils
from .prompt_utils import (
    DEFAULT_PROMPT_TEMPLATE,
    format_instruction_prompt,
)
logger = get_logger(__name__)


DEFAULT_PROMPT = DEFAULT_PROMPT_TEMPLATE


def _is_main_process() -> bool:
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        return torch.distributed.get_rank() == 0
    return True

class RobotVideoDataset(torch.utils.data.Dataset):
    def __init__(
        self,
        dataset_dirs,
        shape_meta,
        num_frames=33,
        video_size=[384, 640],
        camera_key=None,
        processor=None,
        text_embedding_cache_dir=None,
        context_len=128,
        pretrained_norm_stats=None,
        val_set_proportion=0.05,
        is_training_set=False,
        global_sample_stride=1,
        action_video_freq_ratio: int = 1,
        skip_padding_as_possible: bool = False,
        max_padding_retry: int = 3,
        concat_multi_camera: str = "horizontal", # "horizontal", "vertical", "robotwin", or None
        override_instruction: Optional[str] = None, # whether to hardcode a specific instruction for all samples, for debugging
        max_error_retry: int = 20,
        auto_blacklist_bad_samples: bool = True,
        max_bad_sample_blacklist_size: int = 100000,
        exclude_episode_indices: Optional[list[int]] = None,
        use_annotation_heads: bool = False,
        use_reasoning_heads: bool = False,
        text_reasoning_source_key: str = "annotation.is_subtask_first_frame",
        video_reasoning_source_key: str = "annotation.is_fine",
        prompt_template: str = DEFAULT_PROMPT_TEMPLATE,
        prompt_subtask_key: str = "annotation.current_subtask",
        prompt_require_subtask: bool = False,
        video_backend: Optional[str] = None,
    ):
        self.lerobot_dataset = BaseLerobotDataset(
            dataset_dirs=dataset_dirs,
            shape_meta=OmegaConf.to_container(shape_meta, resolve=True),
            obs_size=num_frames,
            action_size=num_frames - 1,
            val_set_proportion=val_set_proportion,
            is_training_set=is_training_set,
            global_sample_stride=global_sample_stride,
            video_backend=video_backend,
            exclude_episode_indices=exclude_episode_indices,
        )
    
        self.num_frames = num_frames
        self.action_video_freq_ratio = action_video_freq_ratio
        
        assert (num_frames - 1) % self.action_video_freq_ratio == 0, \
            f"num_frames-1 must be divisible by action_video_freq_ratio, got {num_frames - 1} and {self.action_video_freq_ratio}"
        assert ((num_frames - 1) // self.action_video_freq_ratio) % 4 == 0, \
            f"video frames must be divisible by 4 for tokenization, got {(num_frames - 1) // self.action_video_freq_ratio}"
        self.video_sample_indices = list(range(0, num_frames, self.action_video_freq_ratio))

        self.camera_key = camera_key
        self.lerobot_dataset._set_return_images(True)

        self.video_size = video_size
        self.text_embedding_cache_dir = text_embedding_cache_dir
        self.context_len = context_len
        self.skip_padding_as_possible = skip_padding_as_possible
        self.max_padding_retry = max_padding_retry
        self.concat_multi_camera = concat_multi_camera
        self.override_instruction = override_instruction
        self.max_error_retry = max(1, int(max_error_retry))
        self.auto_blacklist_bad_samples = bool(auto_blacklist_bad_samples)
        self.max_bad_sample_blacklist_size = max(0, int(max_bad_sample_blacklist_size))
        self._bad_sample_indices: set[int] = set()
        self.use_annotation_heads = bool(use_annotation_heads)
        self.use_reasoning_heads = bool(use_reasoning_heads)
        self.text_reasoning_source_key = str(text_reasoning_source_key)
        self.video_reasoning_source_key = str(video_reasoning_source_key)
        self.prompt_template = str(prompt_template)
        self.prompt_subtask_key = str(prompt_subtask_key)
        self.prompt_require_subtask = bool(prompt_require_subtask)

        self.resize_transform = ResizeSmallestSideAspectPreserving(
            args={"img_w": self.video_size[1], "img_h": self.video_size[0]},
        )
        self.crop_transform = CenterCrop(
            args={"img_w": self.video_size[1], "img_h": self.video_size[0]},
        )
        self.normalize_transform = Normalize(
            args={"mean": 0.5, "std": 0.5},
        )
        if processor is not None:
            if isinstance(processor, DictConfig):
                processor = instantiate(processor)
            if not pretrained_norm_stats:
                if not is_training_set:
                    raise ValueError("pretrained_norm_stats must be provided for validation/test sets since we don't want to calculate stats on them.")
                if _is_main_process():
                    logger.info("Calculating dataset stats for normalization...")
                    dataset_stats = self.lerobot_dataset.get_dataset_stats(processor)
                    work_dir = misc.get_work_dir()
                    save_dataset_stats_to_json(dataset_stats, os.path.join(work_dir, "dataset_stats.json"))
                else:
                    dataset_stats = None
                if torch.distributed.is_available() and torch.distributed.is_initialized():
                    obj_list = [dataset_stats]
                    torch.distributed.broadcast_object_list(obj_list, src=0)
                    dataset_stats = obj_list[0]
            else:
                dataset_stats = load_dataset_stats_from_json(pretrained_norm_stats)
                logger.info(f"Using dataset stats: {pretrained_norm_stats}")
                if _is_main_process():
                    work_dir = misc.get_work_dir()
                    save_dataset_stats_to_json(dataset_stats, os.path.join(work_dir, "dataset_stats.json"))

            processor.set_normalizer_from_stats(dataset_stats)
            self.lerobot_dataset.set_processor(processor)
        
    def __len__(self):
        return len(self.lerobot_dataset)

    @staticmethod
    def _extract_annotation_binary_label(sample: dict, key: str) -> torch.Tensor:
        if key in sample:
            value = sample[key]
        elif "annotation" in sample and isinstance(sample["annotation"], dict) and key in sample["annotation"]:
            value = sample["annotation"][key]
        elif "annotation" in sample and isinstance(sample["annotation"], dict):
            short_key = key.split(".", 1)[-1]
            if short_key in sample["annotation"]:
                value = sample["annotation"][short_key]
            else:
                raise KeyError(
                    f"Missing annotation label `{key}` in sample. "
                    "Expected `data/libero_v2` to include this field."
                )
        else:
            raise KeyError(
                f"Missing annotation label `{key}` in sample. "
                "Expected `data/libero_v2` to include this field."
            )
        label = torch.as_tensor(value).reshape(-1)
        if label.numel() < 1:
            raise ValueError(f"Annotation label `{key}` is empty.")
        return label[0].to(dtype=torch.float32)

    def _get(self, idx):
        sample_idx = idx
        sample = None
        for attempt in range(self.max_padding_retry + 1):
            sample = self.lerobot_dataset[sample_idx]

            if not self.skip_padding_as_possible:
                break

            action_is_pad = sample["action_is_pad"]
            image_is_pad = sample["image_is_pad"]
            proprio_is_pad = sample["proprio_is_pad"]
            has_pad = False
            if bool(action_is_pad.any().item()):
                has_pad = True
            if bool(image_is_pad.any().item()):
                has_pad = True
            if bool(proprio_is_pad.any().item()):
                has_pad = True

            if not has_pad or attempt >= self.max_padding_retry:
                break

            sample_idx = np.random.randint(len(self.lerobot_dataset))
        
        image_is_pad = sample["image_is_pad"]

        video = sample["pixel_values"]  # [T, C, H, W] or [num_cameras, T, C, H, W]
        num_cameras = 1
        if video.ndim == 5:
            video = video[:, self.video_sample_indices, :, :, :] # [num_cameras, T_video, C, H, W]
            num_cameras, T_video, C, H, W = video.shape
        else:
            assert video.ndim == 4, f"Expected video to have shape [T, C, H, W], but got {video.shape}"
            video = video[self.video_sample_indices, :, :, :] # [T_video, C, H, W]
            T_video, C, H, W = video.shape
        image_is_pad = image_is_pad[self.video_sample_indices]

        video = video.view(num_cameras, T_video, C, H, W)  # [num_cameras, T_video, C, H, W]
        if self.concat_multi_camera == "robotwin":
            if num_cameras != 3:
                raise ValueError(
                    f"`concat_multi_camera='robotwin'` requires exactly 3 cameras, got {num_cameras}"
                )
            cam_top = transforms_F.resize(
                video[0],
                size=[256, 320],
                interpolation=transforms_F.InterpolationMode.BILINEAR,
                antialias=True,
            )  # [T_video, C, 256, 320]
            cam_left = transforms_F.resize(
                video[1],
                size=[128, 160],
                interpolation=transforms_F.InterpolationMode.BILINEAR,
                antialias=True,
            )  # [T_video, C, 128, 160]
            cam_right = transforms_F.resize(
                video[2],
                size=[128, 160],
                interpolation=transforms_F.InterpolationMode.BILINEAR,
                antialias=True,
            )  # [T_video, C, 128, 160]
            bottom = torch.cat([cam_left, cam_right], dim=-1)  # [T_video, C, 128, 320]
            video = torch.cat([cam_top, bottom], dim=-2)  # [T_video, C, 384, 320]
        elif num_cameras > 1:
            if self.concat_multi_camera == "horizontal":
                video = torch.cat([video[i] for i in range(num_cameras)], dim=-1)  # [T_video, C, H, num_cameras*W]
            elif self.concat_multi_camera == "vertical":
                video = torch.cat([video[i] for i in range(num_cameras)], dim=-2)  # [T_video, C, num_cameras*H, W]
            else:
                raise ValueError(
                    f"Invalid concat_multi_camera: {self.concat_multi_camera}. "
                    "Expected one of: horizontal, vertical, robotwin."
                )
        else:
            video = video.squeeze(0)  # [T_video, C, H, W]

        # final resize and normalization
        video = self.resize_transform(video)
        video = self.crop_transform(video)
        video = self.normalize_transform(video)  # [T_video, C, H, W]

        video = video.permute(1, 0, 2, 3) # [C, T_video, H, W], range [-1, 1]

        # Proxy (from lerobot): 
        #   action: [num_frames-1, action_dim] # start from t0, except the last frame
        #   proprio: [num_frames, proprio_dim] # start from t0 to the last frame, aligned with video frames
        action = sample["action"] # [T-1, action_dim]
        proprio = sample["proprio"][:-1, :] # [T-1, state_dim]， to align with action
        if video.shape[1] <= 1:
            raise ValueError(f"`video` must have at least 2 frames, got shape {tuple(video.shape)}")
        if action.shape[0] % (video.shape[1] - 1) != 0:
            raise ValueError(
                f"`action` horizon must be divisible by `video` transitions, got {action.shape[0]} and {video.shape[1] - 1}"
            )

        task = sample["instruction"]
        subtask = sample.get(self.prompt_subtask_key, None)
        if subtask is None and "annotation" in sample and isinstance(sample["annotation"], dict):
            subtask = sample["annotation"].get(self.prompt_subtask_key, None)
            if subtask is None:
                short_key = self.prompt_subtask_key.split(".", 1)[-1]
                subtask = sample["annotation"].get(short_key, None)
        if isinstance(subtask, torch.Tensor):
            if subtask.numel() == 0:
                subtask = None
            else:
                subtask = str(subtask.reshape(-1)[0].item())
        elif isinstance(subtask, np.ndarray):
            if subtask.size == 0:
                subtask = None
            else:
                subtask = str(subtask.reshape(-1)[0])
        elif isinstance(subtask, (list, tuple)):
            if len(subtask) == 0:
                subtask = None
            else:
                subtask = str(subtask[0])
        elif subtask is not None:
            subtask = str(subtask)
        
        # FIXME
        if self.override_instruction is not None:
            task = self.override_instruction
        instruction = format_instruction_prompt(
            task=task,
            prompt_template=self.prompt_template,
            subtask=subtask,
            require_subtask=self.prompt_require_subtask,
        )

        context, context_mask = self._get_cached_text_context(instruction)
        # NOTE: to keep consistent with wan2.2's behavior
        context[~context_mask] = 0.0
        context_mask = torch.ones_like(context_mask)
        
        data = {
            "video": video,
            "action": action,
            "proprio": proprio,
            "prompt": instruction,
            "context": context,
            "context_mask": context_mask,
            "image_is_pad": image_is_pad,
            "action_is_pad": sample["action_is_pad"],
            "proprio_is_pad": sample["proprio_is_pad"],
        }
        if self.use_annotation_heads:
            data["annotation.is_fine"] = self._extract_annotation_binary_label(sample, "annotation.is_fine")
            data["annotation.is_subtask_first_frame"] = self._extract_annotation_binary_label(
                sample,
                "annotation.is_subtask_first_frame",
            )
        if self.use_reasoning_heads:
            # Route labels are derived from existing LIBERO v2 pin annotations:
            # text_reasoning is needed at subtask boundaries; video_reasoning is needed on fine frames.
            data["routing.text_reasoning"] = self._extract_annotation_binary_label(
                sample,
                self.text_reasoning_source_key,
            )
            data["routing.video_reasoning"] = self._extract_annotation_binary_label(
                sample,
                self.video_reasoning_source_key,
            )
        return data

    def _get_cached_text_context(self, prompt: str):
        if self.text_embedding_cache_dir is None:
            raise ValueError("text_embedding_cache_dir is not set.")
        cache_dir = self.text_embedding_cache_dir
        os.makedirs(cache_dir, exist_ok=True)
        hashed = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
        cache_path = os.path.join(cache_dir, f"{hashed}.t5_len{self.context_len}.wan22ti2v5b.pt")
        if not os.path.exists(cache_path):
            raise FileNotFoundError(
                f"Missing text embedding cache: {cache_path}. "
                "Run scripts/precompute_text_embeds.py first."
            )
        payload = torch.load(cache_path, map_location="cpu")
        context = payload["context"]
        context_mask = payload["mask"].bool()
        if context.ndim != 2:
            raise ValueError(
                f"Cached `context` must be 2D [L, D], got shape {tuple(context.shape)} in {cache_path}"
            )
        if context_mask.ndim != 1:
            raise ValueError(
                f"Cached `mask` must be 1D [L], got shape {tuple(context_mask.shape)} in {cache_path}"
            )
        if context.shape[0] != self.context_len:
            raise ValueError(
                f"Cached context_len mismatch: expected {self.context_len}, got {context.shape[0]} in {cache_path}"
            )
        if context_mask.shape[0] != self.context_len:
            raise ValueError(
                f"Cached mask_len mismatch: expected {self.context_len}, got {context_mask.shape[0]} in {cache_path}"
            )

        return context, context_mask

    def __getitem__(self, idx):
        sample_idx = idx
        if self.auto_blacklist_bad_samples and sample_idx in self._bad_sample_indices:
            sample_idx = self._random_non_blacklisted_idx()
        last_exception = None
        for attempt in range(self.max_error_retry):
            try:
                return self._get(sample_idx)
            except Exception as e:
                last_exception = e
                self._mark_bad_sample(sample_idx)
                print(
                    f"Error processing sample idx {sample_idx} "
                    f"(attempt {attempt + 1}/{self.max_error_retry}): {e}. "
                    "Skipping to a random sample."
                )
                print(traceback.format_exc())
                sample_idx = self._random_non_blacklisted_idx()
        raise RuntimeError(
            f"Failed to load a valid sample after {self.max_error_retry} attempts "
            f"starting from idx {idx}."
        ) from last_exception

    def _mark_bad_sample(self, idx: int):
        if not self.auto_blacklist_bad_samples:
            return
        if len(self._bad_sample_indices) >= self.max_bad_sample_blacklist_size:
            return
        self._bad_sample_indices.add(int(idx))

    def _random_non_blacklisted_idx(self) -> int:
        n = len(self)
        if not self.auto_blacklist_bad_samples or not self._bad_sample_indices:
            return int(np.random.randint(n))
        # The blacklist is expected to stay tiny relative to the dataset; bounded probing
        # avoids repeatedly revisiting known-bad samples without making sampling expensive.
        for _ in range(100):
            candidate = int(np.random.randint(n))
            if candidate not in self._bad_sample_indices:
                return candidate
        return int(np.random.randint(n))
