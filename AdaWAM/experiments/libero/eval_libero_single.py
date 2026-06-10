import json
import inspect
import hashlib
import logging
import os
import sys
import time
from pathlib import Path
from typing import Any, Optional

import hydra
import numpy as np
import torch
from accelerate import PartialState
from hydra.utils import instantiate
from omegaconf import DictConfig, ListConfig, OmegaConf
from PIL import Image
from tqdm import tqdm

# try:
#     import rootutils

#     rootutils.setup_root(__file__, indicator=".python-version", pythonpath=True)
# except ModuleNotFoundError:
project_root = Path(__file__).resolve().parents[2]
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from experiments.libero.libero_utils import (
    LIBERO_ENV_RESOLUTION,
    get_libero_dummy_action,
    get_libero_env,
    get_libero_image,
    invert_gripper_action,
    quat2axisangle,
    save_dual_action_chunk_video,
    save_dual_action_chunk_images,
    save_prediction_video,
    save_rollout_video,
)
from experiments.libero.vlm_subtask_router import (
    VLMRouterConfig,
    VLMSubtaskRouter,
    load_task_subtask_candidates,
)
from fastwam.datasets.lerobot.processors.fastwam_processor import FastWAMProcessor
from fastwam.datasets.lerobot.utils.normalizer import load_dataset_stats_from_json
from fastwam.utils.pytorch_utils import set_global_seed
from fastwam.datasets.lerobot.prompt_utils import format_instruction_prompt
from libero.libero import benchmark
from action_ensembler import ActionEnsembler

OmegaConf.register_new_resolver("eval", eval)
OmegaConf.register_new_resolver("max", lambda x: max(x))
OmegaConf.register_new_resolver("split", lambda s, idx: s.split("/")[int(idx)])

os.environ["TOKENIZERS_PARALLELISM"] = "false"


class NumpyEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return super().default(obj)


def _normalize_mixed_precision(mixed_precision: str) -> str:
    key = str(mixed_precision).strip().lower()
    if key not in {"no", "fp16", "bf16"}:
        raise ValueError(
            f"Unsupported mixed_precision: {mixed_precision}. "
            "Expected one of: ['no', 'fp16', 'bf16']."
        )
    return key


def _mixed_precision_to_model_dtype(mixed_precision: str) -> torch.dtype:
    precision = _normalize_mixed_precision(mixed_precision)
    if precision == "no":
        return torch.float32
    if precision == "fp16":
        return torch.float16
    return torch.bfloat16


def _resolve_eval_device(cfg: DictConfig) -> str:
    eval_device = cfg.EVALUATION.get("device")
    if eval_device is not None:
        return str(eval_device)
    return "cuda" if torch.cuda.is_available() else "cpu"


def _resolve_dataset_stats_path(cfg: DictConfig) -> Path:
    explicit = cfg.EVALUATION.get("dataset_stats_path")
    candidates: list[Path] = []

    if explicit is not None:
        candidates.append(Path(os.path.expanduser(os.path.expandvars(str(explicit)))))

    ckpt = Path(os.path.expanduser(os.path.expandvars(str(cfg.ckpt))))
    for parent in list(ckpt.parents)[:4]:
        candidates.append(parent / "dataset_stats.json")

    seen = set()
    for path in candidates:
        resolved = path.resolve()
        if resolved in seen:
            continue
        seen.add(resolved)
        if resolved.exists():
            return resolved

    msg = (
        "Failed to locate dataset_stats.json. Tried explicit "
        "EVALUATION.dataset_stats_path and checkpoint parent directories. "
        "Please pass EVALUATION.dataset_stats_path=/path/to/dataset_stats.json."
    )
    raise FileNotFoundError(msg)


def _resolve_vlm_candidate_dataset_dir(cfg: DictConfig) -> Path:
    explicit = cfg.EVALUATION.get("vlm_candidate_dataset_dir", None)
    if explicit is not None:
        return Path(os.path.expanduser(os.path.expandvars(str(explicit)))).resolve()
    dataset_dirs = cfg.data.train.get("dataset_dirs", None)
    if dataset_dirs is None or len(dataset_dirs) == 0:
        raise ValueError(
            "EVALUATION.enable_vlm_subtask_routing=true requires either "
            "EVALUATION.vlm_candidate_dataset_dir or data.train.dataset_dirs."
        )
    return Path(os.path.expanduser(os.path.expandvars(str(dataset_dirs[0])))).resolve()


def _parse_subtask_candidates_override(cfg: DictConfig) -> Optional[list[str]]:
    raw_candidates = cfg.EVALUATION.get("subtask_candidates_override", None)
    if raw_candidates is None:
        return None

    if isinstance(raw_candidates, str):
        text = raw_candidates.strip()
        if text == "":
            return None
        delimiter = "||" if "||" in text else "|"
        candidates = [item.strip() for item in text.split(delimiter) if item.strip() != ""]
    elif isinstance(raw_candidates, (list, tuple, ListConfig)):
        candidates = [str(item).strip() for item in raw_candidates if str(item).strip() != ""]
    else:
        raise TypeError(
            "EVALUATION.subtask_candidates_override must be a string/list or null, "
            f"got {type(raw_candidates)}"
        )

    if len(candidates) == 0:
        return None
    return candidates


def _load_cached_text_context(prompt: str, cfg: DictConfig) -> tuple[torch.Tensor, torch.Tensor]:
    cache_dir_cfg = cfg.data.train.get("text_embedding_cache_dir", None)
    if cache_dir_cfg is None:
        raise ValueError(
            "EVALUATION.enable_vlm_subtask_routing=true requires data.train.text_embedding_cache_dir."
        )
    cache_dir = Path(os.path.expanduser(os.path.expandvars(str(cache_dir_cfg))))
    context_len = int(cfg.data.train.get("context_len", 128))
    cache_suffix = str(cfg.EVALUATION.get("text_cache_suffix", "wan22ti2v5b"))
    prompt_hash = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
    cache_path = cache_dir / f"{prompt_hash}.t5_len{context_len}.{cache_suffix}.pt"
    if not cache_path.exists():
        raise FileNotFoundError(
            f"Missing text embedding cache for prompt.\n"
            f"prompt={prompt}\n"
            f"cache_path={cache_path}"
        )
    payload = torch.load(str(cache_path), map_location="cpu")
    context = payload["context"]
    context_mask = payload["mask"].bool()
    return context, context_mask


def _build_vlm_router_if_enabled(
    cfg: DictConfig,
) -> tuple[Optional[VLMSubtaskRouter], Optional[dict[str, list[str]]]]:
    if not bool(cfg.EVALUATION.get("enable_vlm_subtask_routing", False)):
        return None, None
    router = VLMSubtaskRouter(
        VLMRouterConfig(
            base_url=str(cfg.EVALUATION.get("vlm_base_url", "http://127.0.0.1:8000/v1")),
            model_name=str(cfg.EVALUATION.get("vlm_model_name")),
            api_key=str(cfg.EVALUATION.get("vlm_api_key", "")),
            timeout_s=float(cfg.EVALUATION.get("vlm_timeout_s", 30.0)),
            temperature=float(cfg.EVALUATION.get("vlm_temperature", 0.0)),
            max_tokens=int(cfg.EVALUATION.get("vlm_max_tokens", 128)),
            max_retries=int(cfg.EVALUATION.get("vlm_max_retries", 5)),
            retry_sleep_s=float(cfg.EVALUATION.get("vlm_retry_sleep_s", 1.0)),
            image_max_side=int(cfg.EVALUATION.get("vlm_image_max_side", 384)),
            prompt_template=str(cfg.EVALUATION.get("vlm_prompt_template")),
        )
    )
    override_candidates = _parse_subtask_candidates_override(cfg)
    if override_candidates is not None:
        logging.info(
            "Enabled VLM subtask routing with command-line override candidates (num_candidates=%d)",
            len(override_candidates),
        )
        return router, {"__override__": override_candidates}

    dataset_dir = _resolve_vlm_candidate_dataset_dir(cfg)
    task_to_candidates = load_task_subtask_candidates(str(dataset_dir))
    logging.info(
        "Enabled VLM subtask routing with candidate source: %s (tasks=%d)",
        dataset_dir,
        len(task_to_candidates),
    )
    return router, task_to_candidates


def _load_subtask_candidates_if_needed(
    cfg: DictConfig,
    existing_candidates: Optional[dict[str, list[str]]],
) -> Optional[dict[str, list[str]]]:
    if existing_candidates is not None:
        return existing_candidates
    if (
        cfg.EVALUATION.get("fixed_subtask_id", None) is None
        and cfg.EVALUATION.get("subtask_frame_schedule", None) is None
    ):
        return None

    override_candidates = _parse_subtask_candidates_override(cfg)
    if override_candidates is not None:
        logging.info(
            "Enabled fixed/scheduled subtask selection with command-line override candidates (num_candidates=%d)",
            len(override_candidates),
        )
        return {"__override__": override_candidates}

    dataset_dir = _resolve_vlm_candidate_dataset_dir(cfg)
    task_to_candidates = load_task_subtask_candidates(str(dataset_dir))
    logging.info(
        "Enabled fixed subtask selection from candidate source: %s (tasks=%d)",
        dataset_dir,
        len(task_to_candidates),
    )
    return task_to_candidates


def _parse_subtask_frame_schedule(raw_schedule: Any) -> list[tuple[int, int]]:
    if raw_schedule is None:
        return []

    pairs: list[tuple[int, int]] = []
    if isinstance(raw_schedule, str):
        schedule_text = raw_schedule.strip()
        if schedule_text == "":
            return []
        for item in schedule_text.split(","):
            item = item.strip()
            if item == "":
                continue
            if ":" not in item:
                raise ValueError(
                    "EVALUATION.subtask_frame_schedule string must use `frame:subtask_id` "
                    f"items separated by commas, got item: {item}"
                )
            frame_text, subtask_text = item.split(":", 1)
            pairs.append((int(frame_text.strip()), int(subtask_text.strip())))
    elif isinstance(raw_schedule, (list, tuple, ListConfig)):
        for item in raw_schedule:
            if isinstance(item, (list, tuple, ListConfig)) and len(item) == 2:
                pairs.append((int(item[0]), int(item[1])))
            elif isinstance(item, (dict, DictConfig)):
                frame = item.get("frame", item.get("step", None))
                subtask_id = item.get("subtask_id", item.get("id", None))
                if frame is None or subtask_id is None:
                    raise ValueError(
                        "Each EVALUATION.subtask_frame_schedule dict item must include "
                        "`frame` and `subtask_id`."
                    )
                pairs.append((int(frame), int(subtask_id)))
            else:
                raise ValueError(
                    "EVALUATION.subtask_frame_schedule list items must be [frame, subtask_id] "
                    "or {frame: ..., subtask_id: ...}."
                )
    else:
        raise TypeError(
            "EVALUATION.subtask_frame_schedule must be a string, list, or null, "
            f"got {type(raw_schedule)}"
        )

    for frame, _ in pairs:
        if frame < 0:
            raise ValueError(
                f"EVALUATION.subtask_frame_schedule frame must be non-negative, got {frame}"
            )
    return sorted(pairs, key=lambda x: x[0])


def _resolve_subtask_id_for_policy_step(cfg: DictConfig, policy_step_idx: int) -> Optional[int]:
    schedule = _parse_subtask_frame_schedule(
        cfg.EVALUATION.get("subtask_frame_schedule", None)
    )
    if schedule:
        selected: Optional[int] = None
        for frame, subtask_id in schedule:
            if int(policy_step_idx) >= frame:
                selected = subtask_id
            else:
                break
        return selected

    fixed_subtask_id = cfg.EVALUATION.get("fixed_subtask_id", None)
    if fixed_subtask_id is None:
        return None
    return int(fixed_subtask_id)


def _parse_task_description_frame_schedule(raw_schedule: Any) -> list[tuple[int, str]]:
    if raw_schedule is None:
        return []

    pairs: list[tuple[int, str]] = []
    if isinstance(raw_schedule, str):
        schedule_text = raw_schedule.strip()
        if schedule_text == "":
            return []
        delimiter = "||" if "||" in schedule_text else ","
        for item in schedule_text.split(delimiter):
            item = item.strip()
            if item == "":
                continue
            if ":" not in item:
                raise ValueError(
                    "EVALUATION.task_description_frame_schedule string must use "
                    "`frame:task_description` items separated by `||` or commas, "
                    f"got item: {item}"
                )
            frame_text, task_text = item.split(":", 1)
            task_text = task_text.strip()
            if task_text == "":
                raise ValueError(
                    "EVALUATION.task_description_frame_schedule task_description must be non-empty."
                )
            pairs.append((int(frame_text.strip()), task_text))
    elif isinstance(raw_schedule, (list, tuple, ListConfig)):
        for item in raw_schedule:
            if isinstance(item, (list, tuple, ListConfig)) and len(item) == 2:
                pairs.append((int(item[0]), str(item[1]).strip()))
            elif isinstance(item, (dict, DictConfig)):
                frame = item.get("frame", item.get("step", None))
                task_text = item.get("task_description", item.get("task", None))
                if frame is None or task_text is None:
                    raise ValueError(
                        "Each EVALUATION.task_description_frame_schedule dict item must include "
                        "`frame` and `task_description`."
                    )
                pairs.append((int(frame), str(task_text).strip()))
            else:
                raise ValueError(
                    "EVALUATION.task_description_frame_schedule list items must be "
                    "[frame, task_description] or {frame: ..., task_description: ...}."
                )
    else:
        raise TypeError(
            "EVALUATION.task_description_frame_schedule must be a string, list, or null, "
            f"got {type(raw_schedule)}"
        )

    for frame, task_text in pairs:
        if frame < 0:
            raise ValueError(
                f"EVALUATION.task_description_frame_schedule frame must be non-negative, got {frame}"
            )
        if task_text == "":
            raise ValueError(
                "EVALUATION.task_description_frame_schedule task_description must be non-empty."
            )
    return sorted(pairs, key=lambda x: x[0])


def _resolve_task_description_for_policy_step(cfg: DictConfig, policy_step_idx: int) -> Optional[str]:
    schedule = _parse_task_description_frame_schedule(
        cfg.EVALUATION.get("task_description_frame_schedule", None)
    )
    if not schedule:
        return None

    selected: Optional[str] = None
    for frame, task_description in schedule:
        if int(policy_step_idx) >= frame:
            selected = task_description
        else:
            break
    return selected


def _load_model_checkpoint(model: torch.nn.Module, ckpt: str) -> None:
    model.load_checkpoint(ckpt)
    logging.info("Loaded checkpoint via model.load_checkpoint: %s", ckpt)
    return

    # deprecated legacy checkpoint loading
    payload = torch.load(ckpt, map_location="cpu")
    if not isinstance(payload, dict):
        raise ValueError(f"Legacy checkpoint payload must be dict, got: {type(payload)}")

    if "mot" in payload and hasattr(model, "mot"):
        missing, unexpected = model.mot.load_state_dict(payload["mot"], strict=False)
        logging.warning(
            "Loaded fallback `mot` state_dict with strict=False. Missing=%d Unexpected=%d",
            len(missing),
            len(unexpected),
        )
        return

    state_dict = None
    for key in ("model_state_dict", "state_dict", "model"):
        value = payload.get(key)
        if isinstance(value, dict):
            state_dict = value
            break
    if state_dict is None and all(torch.is_tensor(v) for v in payload.values()):
        state_dict = payload
    if state_dict is None:
        raise ValueError(f"Cannot parse legacy checkpoint keys from: {ckpt}")

    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    logging.warning(
        "Loaded fallback model state_dict with strict=False. Missing=%d Unexpected=%d",
        len(missing),
        len(unexpected),
    )


def _center_crop_resize(image: np.ndarray, width: int, height: int) -> np.ndarray:
    pil_image = Image.fromarray(image)
    src_w, src_h = pil_image.size
    scale = max(width / src_w, height / src_h)
    resized = pil_image.resize((round(src_w * scale), round(src_h * scale)), resample=Image.BILINEAR)
    rw, rh = resized.size
    left = max((rw - width) // 2, 0)
    top = max((rh - height) // 2, 0)
    cropped = resized.crop((left, top, left + width, top + height))
    return np.asarray(cropped, dtype=np.uint8)


def _normalize_proprio(
    proprio: np.ndarray,
    processor: FastWAMProcessor,
) -> torch.Tensor:
    state_meta = processor.shape_meta["state"]
    if len(state_meta) != 1:
        raise ValueError(
            "LIBERO eval currently expects a single merged state key in shape_meta['state']."
        )
    state_key = state_meta[0]["key"]

    state_batch = {"state": {state_key: torch.as_tensor(proprio, dtype=torch.float32).unsqueeze(0)}}
    state_batch = processor.action_state_transform(state_batch)
    state_batch = processor.normalizer.forward(state_batch)
    return state_batch["state"][state_key]


def _obs_to_model_input(
    obs: dict,
    cfg: DictConfig,
    processor: FastWAMProcessor,
    width: int,
    height: int,
    device: str,
    dtype: torch.dtype,
):
    imgs = get_libero_image(obs)
    image_meta = processor.shape_meta["images"]
    if len(image_meta) < int(processor.num_output_cameras):
        raise ValueError(
            f"shape_meta.images has {len(image_meta)} entries, "
            f"but num_output_cameras={processor.num_output_cameras}."
        )

    def _meta_to_hw(meta: dict, camera_idx: int) -> tuple[int, int]:
        shape = meta["shape"]
        if len(shape) != 3:
            raise ValueError(f"shape_meta.images[{camera_idx}].shape must be [C,H,W], got {shape}")
        return int(shape[1]), int(shape[2])

    concatenation = cfg.data.train.get("concat_multi_camera", "horizontal")
    num_cameras = processor.num_output_cameras
    if num_cameras == 1:
        primary_h, primary_w = _meta_to_hw(image_meta[0], camera_idx=0)
        rgb = _center_crop_resize(imgs["image"], width=primary_w, height=primary_h)
    elif num_cameras == 2:
        primary_h, primary_w = _meta_to_hw(image_meta[0], camera_idx=0)
        wrist_h, wrist_w = _meta_to_hw(image_meta[1], camera_idx=1)
        primary = _center_crop_resize(imgs["image"], width=primary_w, height=primary_h)
        wrist = _center_crop_resize(imgs["wrist_image"], width=wrist_w, height=wrist_h)
        if concatenation == "horizontal":
            rgb = np.concatenate([primary, wrist], axis=1)
        elif concatenation == "vertical":
            rgb = np.concatenate([primary, wrist], axis=0)
        else:
            raise ValueError(f"Invalid concat_multi_camera: {concatenation}")
    else:
        raise ValueError(f"LIBERO eval currently supports num_output_cameras in [1, 2], got {num_cameras}.")

    actual_h, actual_w = int(rgb.shape[0]), int(rgb.shape[1])
    expected_h, expected_w = int(height), int(width)
    image_shapes = [meta["shape"] for meta in image_meta]
    assert actual_h == expected_h and actual_w == expected_w, (
        "Input image size mismatch after per-camera resize + concat: "
        f"got (H,W)=({actual_h},{actual_w}), expected (H,W)=({expected_h},{expected_w}) "
        f"from data.train.video_size={[expected_h, expected_w]}; "
        f"shape_meta.images={image_shapes}, concat_multi_camera={concatenation}."
    )

    x = torch.tensor(rgb).permute(2, 0, 1).unsqueeze(0).to(device=device, dtype=dtype)
    x = x * (2.0 / 255.0) - 1.0

    proprio = _normalize_proprio(_extract_sim_state(obs), processor)

    return x, proprio, imgs


def _extract_sim_state(obs: dict) -> np.ndarray:
    """Build simulator state from current observation.

    This is used as proprio input for model inference.
    """
    state = np.concatenate(
        (
            obs["robot0_eef_pos"],
            quat2axisangle(obs["robot0_eef_quat"]),
            obs["robot0_gripper_qpos"],
        )
    ).astype(np.float32)
    return state


def _denormalize_action(action: torch.Tensor, processor: FastWAMProcessor) -> np.ndarray:
    if action.ndim == 2:
        action = action.unsqueeze(0)
    if action.ndim != 3:
        raise ValueError(f"Expected action tensor [B, T, D], got {tuple(action.shape)}")

    action_meta = processor.shape_meta["action"]
    if len(action_meta) != 1:
        raise ValueError(
            "LIBERO eval currently expects a single merged action key in shape_meta['action']."
        )

    action_key = action_meta[0]["key"]
    normalizer = processor.normalizer.normalizers["action"][action_key]
    action = action.to(dtype=torch.float32, device="cpu")
    denorm = normalizer.backward(action)
    return denorm.numpy()


def _get_num_video_frames(cfg: DictConfig) -> int:
    return (int(cfg.data.train.num_frames) - 1) // int(cfg.data.train.action_video_freq_ratio) + 1


def _resolve_chunk_inference_seed(cfg: DictConfig, replan_call_idx: int) -> Optional[int]:
    if cfg.get("seed") is None:
        return None
    return int(cfg.seed) + int(replan_call_idx)


def _postprocess_action_for_env(
    action: torch.Tensor,
    processor: FastWAMProcessor,
    cfg: DictConfig,
) -> np.ndarray:
    action_np = _denormalize_action(action, processor)[0]  # [T, D]
    action_np[..., -1] = action_np[..., -1] * 2 - 1
    action_np = invert_gripper_action(action_np)
    if bool(cfg.EVALUATION.get("flip_gripper_action", False)):
        action_np[..., -1] = action_np[..., -1] * -1.0
    if bool(cfg.EVALUATION.get("binarize_gripper", False)):
        action_np[..., -1] = np.sign(action_np[..., -1])
    return action_np


def _compute_action_diff_metrics(
    joint_action: np.ndarray,
    action_only: np.ndarray,
    replan_steps: int,
) -> dict[str, float]:
    joint = np.asarray(joint_action[:replan_steps], dtype=np.float32)
    action = np.asarray(action_only[:replan_steps], dtype=np.float32)
    if joint.shape != action.shape:
        raise ValueError(
            f"Joint vs action-only shape mismatch for diff: joint={joint.shape}, action_only={action.shape}"
        )
    diff = joint - action
    per_step_l2 = np.linalg.norm(diff, axis=-1)
    return {
        "max_abs_diff": float(np.max(np.abs(diff))),
        "mean_abs_diff": float(np.mean(np.abs(diff))),
        "mean_l2": float(np.mean(per_step_l2)),
        "max_l2": float(np.max(per_step_l2)),
    }


def _compute_action_diff_per_step(
    joint_action: np.ndarray,
    action_only: np.ndarray,
    replan_steps: int,
) -> tuple[list[float], list[float]]:
    joint = np.asarray(joint_action[:replan_steps], dtype=np.float32)
    action = np.asarray(action_only[:replan_steps], dtype=np.float32)
    if joint.shape != action.shape:
        raise ValueError(
            f"Joint vs action-only shape mismatch for per-step diff: joint={joint.shape}, action_only={action.shape}"
        )
    diff = joint - action
    per_step_max_abs = np.max(np.abs(diff), axis=-1)
    per_step_l2 = np.linalg.norm(diff, axis=-1)
    return per_step_max_abs.astype(np.float32).tolist(), per_step_l2.astype(np.float32).tolist()


def _resolve_infer_prompt(
    task_description: str,
    cfg: DictConfig,
    *,
    policy_step_idx: int,
    subtask_override: Optional[str] = None,
) -> str:
    """Resolve text prompt for this inference chunk based on text-conditioning config."""
    def _parse_text_condition_step_ranges(raw_ranges: Any) -> list[tuple[int, int]]:
        """Parse range config into inclusive [start, end] pairs."""
        if raw_ranges is None:
            return []

        tokens: list[str] = []
        if isinstance(raw_ranges, str):
            if raw_ranges.strip() == "":
                return []
            tokens = [x.strip() for x in raw_ranges.split(",") if x.strip() != ""]
        elif isinstance(raw_ranges, (list, tuple, ListConfig)):
            for item in raw_ranges:
                token = str(item).strip()
                if token != "":
                    tokens.append(token)
        else:
            raise ValueError(
                "EVALUATION.text_condition_step_ranges must be string/list, "
                f"got {type(raw_ranges)}"
            )

        ranges: list[tuple[int, int]] = []
        for token in tokens:
            if "-" in token:
                left, right = token.split("-", 1)
                start = int(left.strip())
                end = int(right.strip())
            else:
                start = int(token)
                end = int(token)
            if start < 0 or end < 0:
                raise ValueError(
                    "EVALUATION.text_condition_step_ranges does not support negative steps. "
                    f"Got {token!r}."
                )
            if end < start:
                raise ValueError(
                    "EVALUATION.text_condition_step_ranges expects start<=end. "
                    f"Got {token!r}."
                )
            ranges.append((start, end))
        return ranges

    mode = str(cfg.EVALUATION.get("text_condition_mode", "full")).strip().lower()
    prompt_template = str(
        cfg.EVALUATION.get(
            "prompt_template",
            cfg.data.train.get("prompt_template", "A video recorded from a robot's point of view executing the following instruction: {task}"),
        )
    )
    prompt_require_subtask = bool(
        cfg.EVALUATION.get(
            "prompt_require_subtask",
            cfg.data.train.get("prompt_require_subtask", False),
        )
    )
    prompt_subtask = subtask_override
    if prompt_subtask is None:
        prompt_subtask = cfg.EVALUATION.get("current_subtask", None)
    full_prompt = format_instruction_prompt(
        task=task_description,
        prompt_template=prompt_template,
        subtask=prompt_subtask,
        require_subtask=prompt_require_subtask,
    )

    if mode in {"full", "all"}:
        return full_prompt
    if mode in {"none", "off", "disable", "disabled"}:
        return ""
    if mode in {"first_steps", "prefix_steps"}:
        keep_steps = int(cfg.EVALUATION.get("text_condition_first_steps", 0))
        if keep_steps < 0:
            raise ValueError(
                f"EVALUATION.text_condition_first_steps must be >= 0, got {keep_steps}."
            )
        return full_prompt if int(policy_step_idx) < keep_steps else ""
    if mode in {"step_ranges", "ranges", "intervals"}:
        ranges = _parse_text_condition_step_ranges(
            cfg.EVALUATION.get("text_condition_step_ranges", "")
        )
        step = int(policy_step_idx)
        for start, end in ranges:
            if start <= step <= end:
                return full_prompt
        return ""
    raise ValueError(
        "EVALUATION.text_condition_mode must be one of: "
        "full, none, first_steps, step_ranges. "
        f"Got {mode!r}."
    )


def _tensor_to_scalar(value: Optional[torch.Tensor], *, as_int: bool = False) -> Optional[float]:
    if value is None:
        return None
    if not isinstance(value, torch.Tensor):
        value = torch.as_tensor(value)
    scalar = value.detach().reshape(-1)[0].item()
    if as_int:
        return int(scalar)
    return float(scalar)


def _predict_aux_routing(
    *,
    model: torch.nn.Module,
    prompt: str,
    image: torch.Tensor,
    proprio: Optional[torch.Tensor],
    cfg: DictConfig,
    replan_call_idx: int,
) -> Optional[bool]:
    if not bool(cfg.EVALUATION.get("use_aux_head_routing", False)):
        return None
    if not hasattr(model, "predict_aux_heads") or not bool(getattr(model, "aux_head_enabled", False)):
        logging.warning(
            "EVALUATION.use_aux_head_routing=true but model has no enabled aux head; "
            "fallback to original inference schedule."
        )
        return None
    if not hasattr(model, "encode_prompt"):
        raise ValueError("Aux routing requires model.encode_prompt().")

    context, context_mask = model.encode_prompt(prompt)
    if proprio is not None:
        if not hasattr(model, "_append_proprio_to_context"):
            raise ValueError("Aux routing requires model._append_proprio_to_context() when proprio is provided.")
        context, context_mask = model._append_proprio_to_context(
            context=context,
            context_mask=context_mask,
            proprio=proprio,
        )

    aux_pred = model.predict_aux_heads(
        input_image=image,
        context=context,
        context_mask=context_mask,
        proprio=proprio,
        tiled=bool(cfg.EVALUATION.get("tiled", False)),
    )
    if aux_pred is None:
        return None

    aux_first_prob = _tensor_to_scalar(aux_pred.get("is_subtask_first_frame_prob"))
    aux_first_pred = _tensor_to_scalar(aux_pred.get("is_subtask_first_frame_pred"), as_int=True)
    aux_fine_prob = _tensor_to_scalar(aux_pred.get("is_fine_prob"))
    aux_fine_pred = _tensor_to_scalar(aux_pred.get("is_fine_pred"), as_int=True)
    if aux_first_prob is not None:
        logging.info(
            "Replan %d aux_first: prob=%.6f pred=%s",
            replan_call_idx,
            float(aux_first_prob),
            "None" if aux_first_pred is None else int(aux_first_pred),
        )
    if aux_fine_prob is not None:
        route = "infer_joint" if int(aux_fine_pred or 0) == 1 else "infer_action"
        logging.info(
            "Replan %d aux_fine: prob=%.6f pred=%s -> route=%s",
            replan_call_idx,
            float(aux_fine_prob),
            "None" if aux_fine_pred is None else int(aux_fine_pred),
            route,
        )
    return bool(int(aux_fine_pred or 0) == 1)


def _route_scalar(payload: dict[str, Any], key: str, *, as_int: bool = False) -> Optional[float]:
    value = payload.get(key)
    if value is None:
        return None
    if isinstance(value, torch.Tensor):
        return _tensor_to_scalar(value, as_int=as_int)
    if isinstance(value, (list, tuple)):
        if not value:
            return None
        value = value[0]
    if as_int:
        return int(value)
    return float(value)


def _log_chunk_inference_mode(
    pred: Optional[dict[str, Any]],
    *,
    replan_call_idx: int,
    policy_step_idx: int,
    fallback_mode: str,
) -> None:
    routed_mode = fallback_mode
    routing = None
    if isinstance(pred, dict):
        routed_mode = str(pred.get("routed_mode", routed_mode))
        routing = pred.get("routing")

    if isinstance(routing, dict):
        text_pred = _route_scalar(routing, "text_reasoning_head_pred", as_int=True)
        video_pred = _route_scalar(routing, "video_reasoning_head_pred", as_int=True)
        text_prob = _route_scalar(routing, "text_reasoning_head_prob")
        video_prob = _route_scalar(routing, "video_reasoning_head_prob")
        logging.info(
            "Chunk mode replan=%d policy_step=%d mode=%s "
            "text_reasoning_pred=%s text_reasoning_prob=%s "
            "video_reasoning_pred=%s video_reasoning_prob=%s",
            replan_call_idx,
            policy_step_idx,
            routed_mode,
            "None" if text_pred is None else int(text_pred),
            "None" if text_prob is None else f"{float(text_prob):.4f}",
            "None" if video_pred is None else int(video_pred),
            "None" if video_prob is None else f"{float(video_prob):.4f}",
        )
        return

    logging.info(
        "Chunk mode replan=%d policy_step=%d mode=%s",
        replan_call_idx,
        policy_step_idx,
        routed_mode,
    )


def _is_compare_joint_action_diff_enabled(cfg: DictConfig) -> bool:
    """Whether every replan runs both infer_joint and infer_action and logs action diff."""
    return bool(cfg.EVALUATION.get("compare_joint_action_diff", False)) or bool(
        cfg.EVALUATION.get("compare_action_diff_each_chunk", False)
    )


def _resolve_joint_infer_schedule(cfg: DictConfig) -> Optional[tuple[int, int]]:
    """Return (joint_chunks, action_only_chunks) per cycle, or None for action-only always."""
    visualize = bool(cfg.EVALUATION.get("visualize_future_video", False))
    alternate = bool(cfg.EVALUATION.get("alternate_joint_infer", False))
    if not (visualize or alternate):
        return None

    joint_chunks_cfg = cfg.EVALUATION.get("joint_infer_chunks", None)
    action_only_chunks_cfg = cfg.EVALUATION.get("action_only_infer_chunks", None)
    if joint_chunks_cfg is not None or action_only_chunks_cfg is not None:
        if joint_chunks_cfg is None or action_only_chunks_cfg is None:
            raise ValueError(
                "Set both EVALUATION.joint_infer_chunks and EVALUATION.action_only_infer_chunks "
                "together (e.g. 1 and 1 for strict alternation)."
            )
        joint_chunks = int(joint_chunks_cfg)
        action_only_chunks = int(action_only_chunks_cfg)
        if joint_chunks < 1:
            raise ValueError(f"EVALUATION.joint_infer_chunks must be >= 1, got {joint_chunks}.")
        if action_only_chunks < 0:
            raise ValueError(
                f"EVALUATION.action_only_infer_chunks must be >= 0, got {action_only_chunks}."
            )
        return (joint_chunks, action_only_chunks)

    stride = int(cfg.EVALUATION.get("visualize_future_video_stride", 1))
    if stride < 1:
        raise ValueError(
            f"EVALUATION.visualize_future_video_stride must be >= 1, got {stride}."
        )
    if stride == 1:
        return (1, 0)
    return (1, stride - 1)


def _validate_visualize_future_video_cfg(cfg: DictConfig) -> None:
    if not bool(cfg.EVALUATION.get("visualize_future_video", False)):
        return

    _resolve_joint_infer_schedule(cfg)

    action_conditioned = cfg.model.video_dit_config.get("action_conditioned", None)
    if action_conditioned is not False:
        raise ValueError(
            "EVALUATION.visualize_future_video=true requires "
            "model.video_dit_config.action_conditioned=false."
        )


def _validate_compare_joint_action_diff_cfg(cfg: DictConfig) -> None:
    if bool(cfg.EVALUATION.get("use_aux_head_routing", False)) and _is_compare_joint_action_diff_enabled(cfg):
        raise ValueError(
            "EVALUATION.use_aux_head_routing=true is incompatible with "
            "compare_joint_action_diff/compare_action_diff_each_chunk."
        )
    execute_both = bool(cfg.EVALUATION.get("execute_both_actions_each_chunk", False))
    if execute_both and not _is_compare_joint_action_diff_enabled(cfg):
        raise ValueError(
            "EVALUATION.execute_both_actions_each_chunk=true requires "
            "compare_joint_action_diff=true (or compare_action_diff_each_chunk=true)."
        )
    if not _is_compare_joint_action_diff_enabled(cfg):
        return
    if cfg.get("seed") is None:
        raise ValueError(
            "Action diff comparison requires a fixed `seed` "
            "(set `seed=...` on the command line) so infer_joint and infer_action "
            "use identical diffusion noise."
        )
    action_conditioned = cfg.model.video_dit_config.get("action_conditioned", None)
    if action_conditioned is not False:
        raise ValueError(
            "Action diff comparison requires model.video_dit_config.action_conditioned=false."
        )


def _should_use_joint_infer(cfg: DictConfig, replan_call_idx: int) -> bool:
    """Whether this replan uses infer_joint for inference (vs infer_action only)."""
    schedule = _resolve_joint_infer_schedule(cfg)
    if schedule is None:
        return False
    joint_chunks, action_only_chunks = schedule
    if action_only_chunks == 0:
        return True
    period = joint_chunks + action_only_chunks
    phase = int(replan_call_idx) % period
    return phase < joint_chunks


def _should_execute_joint_action(cfg: DictConfig, replan_call_idx: int) -> bool:
    """Which denormalized action chunk is sent to the simulator for this replan."""
    execute_from = cfg.EVALUATION.get("execute_action_from", None)
    if execute_from is not None:
        key = str(execute_from).strip().lower()
        if key == "joint":
            return True
        if key in {"action_only", "action-only", "action"}:
            return False
        if key in {"schedule", "alternate"}:
            return _should_use_joint_infer(cfg, replan_call_idx)
        raise ValueError(
            "EVALUATION.execute_action_from must be one of: "
            "joint, action_only, schedule. "
            f"Got {execute_from!r}."
        )

    if _resolve_joint_infer_schedule(cfg) is not None:
        return _should_use_joint_infer(cfg, replan_call_idx)
    if _is_compare_joint_action_diff_enabled(cfg):
        return True
    return False


def _select_predicted_future_frames(pred_video: list[Image.Image], cfg: DictConfig) -> list[Image.Image]:
    if len(pred_video) == 0:
        raise ValueError("`infer_joint` returned an empty predicted video.")

    replan_steps = int(cfg.EVALUATION.get("replan_steps", 5))
    action_video_freq_ratio = int(cfg.data.train.action_video_freq_ratio)
    num_future_frames = replan_steps // action_video_freq_ratio
    keep_frames = 1 + num_future_frames
    return list(pred_video[:keep_frames])


def _get_future_frame_capture_steps(cfg: DictConfig) -> list[int]:
    replan_steps = int(cfg.EVALUATION.get("replan_steps", 5))
    action_video_freq_ratio = int(cfg.data.train.action_video_freq_ratio)
    num_future_frames = replan_steps // action_video_freq_ratio
    return [step_idx * action_video_freq_ratio for step_idx in range(num_future_frames + 1)]


def _frame_to_rgb_array(frame: Any) -> np.ndarray:
    if isinstance(frame, dict):
        images = []
        for value in frame.values():
            value_array = np.array(value) if isinstance(value, Image.Image) else np.array(value, copy=True)
            images.append(value_array)
        return np.concatenate(images, axis=1)
    if isinstance(frame, Image.Image):
        return np.array(frame.convert("RGB"))
    return np.array(frame, copy=True)


def _compute_clip_mean_psnr(
    gt_frames: list[Any],
    pred_frames: list[Any],
    eps: float = 1e-8,
) -> Optional[float]:
    if len(gt_frames) == 0 or len(pred_frames) == 0:
        return None
    assert len(gt_frames) == len(pred_frames), (
        "GT/pred frame count mismatch for PSNR: "
        f"len(gt_frames)={len(gt_frames)} len(pred_frames)={len(pred_frames)}. "
        "This indicates temporal misalignment in future-video capture."
    )
    num_frames = len(gt_frames)

    frame_psnr_values = []
    for gt_frame, pred_frame in zip(gt_frames[:num_frames], pred_frames[:num_frames]):
        gt_image = _frame_to_rgb_array(gt_frame)
        pred_image = _frame_to_rgb_array(pred_frame)
        target_h, target_w = pred_image.shape[:2]
        if gt_image.shape[:2] != (target_h, target_w):
            gt_image = np.array(
                Image.fromarray(gt_image).resize((target_w, target_h), resample=Image.BILINEAR)
            )

        gt_f32 = gt_image.astype(np.float32)
        pred_f32 = pred_image.astype(np.float32)
        mse = float(np.mean((pred_f32 - gt_f32) ** 2))
        psnr = 10.0 * np.log10((255.0 * 255.0) / max(mse, eps))
        frame_psnr_values.append(float(psnr))

    if len(frame_psnr_values) == 0:
        return None
    return float(np.mean(frame_psnr_values))


def _predict_action_chunk(
    obs: dict,
    task_description: str,
    model: torch.nn.Module,
    processor: FastWAMProcessor,
    cfg: DictConfig,
    *,
    action_horizon: int,
    input_w: int,
    input_h: int,
    model_device: str,
    execute_joint_action: bool,
    replan_call_idx: int,
    policy_step_idx: int,
    vlm_router: Optional[VLMSubtaskRouter] = None,
    task_subtask_candidates: Optional[list[str]] = None,
) -> tuple[
    np.ndarray,
    dict,
    Optional[list[Image.Image]],
    Optional[dict[str, Any]],
    Optional[dict[str, np.ndarray]],
    Optional[dict[str, Any]],
]:
    num_inference_steps_cfg = cfg.EVALUATION.get("num_inference_steps", None)
    if num_inference_steps_cfg is None:
        num_inference_steps = int(cfg.get("eval_num_inference_steps", 20))
    else:
        num_inference_steps = int(num_inference_steps_cfg)
    image, proprio, imgs = _obs_to_model_input(
        obs,
        cfg=cfg,
        processor=processor,
        width=input_w,
        height=input_h,
        device=model_device,
        dtype=model.torch_dtype,
    )
    selected_subtask = None
    predicted_subtask_id = None
    effective_task_description = _resolve_task_description_for_policy_step(
        cfg=cfg,
        policy_step_idx=policy_step_idx,
    )
    if effective_task_description is None:
        effective_task_description = task_description
    elif effective_task_description != task_description:
        logging.info(
            "Replan %d policy_step=%d switched task_description: %s",
            replan_call_idx,
            int(policy_step_idx),
            effective_task_description,
        )

    if vlm_router is not None:
        if task_subtask_candidates is None or len(task_subtask_candidates) == 0:
            raise ValueError(
                "VLM subtask routing is enabled but no candidates were provided for current task."
            )
        predicted_subtask_id, selected_subtask = vlm_router.predict_subtask_id(
            task=effective_task_description,
            candidates=task_subtask_candidates,
            obs_images=imgs,
        )
        logging.info(
            "Replan %d VLM selected subtask_id=%d subtask=%s",
            replan_call_idx,
            int(predicted_subtask_id),
            selected_subtask,
        )
    else:
        selected_subtask_id = _resolve_subtask_id_for_policy_step(
            cfg=cfg,
            policy_step_idx=policy_step_idx,
        )
        if selected_subtask_id is not None:
            if task_subtask_candidates is None or len(task_subtask_candidates) == 0:
                raise ValueError(
                    "A fixed/scheduled subtask id was set but no candidates were provided for current task."
                )
            if selected_subtask_id < 0 or selected_subtask_id >= len(task_subtask_candidates):
                raise ValueError(
                    f"Selected subtask_id={selected_subtask_id} out of range for "
                    f"{len(task_subtask_candidates)} candidates."
                )
            predicted_subtask_id = selected_subtask_id
            selected_subtask = task_subtask_candidates[selected_subtask_id]
            logging.info(
                "Replan %d policy_step=%d selected subtask_id=%d subtask=%s",
                replan_call_idx,
                int(policy_step_idx),
                selected_subtask_id,
                selected_subtask,
            )
    prompt = _resolve_infer_prompt(
        task_description=effective_task_description,
        cfg=cfg,
        policy_step_idx=policy_step_idx,
        subtask_override=selected_subtask,
    )

    compare_joint_action_diff = _is_compare_joint_action_diff_enabled(cfg)
    chunk_seed = _resolve_chunk_inference_seed(cfg, replan_call_idx)
    infer_kwargs = {
        "prompt": prompt,
        "input_image": image,
        "action_horizon": action_horizon,
        "negative_prompt": str(cfg.EVALUATION.get("negative_prompt", "")),
        "text_cfg_scale": float(cfg.EVALUATION.get("text_cfg_scale", 1.0)),
        "num_inference_steps": num_inference_steps,
        "proprio": proprio,
        "sigma_shift": (
            None
            if cfg.EVALUATION.get("sigma_shift") is None
            else float(cfg.EVALUATION.get("sigma_shift"))
        ),
        "seed": chunk_seed,
        "rand_device": str(cfg.EVALUATION.get("rand_device", "cpu")),
        "tiled": bool(cfg.EVALUATION.get("tiled", False)),
    }
    if vlm_router is not None:
        if str(prompt).strip() == "":
            raise ValueError(
                "VLM routing produced empty instruction prompt. "
                "Please use a text_condition_mode that keeps prompt text (e.g. full)."
            )
        context, context_mask = _load_cached_text_context(prompt=prompt, cfg=cfg)
        infer_kwargs["prompt"] = None
        infer_kwargs["context"] = context
        infer_kwargs["context_mask"] = context_mask
    if "num_video_frames" in inspect.signature(model.infer_action).parameters:
        infer_kwargs["num_video_frames"] = _get_num_video_frames(cfg)

    replan_steps = int(cfg.EVALUATION.get("replan_steps", 5))
    predicted_future_frames = None
    action_diff_record: Optional[dict[str, Any]] = None

    branch_actions: Optional[dict[str, np.ndarray]] = None
    vlm_route_record: Optional[dict[str, Any]] = None
    if vlm_router is not None:
        vlm_route_record = {
            "replan_idx": int(replan_call_idx),
            "policy_step_idx": int(policy_step_idx),
            "base_task_description": str(task_description),
            "task_description": str(effective_task_description),
            "pred_subtask_id": int(predicted_subtask_id),
            "pred_subtask": str(selected_subtask),
            "instruction_prompt": prompt,
            "num_candidates": int(len(task_subtask_candidates or [])),
        }
    pred_for_mode_log: Optional[dict[str, Any]] = None
    fallback_mode_for_log = "action_only"
    with torch.no_grad():
        aux_route_use_joint = _predict_aux_routing(
            model=model,
            prompt=prompt,
            image=image,
            proprio=proprio,
            cfg=cfg,
            replan_call_idx=replan_call_idx,
        )
        if aux_route_use_joint is not None:
            if aux_route_use_joint:
                joint_kwargs = dict(infer_kwargs)
                joint_kwargs["num_video_frames"] = _get_num_video_frames(cfg)
                pred = model.infer_joint(**joint_kwargs, test_action_with_infer_action=False)
                pred_for_mode_log = pred
                fallback_mode_for_log = "joint"
                if bool(cfg.EVALUATION.get("visualize_future_video", False)):
                    predicted_future_frames = _select_predicted_future_frames(pred["video"], cfg)
                action = _postprocess_action_for_env(pred["action"], processor, cfg)
            else:
                pred = model.infer_action(**infer_kwargs)
                pred_for_mode_log = pred
                fallback_mode_for_log = "action_only"
                action = _postprocess_action_for_env(pred["action"], processor, cfg)
        elif compare_joint_action_diff:
            action_only_pred = model.infer_action(**infer_kwargs)
            joint_kwargs = dict(infer_kwargs)
            joint_kwargs["num_video_frames"] = _get_num_video_frames(cfg)
            joint_pred = model.infer_joint(
                **joint_kwargs,
                test_action_with_infer_action=False,
            )
            action_only = _postprocess_action_for_env(action_only_pred["action"], processor, cfg)
            joint_action = _postprocess_action_for_env(joint_pred["action"], processor, cfg)
            branch_actions = {"joint": joint_action, "action_only": action_only}
            diff_metrics = _compute_action_diff_metrics(joint_action, action_only, replan_steps)
            per_step_max_abs, per_step_l2 = _compute_action_diff_per_step(
                joint_action=joint_action,
                action_only=action_only,
                replan_steps=replan_steps,
            )
            action_diff_record = {
                "replan_idx": int(replan_call_idx),
                "executed_with_joint": bool(execute_joint_action),
                "per_step_max_abs": per_step_max_abs,
                "per_step_l2": per_step_l2,
                **diff_metrics,
            }
            logging.info(
                "Replan %d joint vs action-only diff: max_abs=%.6f mean_abs=%.6f mean_l2=%.6f max_l2=%.6f",
                replan_call_idx,
                diff_metrics["max_abs_diff"],
                diff_metrics["mean_abs_diff"],
                diff_metrics["mean_l2"],
                diff_metrics["max_l2"],
            )
            action = joint_action if execute_joint_action else action_only
            pred_for_mode_log = joint_pred if execute_joint_action else action_only_pred
            fallback_mode_for_log = "joint" if execute_joint_action else "action_only"
            if bool(cfg.EVALUATION.get("visualize_future_video", False)) and execute_joint_action:
                predicted_future_frames = _select_predicted_future_frames(joint_pred["video"], cfg)
        elif _should_use_joint_infer(cfg, replan_call_idx):
            joint_kwargs = dict(infer_kwargs)
            joint_kwargs["num_video_frames"] = _get_num_video_frames(cfg)
            pred = model.infer_joint(**joint_kwargs, test_action_with_infer_action=False)
            pred_for_mode_log = pred
            fallback_mode_for_log = "joint"
            predicted_future_frames = _select_predicted_future_frames(pred["video"], cfg)
            action = _postprocess_action_for_env(pred["action"], processor, cfg)
        else:
            pred = model.infer_action(**infer_kwargs)
            pred_for_mode_log = pred
            fallback_mode_for_log = "action_only"
            action = _postprocess_action_for_env(pred["action"], processor, cfg)
        _log_chunk_inference_mode(
            pred_for_mode_log,
            replan_call_idx=replan_call_idx,
            policy_step_idx=policy_step_idx,
            fallback_mode=fallback_mode_for_log,
        )

    return action, imgs, predicted_future_frames, action_diff_record, branch_actions, vlm_route_record


def _execute_action_chunk_shadow(
    env,
    start_state: np.ndarray,
    actions: np.ndarray,
    replan_steps: int,
) -> tuple[list[dict[str, Any]], bool]:
    """Execute one action chunk in env from a snapshot, then restore snapshot."""
    env_chain = []
    node = env
    while True:
        env_chain.append(node)
        if not hasattr(node, "env"):
            break
        node = node.env

    # Save wrapper-chain termination bookkeeping so shadow rollout
    # does not leak state into the main rollout.
    done_backup: list[tuple[Any, bool]] = []
    timestep_backup: list[tuple[Any, int]] = []
    for wrapped in env_chain:
        if hasattr(wrapped, "done"):
            done_backup.append((wrapped, bool(wrapped.done)))
            wrapped.done = False
        if hasattr(wrapped, "timestep"):
            timestep_backup.append((wrapped, int(wrapped.timestep)))

    obs = env.regenerate_obs_from_state(start_state)
    for wrapped, _ in done_backup:
        wrapped.done = False

    clip_frames: list[dict[str, Any]] = [get_libero_image(obs).copy()]
    done = False
    for action in actions[:replan_steps]:
        try:
            obs, _, done, _ = env.step(action.tolist())
        except ValueError as exc:
            if "terminated episode" in str(exc):
                logging.warning("Shadow rollout skipped because env is marked terminated.")
                done = True
                break
            raise
        clip_frames.append(get_libero_image(obs).copy())
        if done:
            break
    env.regenerate_obs_from_state(start_state)
    for wrapped, done_value in done_backup:
        wrapped.done = bool(done_value)
    for wrapped, step_value in timestep_backup:
        wrapped.timestep = int(step_value)
    return clip_frames, bool(done)


def _get_max_steps(task_suite_name: str) -> int:
    suite_steps = {
        "libero_spatial": 400,
        "libero_object": 400,
        "libero_goal": 400,
        "libero_10": 700,
        "libero_90": 700,
    }
    if task_suite_name not in suite_steps:
        raise ValueError(f"Unknown task suite: {task_suite_name}")
    return suite_steps[task_suite_name]


def _resolve_max_steps(cfg: DictConfig) -> int:
    max_steps = cfg.EVALUATION.get("max_steps", None)
    if max_steps is not None:
        max_steps = int(max_steps)
        if max_steps <= 0:
            raise ValueError(f"EVALUATION.max_steps must be positive, got {max_steps}")
        return max_steps
    return _get_max_steps(cfg.EVALUATION.task_suite_name)


def run_single_episode(
    env,
    initial_state,
    task_description: str,
    model: torch.nn.Module,
    processor: FastWAMProcessor,
    cfg: DictConfig,
    episode_idx: int,
    *,
    action_horizon: int,
    input_w: int,
    input_h: int,
    model_device: str,
    vlm_router: Optional[VLMSubtaskRouter] = None,
    task_subtask_candidates: Optional[list[str]] = None,
) -> tuple[
    bool,
    list,
    list[dict[str, Any]],
    Optional[float],
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
]:
    max_steps = _resolve_max_steps(cfg)
    replan_steps = int(cfg.EVALUATION.get("replan_steps", 5))
    num_steps_wait = int(cfg.EVALUATION.get("num_steps_wait", 5))
    use_action_ensembler = bool(cfg.EVALUATION.get("use_action_ensembler", False))
    visualize_future_video = bool(cfg.EVALUATION.get("visualize_future_video", False))
    compare_joint_action_diff = _is_compare_joint_action_diff_enabled(cfg)
    execute_both_action_chunks = bool(cfg.EVALUATION.get("execute_both_actions_each_chunk", False))
    record_policy_actions = bool(cfg.EVALUATION.get("record_policy_actions", False))
    capture_steps = set(_get_future_frame_capture_steps(cfg)[1:])

    env.reset()
    obs = env.set_init_state(initial_state)
    if use_action_ensembler:
        ensembler = ActionEnsembler()
        ensembler.reset()

    replay_images = []
    predicted_future_video_clips: list[dict[str, Any]] = []
    episode_future_clip_psnr: list[float] = []
    action_diff_records: list[dict[str, Any]] = []
    dual_branch_clips: list[dict[str, Any]] = []
    pending_dual_branch_by_replan: dict[int, dict[str, Any]] = {}
    pending_actions: list[list[float]] = []
    executed_policy_actions: list[dict[str, Any]] = []
    vlm_route_records: list[dict[str, Any]] = []
    current_predicted_future_clip: Optional[dict[str, Any]] = None
    current_executed_branch_clip: Optional[dict[str, Any]] = None
    current_replan_step = 0
    replan_call_idx = -1

    t = 0
    done = False
    pbar = tqdm(total=max_steps + num_steps_wait, desc=f"Episode {episode_idx + 1}")
    while t < max_steps + num_steps_wait:
        pbar.update(1)
        if t < num_steps_wait:
            obs, _, done, _ = env.step(get_libero_dummy_action())
            t += 1
            continue

        if len(pending_actions) == 0:
            replan_call_idx += 1
            execute_joint_action = _should_execute_joint_action(cfg, replan_call_idx)
            (
                action_chunk,
                imgs,
                predicted_future_frames,
                action_diff_record,
                branch_actions,
                vlm_route_record,
            ) = _predict_action_chunk(
                obs=obs,
                task_description=task_description,
                model=model,
                processor=processor,
                cfg=cfg,
                action_horizon=action_horizon,
                input_w=input_w,
                input_h=input_h,
                model_device=model_device,
                execute_joint_action=execute_joint_action,
                replan_call_idx=replan_call_idx,
                policy_step_idx=max(0, t - num_steps_wait),
                vlm_router=vlm_router,
                task_subtask_candidates=task_subtask_candidates,
            )
            if vlm_route_record is not None:
                vlm_route_records.append(vlm_route_record)
            if action_diff_record is not None:
                action_diff_records.append(action_diff_record)
                if execute_both_action_chunks or bool(cfg.EVALUATION.get("log_action_diff_per_step", False)):
                    per_step_max_abs = action_diff_record.get("per_step_max_abs", [])
                    per_step_l2 = action_diff_record.get("per_step_l2", [])
                    for step_idx, (step_max_abs, step_l2) in enumerate(zip(per_step_max_abs, per_step_l2)):
                        logging.info(
                            "Replan %d step %d diff: max_abs=%.6f l2=%.6f",
                            replan_call_idx,
                            step_idx,
                            float(step_max_abs),
                            float(step_l2),
                        )
            if execute_both_action_chunks and branch_actions is not None:
                start_state = env.get_sim_state()
                selected_key = "joint" if execute_joint_action else "action_only"
                shadow_key = "action_only" if execute_joint_action else "joint"
                shadow_frames, shadow_done = _execute_action_chunk_shadow(
                    env=env,
                    start_state=start_state,
                    actions=branch_actions[shadow_key],
                    replan_steps=replan_steps,
                )
                record = pending_dual_branch_by_replan.setdefault(
                    int(replan_call_idx),
                    {
                        "replan_idx": int(replan_call_idx),
                        "per_step_max_abs": (
                            action_diff_record.get("per_step_max_abs", []) if action_diff_record is not None else []
                        ),
                        "per_step_l2": action_diff_record.get("per_step_l2", []) if action_diff_record is not None else [],
                    },
                )
                record[f"{shadow_key}_frames"] = shadow_frames
                record[f"{shadow_key}_done"] = bool(shadow_done)
                # Ensure main trajectory continues from the untouched snapshot.
                obs = env.regenerate_obs_from_state(start_state)
                current_executed_branch_clip = {
                    "replan_idx": int(replan_call_idx),
                    "branch": selected_key,
                    "frames": [imgs.copy()],
                    "done": False,
                }
            else:
                current_executed_branch_clip = None
            if predicted_future_frames is not None:
                current_predicted_future_clip = {
                    "replan_idx": replan_call_idx,
                    "gt_frames": [imgs.copy()],
                    "pred_frames": predicted_future_frames,
                }
            else:
                current_predicted_future_clip = None
            current_replan_step = 0
            if use_action_ensembler:
                ensembler.add_actions(action_chunk, t)
                pending_actions = [ensembler.get_action(ts).tolist() for ts in range(t, t + replan_steps)]
            else:
                pending_actions = action_chunk[:replan_steps].tolist()
            replay_images.append(imgs.copy())
        else:
            imgs = get_libero_image(obs)
            replay_images.append(imgs.copy())

        current_action = pending_actions.pop(0)
        if record_policy_actions:
            executed_policy_actions.append(
                {
                    "frame_idx": int(max(0, t - num_steps_wait)),
                    "timestep": int(t),
                    "task_description": str(
                        _resolve_task_description_for_policy_step(
                            cfg=cfg,
                            policy_step_idx=max(0, t - num_steps_wait),
                        )
                        or task_description
                    ),
                    "action": [float(x) for x in current_action],
                }
            )
        obs, _, done, _ = env.step(current_action)
        if current_executed_branch_clip is not None:
            current_executed_branch_clip["frames"].append(get_libero_image(obs).copy())
            current_executed_branch_clip["done"] = bool(done)
            if done or len(pending_actions) == 0:
                replan_idx = int(current_executed_branch_clip["replan_idx"])
                branch_key = str(current_executed_branch_clip["branch"])
                record = pending_dual_branch_by_replan.setdefault(
                    replan_idx,
                    {"replan_idx": replan_idx, "per_step_max_abs": [], "per_step_l2": []},
                )
                record[f"{branch_key}_frames"] = current_executed_branch_clip["frames"]
                record[f"{branch_key}_done"] = bool(current_executed_branch_clip["done"])
                if "joint_frames" in record and "action_only_frames" in record:
                    dual_branch_clips.append(record)
                    pending_dual_branch_by_replan.pop(replan_idx, None)
                current_executed_branch_clip = None
        if visualize_future_video and current_predicted_future_clip is not None:
            current_replan_step += 1
            if current_replan_step in capture_steps:
                current_predicted_future_clip["gt_frames"].append(get_libero_image(obs))
            if done or len(pending_actions) == 0:
                expected_frame_count = 1 + sum(
                    1 for capture_step in capture_steps if capture_step <= current_replan_step
                )
                gt_len = len(current_predicted_future_clip["gt_frames"])
                pred_len = len(current_predicted_future_clip["pred_frames"])
                assert gt_len == expected_frame_count, (
                    "GT future frames do not match expected capture count: "
                    f"gt_len={gt_len} expected={expected_frame_count} "
                    f"episode={episode_idx} replan={current_predicted_future_clip['replan_idx']} "
                    f"current_replan_step={current_replan_step} capture_steps={sorted(capture_steps)}."
                )
                assert pred_len >= expected_frame_count, (
                    "Predicted future frames shorter than expected capture count: "
                    f"pred_len={pred_len} expected={expected_frame_count} "
                    f"episode={episode_idx} replan={current_predicted_future_clip['replan_idx']}."
                )
                if pred_len != expected_frame_count:
                    logging.info(
                        "Align predicted clip length to executed steps: "
                        "episode=%s replan=%s done=%s expected=%s pred_full=%s",
                        episode_idx,
                        current_predicted_future_clip["replan_idx"],
                        done,
                        expected_frame_count,
                        pred_len,
                    )
                current_predicted_future_clip["pred_frames"] = current_predicted_future_clip["pred_frames"][
                    :expected_frame_count
                ]
                assert len(current_predicted_future_clip["gt_frames"]) == len(
                    current_predicted_future_clip["pred_frames"]
                ), (
                    "GT/pred frame count mismatch after alignment: "
                    f"len(gt_frames)={len(current_predicted_future_clip['gt_frames'])} "
                    f"len(pred_frames)={len(current_predicted_future_clip['pred_frames'])} "
                    f"episode={episode_idx} replan={current_predicted_future_clip['replan_idx']}."
                )
                clip_psnr = _compute_clip_mean_psnr(
                    current_predicted_future_clip["gt_frames"],
                    current_predicted_future_clip["pred_frames"],
                )
                if clip_psnr is not None:
                    episode_future_clip_psnr.append(clip_psnr)
                predicted_future_video_clips.append(current_predicted_future_clip)
                current_predicted_future_clip = None
        if done:
            break
        t += 1
    pbar.close()

    episode_mean_psnr = (
        float(np.mean(episode_future_clip_psnr)) if len(episode_future_clip_psnr) > 0 else None
    )
    if compare_joint_action_diff and len(action_diff_records) > 0:
        episode_max_abs = [float(x["max_abs_diff"]) for x in action_diff_records]
        logging.info(
            "Episode %d joint vs action-only diff summary: chunks=%d mean_max_abs=%.6f max_max_abs=%.6f",
            episode_idx,
            len(action_diff_records),
            float(np.mean(episode_max_abs)),
            float(np.max(episode_max_abs)),
        )
    return (
        bool(done),
        replay_images,
        predicted_future_video_clips,
        episode_mean_psnr,
        action_diff_records,
        dual_branch_clips,
        executed_policy_actions,
        vlm_route_records,
    )


def run_single_task(
    task,
    initial_states,
    model: torch.nn.Module,
    processor: FastWAMProcessor,
    cfg: DictConfig,
    video_dir: Path,
    predicted_video_dir: Path,
    *,
    action_horizon: int,
    input_w: int,
    input_h: int,
    model_device: str,
    vlm_router: Optional[VLMSubtaskRouter] = None,
    vlm_task_to_candidates: Optional[dict[str, list[str]]] = None,
) -> dict:
    env, task_description = get_libero_env(task, LIBERO_ENV_RESOLUTION, cfg.get("seed"))
    original_task_description = task_description
    task_description_override = cfg.EVALUATION.get("task_description_override", None)
    if task_description_override is not None and str(task_description_override).strip() != "":
        task_description = str(task_description_override)
        logging.info(
            "Overriding task_description for zero-shot generalization: original=%r override=%r",
            original_task_description,
            task_description,
        )
    visualize_future_video = bool(cfg.EVALUATION.get("visualize_future_video", False))
    results = {
        "successes": 0,
        "failure_episodes": [],
        "success_episodes": [],
        "task_description": task_description,
        "original_task_description": original_task_description,
        "task_description_override": (
            None if task_description_override is None else str(task_description_override)
        ),
    }
    if visualize_future_video:
        results["episode_future_video_psnr"] = []
        results["future_video_psnr_mean"] = None
    compare_joint_action_diff = _is_compare_joint_action_diff_enabled(cfg)
    record_policy_actions = bool(cfg.EVALUATION.get("record_policy_actions", False))
    if compare_joint_action_diff:
        results["joint_action_diff"] = {
            "per_trial": [],
            "overall_mean_max_abs_diff": None,
            "overall_mean_mean_l2": None,
        }
    execute_both_action_chunks = bool(cfg.EVALUATION.get("execute_both_actions_each_chunk", False))
    if execute_both_action_chunks:
        results["dual_action_chunk_rollouts"] = {"per_trial": []}
    if record_policy_actions:
        results["policy_actions_per_trial"] = []
    vlm_enabled = vlm_router is not None
    fixed_subtask_id_cfg = cfg.EVALUATION.get("fixed_subtask_id", None)
    fixed_subtask_id = None if fixed_subtask_id_cfg is None else int(fixed_subtask_id_cfg)
    subtask_schedule = _parse_subtask_frame_schedule(
        cfg.EVALUATION.get("subtask_frame_schedule", None)
    )
    task_description_schedule = _parse_task_description_frame_schedule(
        cfg.EVALUATION.get("task_description_frame_schedule", None)
    )
    if task_description_schedule:
        results["task_description_frame_schedule"] = {
            "enabled": True,
            "schedule": [
                {
                    "frame": int(frame),
                    "task_description": str(scheduled_task_description),
                }
                for frame, scheduled_task_description in task_description_schedule
            ],
        }
        logging.info(
            "Scheduled task_description selection: %s",
            results["task_description_frame_schedule"]["schedule"],
        )
    subtask_candidates_enabled = vlm_enabled or fixed_subtask_id is not None or bool(subtask_schedule)
    task_subtask_candidates: Optional[list[str]] = None
    if subtask_candidates_enabled:
        if vlm_task_to_candidates is None:
            raise ValueError("Subtask candidate selection enabled but candidate map is missing.")
        override_subtask_candidates = _parse_subtask_candidates_override(cfg)
        if override_subtask_candidates is not None:
            task_subtask_candidates = override_subtask_candidates
        else:
            task_subtask_candidates = vlm_task_to_candidates.get(task_description, None)
        if task_subtask_candidates is None or len(task_subtask_candidates) == 0:
            raise ValueError(
                f"No subtask candidates found for task: {task_description}"
            )
        if fixed_subtask_id is not None:
            if fixed_subtask_id < 0 or fixed_subtask_id >= len(task_subtask_candidates):
                raise ValueError(
                    f"EVALUATION.fixed_subtask_id={fixed_subtask_id} out of range for "
                    f"{len(task_subtask_candidates)} candidates on task: {task_description}"
                )
            results["fixed_subtask"] = {
                "enabled": True,
                "selected_subtask_id": int(fixed_subtask_id),
                "selected_subtask": str(task_subtask_candidates[fixed_subtask_id]),
                "num_candidates": int(len(task_subtask_candidates)),
                "candidates": [str(x) for x in task_subtask_candidates],
            }
            logging.info(
                "Fixed subtask selection for task `%s`: subtask_id=%d subtask=%s",
                task_description,
                fixed_subtask_id,
                task_subtask_candidates[fixed_subtask_id],
            )
        if subtask_schedule:
            for frame, subtask_id in subtask_schedule:
                if subtask_id < 0 or subtask_id >= len(task_subtask_candidates):
                    raise ValueError(
                        f"EVALUATION.subtask_frame_schedule has subtask_id={subtask_id} "
                        f"out of range for {len(task_subtask_candidates)} candidates on task: {task_description}"
                    )
            results["subtask_frame_schedule"] = {
                "enabled": True,
                "schedule": [
                    {
                        "frame": int(frame),
                        "subtask_id": int(subtask_id),
                        "subtask": str(task_subtask_candidates[subtask_id]),
                    }
                    for frame, subtask_id in subtask_schedule
                ],
                "num_candidates": int(len(task_subtask_candidates)),
                "candidates": [str(x) for x in task_subtask_candidates],
            }
            logging.info(
                "Scheduled subtask selection for task `%s`: %s",
                task_description,
                results["subtask_frame_schedule"]["schedule"],
            )
    if vlm_enabled:
        results["vlm_subtask_routing"] = {
            "enabled": True,
            "num_candidates": int(len(task_subtask_candidates)),
            "candidates": [str(x) for x in task_subtask_candidates],
            "per_trial": [],
        }

    for trial_idx in range(int(cfg.EVALUATION.num_trials)):
        (
            success,
            replay_images,
            predicted_future_video_clips,
            episode_mean_psnr,
            action_diff_records,
            dual_branch_clips,
            executed_policy_actions,
            vlm_route_records,
        ) = run_single_episode(
            env=env,
            initial_state=initial_states[trial_idx],
            task_description=task_description,
            model=model,
            processor=processor,
            cfg=cfg,
            episode_idx=trial_idx,
            action_horizon=action_horizon,
            input_w=input_w,
            input_h=input_h,
            model_device=model_device,
            vlm_router=vlm_router,
            task_subtask_candidates=task_subtask_candidates,
        )
        if success:
            results["successes"] += 1
            results["success_episodes"].append(trial_idx)
        else:
            results["failure_episodes"].append(trial_idx)
        if visualize_future_video:
            results["episode_future_video_psnr"].append(episode_mean_psnr)
        if compare_joint_action_diff:
            trial_max_abs = [float(x["max_abs_diff"]) for x in action_diff_records]
            trial_mean_l2 = [float(x["mean_l2"]) for x in action_diff_records]
            trial_summary = {
                "trial_idx": trial_idx,
                "per_replan": action_diff_records,
                "num_replans": len(action_diff_records),
                "mean_max_abs_diff": float(np.mean(trial_max_abs)) if trial_max_abs else None,
                "max_max_abs_diff": float(np.max(trial_max_abs)) if trial_max_abs else None,
                "mean_mean_l2": float(np.mean(trial_mean_l2)) if trial_mean_l2 else None,
            }
            results["joint_action_diff"]["per_trial"].append(trial_summary)
        if execute_both_action_chunks:
            results["dual_action_chunk_rollouts"]["per_trial"].append(
                {
                    "trial_idx": int(trial_idx),
                    "num_clips": int(len(dual_branch_clips)),
                }
            )
        video_fps = float(cfg.EVALUATION.get("video_fps", 5))
        prediction_video_fps = float(cfg.EVALUATION.get("prediction_video_fps", 5))
        dual_action_chunk_video_fps = float(
            cfg.EVALUATION.get("dual_action_chunk_video_fps", 5)
        )
        if record_policy_actions:
            results["policy_actions_per_trial"].append(
                {
                    "trial_idx": int(trial_idx),
                    "success": bool(success),
                    "num_frames": int(len(replay_images)),
                    "num_actions": int(len(executed_policy_actions)),
                    "video_fps": float(video_fps),
                    "actions": [record["action"] for record in executed_policy_actions],
                    "action_records": executed_policy_actions,
                }
            )
        if vlm_enabled:
            results["vlm_subtask_routing"]["per_trial"].append(
                {
                    "trial_idx": int(trial_idx),
                    "num_replans": int(len(vlm_route_records)),
                    "replans": vlm_route_records,
                }
            )

        save_rollout_video(
            video_dir,
            replay_images,
            f"task{cfg.EVALUATION.task_id}_trial{trial_idx}",
            success=success,
            task_description=task_description,
            fps=video_fps,
        )
        if visualize_future_video:
            if len(predicted_future_video_clips) == 0:
                logging.warning(
                    "No predicted future frames collected for task %s trial %s.",
                    cfg.EVALUATION.task_id,
                    trial_idx,
                )
            else:
                all_gt_frames = []
                all_pred_frames = []
                for clip in predicted_future_video_clips:
                    all_gt_frames.extend(clip["gt_frames"])
                    all_pred_frames.extend(clip["pred_frames"])
                    save_prediction_video(
                        predicted_video_dir,
                        clip["gt_frames"],
                        clip["pred_frames"],
                        f"task{cfg.EVALUATION.task_id}_trial{trial_idx}",
                        clip["replan_idx"],
                        success=success,
                        task_description=task_description,
                        fps=prediction_video_fps,
                    )
                save_prediction_video(
                    predicted_video_dir,
                    all_gt_frames,
                    all_pred_frames,
                    f"task{cfg.EVALUATION.task_id}_trial{trial_idx}",
                    "all",
                    success=success,
                    task_description=task_description,
                    fps=prediction_video_fps,
                )
        if execute_both_action_chunks:
            dual_rollout_dir = predicted_video_dir / "dual_action_chunk_rollouts"
            dual_rollout_dir.mkdir(parents=True, exist_ok=True)
            save_images = bool(cfg.EVALUATION.get("save_dual_action_chunk_images", False))
            if save_images:
                dual_images_dir = predicted_video_dir / "dual_action_chunk_images"
                dual_images_dir.mkdir(parents=True, exist_ok=True)
            diff_thresh_cfg = cfg.EVALUATION.get("dual_image_diff_threshold", None)
            diff_threshold = float(diff_thresh_cfg) if diff_thresh_cfg is not None else None
            context_frames_cfg = cfg.EVALUATION.get("dual_image_context_frames", 2)
            for clip in dual_branch_clips:
                # If threshold is set, skip chunks where no step exceeds it
                chunk_max_abs = clip.get("per_step_max_abs", [])
                if diff_threshold is not None and chunk_max_abs:
                    if max(float(v) for v in chunk_max_abs) < diff_threshold:
                        continue

                save_dual_action_chunk_video(
                    rollout_dir=str(dual_rollout_dir),
                    joint_frames=clip["joint_frames"],
                    action_only_frames=clip["action_only_frames"],
                    idx=f"task{cfg.EVALUATION.task_id}_trial{trial_idx}",
                    replan_idx=int(clip["replan_idx"]),
                    success=bool(clip.get("joint_done", False) or clip.get("action_only_done", False)),
                    task_description=task_description,
                    per_step_max_abs=chunk_max_abs,
                    per_step_l2=clip.get("per_step_l2", []),
                    fps=dual_action_chunk_video_fps,
                )
                if save_images:
                    save_dual_action_chunk_images(
                        rollout_dir=str(dual_images_dir),
                        joint_frames=clip["joint_frames"],
                        action_only_frames=clip["action_only_frames"],
                        idx=f"task{cfg.EVALUATION.task_id}_trial{trial_idx}",
                        replan_idx=int(clip["replan_idx"]),
                        task_description=task_description,
                        per_step_max_abs=chunk_max_abs,
                        per_step_l2=clip.get("per_step_l2", []),
                        diff_threshold=diff_threshold,
                        context_frames=int(context_frames_cfg),
                    )

    if visualize_future_video:
        valid_episode_psnr = [x for x in results["episode_future_video_psnr"] if x is not None]
        if len(valid_episode_psnr) > 0:
            results["future_video_psnr_mean"] = float(np.mean(valid_episode_psnr))
    if compare_joint_action_diff:
        trial_max_abs_means = [
            x["mean_max_abs_diff"]
            for x in results["joint_action_diff"]["per_trial"]
            if x["mean_max_abs_diff"] is not None
        ]
        trial_mean_l2_means = [
            x["mean_mean_l2"]
            for x in results["joint_action_diff"]["per_trial"]
            if x["mean_mean_l2"] is not None
        ]
        if len(trial_max_abs_means) > 0:
            results["joint_action_diff"]["overall_mean_max_abs_diff"] = float(np.mean(trial_max_abs_means))
        if len(trial_mean_l2_means) > 0:
            results["joint_action_diff"]["overall_mean_mean_l2"] = float(np.mean(trial_mean_l2_means))
    return results


@hydra.main(version_base="1.3", config_path="../../configs", config_name="sim_libero.yaml")
def eval_single_process(cfg: DictConfig):
    start_time = time.time()
    partial_state = PartialState()
    partial_state.config = cfg

    if cfg.get("seed") is not None:
        set_global_seed(int(cfg.seed), get_worker_init_fn=False)

    if cfg.ckpt is None:
        raise ValueError("cfg.ckpt must not be None.")
    _validate_visualize_future_video_cfg(cfg)
    _validate_compare_joint_action_diff_cfg(cfg)
    if _is_compare_joint_action_diff_enabled(cfg):
        execute_from = cfg.EVALUATION.get("execute_action_from", None)
        if execute_from is None:
            execute_desc = "joint (default while comparing)"
        else:
            execute_desc = str(execute_from)
        logging.info(
            "Action diff comparison: every replan runs infer_joint + infer_action (same seed); "
            "simulator executes action from: %s.",
            execute_desc,
        )
    if bool(cfg.EVALUATION.get("execute_both_actions_each_chunk", False)):
        logging.info(
            "Dual action chunk execution enabled: for each replan, the non-selected branch "
            "is shadow-executed from the same snapshot and saved as a rollout clip."
        )
    joint_schedule = _resolve_joint_infer_schedule(cfg)
    if joint_schedule is not None:
        joint_chunks, action_only_chunks = joint_schedule
        if action_only_chunks == 0:
            logging.info(
                "Joint infer schedule: every replan uses infer_joint (video+action)."
            )
        else:
            logging.info(
                "Joint infer schedule: %d infer_joint chunk(s) then %d infer_action-only chunk(s), repeating.",
                joint_chunks,
                action_only_chunks,
            )

    env_num = int(cfg.EVALUATION.get("env_num", 1))
    if env_num != 1:
        raise ValueError(
            "Only env_num=1 is supported in eval_libero_single.py. "
            "Use run_libero_manager/run_libero_parallel_test.sh for multi-GPU task parallelism."
        )

    model_device = _resolve_eval_device(cfg)
    model_dtype = _mixed_precision_to_model_dtype(cfg.get("mixed_precision", "bf16"))
    model = instantiate(cfg.model, model_dtype=model_dtype, device=model_device)
    _load_model_checkpoint(model, str(cfg.ckpt))
    model = model.to(model_device).eval()

    dataset_stats_path = _resolve_dataset_stats_path(cfg)
    dataset_stats = load_dataset_stats_from_json(str(dataset_stats_path))
    processor: FastWAMProcessor = instantiate(cfg.data.train.processor).eval()
    processor.set_normalizer_from_stats(dataset_stats)
    logging.info("Using dataset stats: %s", dataset_stats_path)

    action_horizon_cfg = cfg.EVALUATION.get("action_horizon", None)
    if action_horizon_cfg is None:
        action_horizon = int(cfg.data.train.num_frames) - 1
    else:
        action_horizon = int(action_horizon_cfg)
    if action_horizon <= 0:
        raise ValueError(f"EVALUATION.action_horizon must be positive, got {action_horizon}")

    video_size = cfg.data.train.get("video_size", [224, 224])
    if len(video_size) != 2:
        raise ValueError(f"data.train.video_size must be [H, W], got {video_size}")
    input_h = int(video_size[0])
    input_w = int(video_size[1])
    concat_multi_camera = cfg.data.train.get("concat_multi_camera", None)
    shape_meta_images = [meta["shape"] for meta in processor.shape_meta["images"]]

    local_log_dir = Path(cfg.EVALUATION.output_dir)
    local_log_dir.mkdir(parents=True, exist_ok=True)
    video_dir = local_log_dir / cfg.EVALUATION.task_suite_name / "videos"
    video_dir.mkdir(parents=True, exist_ok=True)
    predicted_video_dir = local_log_dir / cfg.EVALUATION.task_suite_name / "predicted_videos"
    if bool(cfg.EVALUATION.get("visualize_future_video", False)):
        predicted_video_dir.mkdir(parents=True, exist_ok=True)

    benchmark_dict = benchmark.get_benchmark_dict()
    task_suite = benchmark_dict[cfg.EVALUATION.task_suite_name]()
    task = task_suite.get_task(cfg.EVALUATION.task_id)
    initial_states = task_suite.get_task_init_states(cfg.EVALUATION.task_id)

    while len(initial_states) < int(cfg.EVALUATION.num_trials):
        initial_states.extend(initial_states[: (int(cfg.EVALUATION.num_trials) - len(initial_states))])

    results = {
        "task_suite": cfg.EVALUATION.task_suite_name,
        "task_id": cfg.EVALUATION.task_id,
        "task_description": None,
        "successes": 0,
        "total_episodes": int(cfg.EVALUATION.num_trials),
        "gpu_id": int(cfg.gpu_id),
        "success_episodes": [],
        "failure_episodes": [],
        "start_time": time.strftime("%Y-%m-%d %H:%M:%S"),
        "duration": 0,
    }

    logging.info("Running LIBERO evaluation with env_num=1")
    vlm_router, vlm_task_to_candidates = _build_vlm_router_if_enabled(cfg)
    vlm_task_to_candidates = _load_subtask_candidates_if_needed(cfg, vlm_task_to_candidates)
    task_results = run_single_task(
        task=task,
        initial_states=initial_states,
        model=model,
        processor=processor,
        cfg=cfg,
        video_dir=video_dir,
        predicted_video_dir=predicted_video_dir,
        action_horizon=action_horizon,
        input_w=input_w,
        input_h=input_h,
        model_device=model_device,
        vlm_router=vlm_router,
        vlm_task_to_candidates=vlm_task_to_candidates,
    )
    results.update(task_results)

    results["duration"] = time.time() - start_time
    output_dir = Path(cfg.EVALUATION.output_dir) / cfg.EVALUATION.task_suite_name
    output_dir.mkdir(parents=True, exist_ok=True)
    output_file = output_dir / f"gpu{cfg.gpu_id}_task{cfg.EVALUATION.task_id}_results.json"

    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=4, cls=NumpyEncoder)

    print(
        f"Task {cfg.EVALUATION.task_id} completed: "
        f"{results['successes']}/{cfg.EVALUATION.num_trials} successes"
    )
    if results.get("future_video_psnr_mean") is not None:
        print(f"Task {cfg.EVALUATION.task_id} future-video PSNR mean: {results['future_video_psnr_mean']:.4f}")
    joint_diff = results.get("joint_action_diff", {})
    if joint_diff.get("overall_mean_max_abs_diff") is not None:
        print(
            f"Task {cfg.EVALUATION.task_id} joint vs action-only mean max_abs diff: "
            f"{joint_diff['overall_mean_max_abs_diff']:.6f}"
        )
    if joint_diff.get("overall_mean_mean_l2") is not None:
        print(
            f"Task {cfg.EVALUATION.task_id} joint vs action-only mean L2 diff: "
            f"{joint_diff['overall_mean_mean_l2']:.6f}"
        )
    print(f"Time taken: {results['duration']:.2f} seconds")
    return results


if __name__ == "__main__":
    eval_single_process()
