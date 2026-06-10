import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from fastwam.datasets.lerobot.lerobot.lerobot_dataset import LeRobotDataset
from fastwam.datasets.lerobot.prompt_utils import DEFAULT_PROMPT_TEMPLATE, format_instruction_prompt
from fastwam.datasets.lerobot.utils.normalizer import load_dataset_stats_from_json


def _normalize_mixed_precision(mixed_precision: str) -> str:
    key = str(mixed_precision).strip().lower()
    if key not in {"no", "fp16", "bf16"}:
        raise ValueError(f"Unsupported mixed_precision={mixed_precision}, expected one of no/fp16/bf16")
    return key


def _mixed_precision_to_model_dtype(mixed_precision: str) -> torch.dtype:
    key = _normalize_mixed_precision(mixed_precision)
    if key == "no":
        return torch.float32
    if key == "fp16":
        return torch.float16
    return torch.bfloat16


def _resolve_dataset_stats_path(ckpt: Path, explicit: Optional[Path]) -> Path:
    if explicit is not None:
        p = explicit.expanduser().resolve()
        if p.exists():
            return p
        raise FileNotFoundError(f"dataset stats not found: {p}")
    for parent in list(ckpt.expanduser().resolve().parents)[:6]:
        cand = parent / "dataset_stats.json"
        if cand.exists():
            return cand
    raise FileNotFoundError(
        "Failed to locate dataset_stats.json. Pass --dataset-stats-path explicitly."
    )


def _camera_lerobot_key(cam_key: str) -> str:
    if cam_key == "default":
        return "observation.images"
    return f"observation.images.{cam_key}"


def _center_crop_resize(image: np.ndarray, width: int, height: int) -> np.ndarray:
    pil = Image.fromarray(image)
    src_w, src_h = pil.size
    scale = max(width / src_w, height / src_h)
    resized = pil.resize((round(src_w * scale), round(src_h * scale)), resample=Image.BILINEAR)
    rw, rh = resized.size
    left = max((rw - width) // 2, 0)
    top = max((rh - height) // 2, 0)
    out = resized.crop((left, top, left + width, top + height))
    return np.asarray(out, dtype=np.uint8)


def _tensor_image_to_numpy_hwc(img: torch.Tensor) -> np.ndarray:
    # expected [1, C, H, W] or [C, H, W]
    if img.ndim == 4:
        img = img[0]
    if img.ndim != 3:
        raise ValueError(f"Expected image shape [C,H,W] or [1,C,H,W], got {tuple(img.shape)}")
    arr = img.detach().cpu().permute(1, 2, 0).numpy()
    if arr.dtype != np.uint8:
        if arr.max() <= 1.0:
            arr = np.clip(arr * 255.0, 0.0, 255.0).astype(np.uint8)
        else:
            arr = np.clip(arr, 0.0, 255.0).astype(np.uint8)
    return arr


def _build_input_image(
    first_item: dict,
    shape_meta_images: list[dict],
    concat_multi_camera: str,
    model_device: str,
    model_dtype: torch.dtype,
) -> torch.Tensor:
    resized = []
    for meta in shape_meta_images:
        cam_key = str(meta["key"])
        cam_lerobot_key = _camera_lerobot_key(cam_key)
        if cam_lerobot_key not in first_item:
            raise KeyError(f"Missing camera key in dataset item: {cam_lerobot_key}")
        arr = _tensor_image_to_numpy_hwc(first_item[cam_lerobot_key])
        _, h, w = meta["shape"]
        resized.append(_center_crop_resize(arr, width=int(w), height=int(h)))

    if len(resized) == 1:
        rgb = resized[0]
    elif len(resized) == 2:
        if concat_multi_camera == "horizontal":
            rgb = np.concatenate(resized, axis=1)
        elif concat_multi_camera == "vertical":
            rgb = np.concatenate(resized, axis=0)
        else:
            raise ValueError(f"Unsupported concat_multi_camera={concat_multi_camera}")
    else:
        raise ValueError(f"Only support 1 or 2 cameras, got {len(resized)}")

    x = torch.as_tensor(rgb, dtype=model_dtype, device=model_device).permute(2, 0, 1).unsqueeze(0)
    x = x * (2.0 / 255.0) - 1.0
    return x


def _normalize_proprio(
    processor,
    proprio: np.ndarray,
) -> torch.Tensor:
    state_meta = processor.shape_meta["state"]
    if len(state_meta) != 1:
        raise ValueError("Expected a single merged state key in shape_meta['state']")
    state_key = state_meta[0]["key"]
    batch = {"state": {state_key: torch.as_tensor(proprio, dtype=torch.float32).unsqueeze(0)}}
    batch = processor.action_state_transform(batch)
    batch = processor.normalizer.forward(batch)
    return batch["state"][state_key]


def _load_cached_text_context(prompt: str, cache_dir: Path, context_len: int, suffix: str) -> tuple[torch.Tensor, torch.Tensor]:
    cache_dir = cache_dir.expanduser().resolve()
    prompt_hash = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
    cache_path = cache_dir / f"{prompt_hash}.t5_len{int(context_len)}.{suffix}.pt"
    if not cache_path.exists():
        raise FileNotFoundError(f"Missing text cache file: {cache_path}")
    payload = torch.load(str(cache_path), map_location="cpu")
    return payload["context"], payload["mask"].bool()


def _build_text_cache_path(prompt: str, cache_dir: Path, context_len: int, suffix: str) -> tuple[str, Path]:
    prompt_hash = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
    path = cache_dir.expanduser().resolve() / f"{prompt_hash}.t5_len{int(context_len)}.{suffix}.pt"
    return prompt_hash, path


def _build_zero_text_context(context_len: int, text_dim: int) -> tuple[torch.Tensor, torch.Tensor]:
    context = torch.zeros((int(context_len), int(text_dim)), dtype=torch.float32)
    context_mask = torch.zeros((int(context_len),), dtype=torch.bool)
    return context, context_mask


def _denormalize_action(action: torch.Tensor, processor) -> np.ndarray:
    # action: [T, D] or [1, T, D]
    if action.ndim == 2:
        action = action.unsqueeze(0)
    if action.ndim != 3:
        raise ValueError(f"Expected action [B,T,D], got {tuple(action.shape)}")
    action_meta = processor.shape_meta["action"]
    if len(action_meta) != 1:
        raise ValueError("Expected a single merged action key in shape_meta['action']")
    action_key = action_meta[0]["key"]
    normalizer = processor.normalizer.normalizers["action"][action_key]
    denorm = normalizer.backward(action.to(torch.float32).cpu())
    return denorm.numpy()


def _select_subtask(episode_data: dict, fallback: Optional[str]) -> Optional[str]:
    if fallback is not None:
        return str(fallback)
    for key in ("annotation.current_subtask", "current_subtask", "subtask"):
        if key not in episode_data:
            continue
        value = episode_data[key]
        if isinstance(value, torch.Tensor):
            if value.numel() == 0:
                continue
            return str(value.reshape(-1)[0].item())
        if isinstance(value, np.ndarray):
            if value.size == 0:
                continue
            return str(value.reshape(-1)[0])
        if isinstance(value, (list, tuple)):
            if len(value) == 0:
                continue
            return str(value[0])
        return str(value)
    return None


def _load_episode_state_sequence(
    dataset: LeRobotDataset,
    episode_pos: int = 0,
    state_key: str = "observation.state",
) -> np.ndarray:
    start = int(dataset.episode_data_index["from"][episode_pos].item())
    end = int(dataset.episode_data_index["to"][episode_pos].item())
    if end <= start:
        raise ValueError(f"Invalid episode range: start={start}, end={end}")
    selected = dataset.hf_dataset.select(list(range(start, end)))
    if state_key not in selected.column_names:
        raise KeyError(f"Column `{state_key}` not found in dataset.")
    state_list = selected[state_key]
    if len(state_list) == 0:
        raise ValueError("Episode has empty observation.state.")
    first = state_list[0]
    if isinstance(first, torch.Tensor):
        arr = torch.stack(state_list).cpu().numpy()
    else:
        arr = np.asarray(state_list)
    if arr.ndim != 2:
        raise ValueError(f"Expected state sequence [T,D], got {arr.shape}")
    return arr.astype(np.float32, copy=False)


def _load_episode_subtask_hint(dataset: LeRobotDataset, episode_pos: int = 0) -> Optional[str]:
    start = int(dataset.episode_data_index["from"][episode_pos].item())
    end = int(dataset.episode_data_index["to"][episode_pos].item())
    selected = dataset.hf_dataset.select(list(range(start, end)))
    for key in ("annotation.current_subtask", "current_subtask", "subtask"):
        if key not in selected.column_names:
            continue
        values = selected[key]
        if len(values) == 0:
            continue
        val = values[0]
        if val is None:
            continue
        return str(val)
    return None


def _plot_single_xyz(xyz: np.ndarray, out_path: Path, title: str, color: str, end_label: str) -> None:
    try:
        import matplotlib.pyplot as plt
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "matplotlib is required for 3D trajectory visualization. "
            "Please install it first, e.g. `pip install matplotlib`."
        ) from exc

    fig = plt.figure(figsize=(8, 7))
    ax = fig.add_subplot(111, projection="3d")
    ax.plot(xyz[:, 0], xyz[:, 1], xyz[:, 2], label="Trajectory", linewidth=2.0, color=color)
    ax.scatter(xyz[0, 0], xyz[0, 1], xyz[0, 2], marker="o", color="green", label="Start")
    ax.scatter(xyz[-1, 0], xyz[-1, 1], xyz[-1, 2], marker="x", color=color, label=end_label)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_zlabel("z")
    ax.set_title(title)
    ax.legend(loc="best")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def _plot_action_dims_compare(
    gt_action: np.ndarray,
    pred_action: np.ndarray,
    out_path: Path,
    title: str,
) -> None:
    try:
        import matplotlib.pyplot as plt
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "matplotlib is required for action-dim visualization. "
            "Please install it first, e.g. `pip install matplotlib`."
        ) from exc

    if gt_action.ndim != 2 or pred_action.ndim != 2:
        raise ValueError(f"Expected [T,D], got {gt_action.shape} and {pred_action.shape}")
    steps = min(int(gt_action.shape[0]), int(pred_action.shape[0]))
    dims = min(int(gt_action.shape[1]), int(pred_action.shape[1]))
    gt = gt_action[:steps, :dims]
    pred = pred_action[:steps, :dims]
    x = np.arange(steps, dtype=np.int32)

    fig, axes = plt.subplots(4, 2, figsize=(14, 10), sharex=True)
    axes = axes.flatten()
    dim_names = ["dx", "dy", "dz", "droll", "dpitch", "dyaw", "gripper"]
    for d in range(8):
        ax = axes[d]
        if d < dims:
            dim_name = dim_names[d] if d < len(dim_names) else f"dim_{d}"
            ax.plot(x, gt[:, d], color="#1f77b4", linewidth=1.8, label="GT")
            ax.plot(x, pred[:, d], color="#d62728", linewidth=1.2, alpha=0.9, label="Pred")
            ax.set_title(dim_name)
            ax.grid(alpha=0.3)
        else:
            ax.axis("off")
    axes[0].legend(loc="upper right")
    axes[6].set_xlabel("step")
    axes[7].set_xlabel("step")
    fig.suptitle(title)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Open-loop eval on one LIBERO trajectory and visualize 3D EEF path.")
    parser.add_argument("--ckpt", type=Path, required=True, help="Checkpoint path, e.g. .../weights/step_026000.pt")
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=Path("./data/libero_10_v2_pin_lerobot_512_20av1"),
        help="LeRobot dataset root directory.",
    )
    parser.add_argument(
        "--task-config",
        type=str,
        default="libero_v2_auxhead_2cam224_1e-4_subtask_prompt",
        help="Hydra task config name under configs/task.",
    )
    parser.add_argument("--episode-idx", type=int, required=True, help="Episode index in dataset.")
    parser.add_argument(
        "--horizon",
        type=int,
        default=128,
        help="Open-loop rollout horizon (number of steps to evaluate).",
    )
    parser.add_argument(
        "--gt-state-key",
        type=str,
        default="auto",
        help="GT state source. auto | observation.states.ee_state | observation.state",
    )
    parser.add_argument(
        "--openloop-mode",
        type=str,
        choices=["stepwise", "single_shot"],
        default="stepwise",
        help="stepwise: each step uses GT observation_t to predict current action_t; "
        "single_shot: only first frame predicts whole horizon.",
    )
    parser.add_argument(
        "--chunk-horizon",
        type=int,
        default=None,
        help="Only used in stepwise mode. infer_action horizon per step (default: cfg.data.train.num_frames-1).",
    )
    parser.add_argument("--num-inference-steps", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--dataset-stats-path",
        type=Path,
        default=None,
        help="Optional path to dataset_stats.json. If omitted, auto-search from ckpt parents.",
    )
    parser.add_argument(
        "--text-cache-dir",
        type=Path,
        default=None,
        help="Optional text embedding cache dir. Defaults to cfg.data.train.text_embedding_cache_dir.",
    )
    parser.add_argument("--text-cache-suffix", type=str, default="wan22ti2v5b")
    parser.add_argument(
        "--force-text-cache",
        action="store_true",
        help="Require cached text embeddings. If missing, raise error instead of fallback to prompt text.",
    )
    parser.add_argument(
        "--debug-text-cache",
        action="store_true",
        help="Print prompt/hash/cache path diagnostics for text conditioning.",
    )
    parser.add_argument(
        "--subtask",
        type=str,
        default=None,
        help="Optional explicit subtask text. If omitted, try to read from trajectory annotation.",
    )
    parser.add_argument("--device", type=str, default=None, help="cuda/cuda:0/cpu. Default: auto.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("./evaluate_results/libero/openloop_single_traj_3d"),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    ckpt = args.ckpt.expanduser().resolve()
    if not ckpt.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt}")
    dataset_dir = args.dataset_dir.expanduser().resolve()
    if not dataset_dir.exists():
        raise FileNotFoundError(f"Dataset dir not found: {dataset_dir}")

    device = args.device if args.device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
    with initialize_config_dir(version_base="1.3", config_dir=str(PROJECT_ROOT / "configs")):
        cfg = compose(config_name="train", overrides=[f"task={args.task_config}"])

    mixed_precision = _normalize_mixed_precision(str(cfg.mixed_precision))
    model_dtype = _mixed_precision_to_model_dtype(mixed_precision)
    model = instantiate(cfg.model, model_dtype=model_dtype, device=device)
    model.load_checkpoint(str(ckpt))
    model.eval()

    processor = instantiate(cfg.data.train.processor)
    stats_path = _resolve_dataset_stats_path(ckpt, args.dataset_stats_path)
    dataset_stats = load_dataset_stats_from_json(str(stats_path))
    processor.set_normalizer_from_stats(dataset_stats)
    processor.eval()

    image_keys = [_camera_lerobot_key(str(m["key"])) for m in cfg.data.train.shape_meta.images]
    delta_timestamps = {k: [0.0] for k in image_keys}
    dataset = LeRobotDataset(
        repo_id=str(dataset_dir),
        root=dataset_dir,
        episodes=[int(args.episode_idx)],
        delta_timestamps=delta_timestamps,
        tolerance_s=0.2,
    )
    if dataset.num_episodes < 1:
        raise RuntimeError("No episodes loaded from dataset.")

    first_item = dataset[0]
    # Proprio follows training pipeline: shape_meta.state -> default -> observation.state (8D).
    proprio_state = _load_episode_state_sequence(dataset, episode_pos=0, state_key="observation.state")
    if proprio_state.ndim != 2:
        raise ValueError(f"Invalid proprio state shape: {proprio_state.shape}")
    if proprio_state.shape[1] == 9 and int(cfg.data.train.shape_meta.state[0].raw_shape) == 8:
        proprio_state = proprio_state[:, :8]
    expected_proprio_dim = int(cfg.data.train.shape_meta.state[0].raw_shape)
    if int(proprio_state.shape[1]) != expected_proprio_dim:
        raise ValueError(
            f"Proprio dim mismatch: got {proprio_state.shape[1]}, expected {expected_proprio_dim}. "
            "This should match training pipeline shape_meta.state."
        )

    state_key_order = []
    if str(args.gt_state_key).strip().lower() == "auto":
        state_key_order = ["observation.states.ee_state", "observation.state"]
    else:
        state_key_order = [str(args.gt_state_key)]
    gt_state = None
    used_gt_state_key = None
    for k in state_key_order:
        try:
            gt_state = _load_episode_state_sequence(dataset, episode_pos=0, state_key=k)
            used_gt_state_key = k
            break
        except KeyError:
            continue
    if gt_state is None:
        raise KeyError(
            f"None of requested GT state keys found: {state_key_order}. "
            "Try --gt-state-key observation.state"
        )
    if gt_state.ndim != 2 or gt_state.shape[1] < 3:
        raise ValueError(f"Invalid GT state shape: {gt_state.shape}")
    gt_xyz_full = gt_state[:, :3].astype(np.float32)

    available_horizon = max(int(min(gt_xyz_full.shape[0], proprio_state.shape[0])) - 1, 1)
    horizon = min(int(args.horizon), available_horizon)

    task_text = str(first_item["task"])
    episode_subtask_hint = _load_episode_subtask_hint(dataset, episode_pos=0)
    subtask_text = _select_subtask(first_item, fallback=args.subtask or episode_subtask_hint)
    prompt_template_cfg = cfg.data.train.get("prompt_template", None)
    prompt_template = (
        DEFAULT_PROMPT_TEMPLATE if prompt_template_cfg is None else str(prompt_template_cfg)
    )
    prompt_require_subtask = bool(cfg.data.train.get("prompt_require_subtask", False))
    prompt = format_instruction_prompt(
        task=task_text,
        prompt_template=prompt_template,
        subtask=subtask_text,
        require_subtask=prompt_require_subtask,
    )

    cache_dir = args.text_cache_dir
    if cache_dir is None:
        cache_dir = Path(str(cfg.data.train.text_embedding_cache_dir))
    prompt_hash, expected_cache_path = _build_text_cache_path(
        prompt=prompt,
        cache_dir=cache_dir,
        context_len=int(cfg.data.train.context_len),
        suffix=str(args.text_cache_suffix),
    )
    if bool(args.debug_text_cache):
        print("[debug-text-cache] prompt_template:", prompt_template)
        print("[debug-text-cache] prompt_require_subtask:", bool(prompt_require_subtask))
        print("[debug-text-cache] task:", task_text)
        print("[debug-text-cache] subtask:", subtask_text)
        print("[debug-text-cache] prompt:", prompt)
        print("[debug-text-cache] prompt_sha256:", prompt_hash)
        print("[debug-text-cache] cache_dir:", str(Path(cache_dir).expanduser().resolve()))
        print("[debug-text-cache] expected_cache_path:", str(expected_cache_path))
        print("[debug-text-cache] cache_exists:", bool(expected_cache_path.exists()))
    text_condition_kwargs = {"prompt": prompt}
    text_condition_source = "prompt"
    try:
        context, context_mask = _load_cached_text_context(
            prompt=prompt,
            cache_dir=cache_dir,
            context_len=int(cfg.data.train.context_len),
            suffix=str(args.text_cache_suffix),
        )
        text_condition_kwargs = {"prompt": None, "context": context, "context_mask": context_mask}
        text_condition_source = "cached_context"
    except FileNotFoundError:
        if bool(args.force_text_cache):
            raise
        model_has_text_encoder = bool(getattr(model, "text_encoder", None) is not None)
        if model_has_text_encoder:
            print(
                "[warn] text cache not found; fallback to prompt text encoding. "
                "Use --force-text-cache to make this an error."
            )
        else:
            # For checkpoints/configs with load_text_encoder=false (e.g. some uncond releases),
            # prompt encoding is unavailable. Use zero context as unconditional fallback.
            text_dim = int(getattr(model, "text_dim", int(cfg.model.video_dit_config.text_dim)))
            context, context_mask = _build_zero_text_context(
                context_len=int(cfg.data.train.context_len),
                text_dim=text_dim,
            )
            text_condition_kwargs = {"prompt": None, "context": context, "context_mask": context_mask}
            text_condition_source = "zero_context_fallback"
            print(
                "[warn] text cache not found and text encoder is unavailable; "
                "fallback to zero context."
            )

    if args.openloop_mode == "single_shot":
        model_input_image = _build_input_image(
            first_item=first_item,
            shape_meta_images=list(cfg.data.train.shape_meta.images),
            concat_multi_camera=str(cfg.data.train.get("concat_multi_camera", "horizontal")),
            model_device=str(device),
            model_dtype=model.torch_dtype,
        )
        proprio0 = proprio_state[0].astype(np.float32)
        proprio0 = _normalize_proprio(processor, proprio0).to(device=model.device, dtype=model.torch_dtype)
        with torch.no_grad():
            pred = model.infer_action(
                **text_condition_kwargs,
                input_image=model_input_image,
                action_horizon=int(horizon),
                num_inference_steps=int(args.num_inference_steps),
                negative_prompt="",
                text_cfg_scale=1.0,
                proprio=proprio0,
                sigma_shift=None,
                seed=int(args.seed),
                rand_device="cpu",
                tiled=False,
            )
        pred_action = _denormalize_action(pred["action"], processor)[0]  # [T, 7]
        pred_action_eval = pred_action[:horizon].astype(np.float32)
        pred_delta_xyz = pred_action_eval[:, :3].astype(np.float32)
        chunk_horizon = int(horizon)
    else:
        if args.chunk_horizon is not None:
            chunk_horizon = int(args.chunk_horizon)
        else:
            chunk_horizon = int(cfg.data.train.num_frames) - 1
        if chunk_horizon < 1:
            raise ValueError(f"chunk_horizon must be >=1, got {chunk_horizon}")

        pred_delta_xyz_list = []
        pred_action_step_list = []
        for t in range(horizon):
            # Use LeRobotDataset.__getitem__ to decode video frames at this step.
            # Reading from hf_dataset directly may miss decoded camera tensors.
            step_item = dataset[t]
            model_input_image = _build_input_image(
                first_item=step_item,
                shape_meta_images=list(cfg.data.train.shape_meta.images),
                concat_multi_camera=str(cfg.data.train.get("concat_multi_camera", "horizontal")),
                model_device=str(device),
                model_dtype=model.torch_dtype,
            )
            proprio_t = _normalize_proprio(processor, proprio_state[t].astype(np.float32)).to(
                device=model.device, dtype=model.torch_dtype
            )
            with torch.no_grad():
                pred = model.infer_action(
                    **text_condition_kwargs,
                    input_image=model_input_image,
                    action_horizon=chunk_horizon,
                    num_inference_steps=int(args.num_inference_steps),
                    negative_prompt="",
                    text_cfg_scale=1.0,
                    proprio=proprio_t,
                    sigma_shift=None,
                    seed=int(args.seed) + int(t),
                    rand_device="cpu",
                    tiled=False,
                )
            pred_action_t = _denormalize_action(pred["action"], processor)[0]
            pred_action_step_list.append(pred_action_t[0].astype(np.float32))
            pred_delta_xyz_list.append(pred_action_t[0, :3].astype(np.float32))
        pred_delta_xyz = np.stack(pred_delta_xyz_list, axis=0)
        pred_action_eval = np.stack(pred_action_step_list, axis=0)

    gt_xyz = gt_xyz_full[: horizon + 1]
    gt_action = _load_episode_state_sequence(dataset, episode_pos=0, state_key="action")[:horizon].astype(np.float32)
    if gt_action.ndim != 2:
        raise ValueError(f"Invalid GT action shape: {gt_action.shape}")
    pred_xyz = np.zeros_like(gt_xyz)
    pred_xyz[0] = gt_xyz[0]
    for i in range(horizon):
        pred_xyz[i + 1] = pred_xyz[i] + pred_delta_xyz[i]

    per_step_l2 = np.linalg.norm(pred_xyz - gt_xyz, axis=1)
    gt_delta_xyz = gt_xyz[1:] - gt_xyz[:-1]
    per_step_delta_l2 = np.linalg.norm(pred_delta_xyz - gt_delta_xyz, axis=1)
    action_steps = min(int(gt_action.shape[0]), int(pred_action_eval.shape[0]))
    action_dims = min(int(gt_action.shape[1]), int(pred_action_eval.shape[1]))
    action_diff = pred_action_eval[:action_steps, :action_dims] - gt_action[:action_steps, :action_dims]
    per_step_action_l2 = np.linalg.norm(action_diff, axis=1)
    metrics = {
        "episode_idx": int(args.episode_idx),
        "openloop_mode": str(args.openloop_mode),
        "horizon": int(horizon),
        "chunk_horizon": int(chunk_horizon),
        "traj_l2_mean": float(np.mean(per_step_l2)),
        "traj_l2_max": float(np.max(per_step_l2)),
        "traj_l2_final": float(per_step_l2[-1]),
        "delta_l2_mean": float(np.mean(per_step_delta_l2)),
        "delta_l2_max": float(np.max(per_step_delta_l2)),
        "action_l2_mean": float(np.mean(per_step_action_l2)),
        "action_l2_max": float(np.max(per_step_action_l2)),
        "ckpt": str(ckpt),
        "dataset_dir": str(dataset_dir),
        "dataset_stats_path": str(stats_path),
        "gt_state_key": str(used_gt_state_key),
        "proprio_state_key": "observation.state",
        "task": task_text,
        "subtask": subtask_text,
        "text_condition_source": str(text_condition_source),
    }

    out_dir = args.output_dir.expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"ep{int(args.episode_idx):05d}_h{int(horizon):04d}"
    plot_gt_path = out_dir / f"{stem}_traj3d_gt.png"
    plot_pred_path = out_dir / f"{stem}_traj3d_pred.png"
    plot_action_path = out_dir / f"{stem}_action_dims_compare.png"
    metrics_path = out_dir / f"{stem}_metrics.json"
    traj_npz_path = out_dir / f"{stem}_traj.npz"
    _plot_single_xyz(
        xyz=gt_xyz,
        out_path=plot_gt_path,
        title=f"GT 3D trajectory | ep={args.episode_idx} | horizon={horizon}",
        color="#1f77b4",
        end_label="GT End",
    )
    _plot_single_xyz(
        xyz=pred_xyz,
        out_path=plot_pred_path,
        title=f"Pred 3D trajectory | ep={args.episode_idx} | horizon={horizon}",
        color="#d62728",
        end_label="Pred End",
    )
    _plot_action_dims_compare(
        gt_action=gt_action,
        pred_action=pred_action_eval,
        out_path=plot_action_path,
        title=f"Action dims vs GT | ep={args.episode_idx} | horizon={horizon}",
    )
    with metrics_path.open("w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    np.savez(
        traj_npz_path,
        gt_xyz=gt_xyz,
        pred_xyz=pred_xyz,
        gt_delta_xyz=gt_delta_xyz,
        pred_delta_xyz=pred_delta_xyz,
        gt_action=gt_action,
        pred_action=pred_action_eval,
        per_step_l2=per_step_l2,
        per_step_delta_l2=per_step_delta_l2,
        per_step_action_l2=per_step_action_l2,
    )

    print(f"Saved GT 3D trajectory plot:   {plot_gt_path}")
    print(f"Saved Pred 3D trajectory plot: {plot_pred_path}")
    print(f"Saved action-dim compare plot: {plot_action_path}")
    print(f"Saved metrics json:      {metrics_path}")
    print(f"Saved trajectory npz:    {traj_npz_path}")
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
