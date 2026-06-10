import atexit
import json
import logging
import os
import sys
import time
import inspect
from collections import deque
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import torch
from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[3]
SRC_ROOT = PROJECT_ROOT / "src"

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from fastwam.datasets.lerobot.processors.fastwam_processor import FastWAMProcessor
from fastwam.datasets.lerobot.prompt_utils import format_instruction_prompt
from fastwam.datasets.lerobot.utils.normalizer import load_dataset_stats_from_json

logger = logging.getLogger(__name__)


def _is_none_like(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, str):
        return value.strip().lower() in {"", "none", "null"}
    return False


def _parse_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in {"1", "true", "yes", "y"}:
            return True
        if lowered in {"0", "false", "no", "n"}:
            return False
    raise ValueError(f"Cannot parse bool value: {value}")


def _parse_optional_int(value: Any) -> Optional[int]:
    if _is_none_like(value):
        return None
    return int(value)


def _parse_optional_float(value: Any) -> Optional[float]:
    if _is_none_like(value):
        return None
    return float(value)


def _compute_action_diff_metrics(
    joint_action: np.ndarray,
    action_only_action: np.ndarray,
    replan_steps: int,
) -> dict[str, Any]:
    joint = np.asarray(joint_action[:replan_steps], dtype=np.float32)
    action_only = np.asarray(action_only_action[:replan_steps], dtype=np.float32)
    if joint.shape != action_only.shape:
        raise ValueError(
            "Joint vs action-only shape mismatch: "
            f"joint={joint.shape}, action_only={action_only.shape}"
        )
    diff = joint - action_only
    per_step_max_abs = np.max(np.abs(diff), axis=-1)
    per_step_l2 = np.linalg.norm(diff, axis=-1)
    return {
        "max_abs_diff": float(np.max(np.abs(diff))),
        "mean_abs_diff": float(np.mean(np.abs(diff))),
        "mean_l2": float(np.mean(per_step_l2)),
        "max_l2": float(np.max(per_step_l2)),
        "per_step_max_abs": per_step_max_abs.astype(np.float32).tolist(),
        "per_step_l2": per_step_l2.astype(np.float32).tolist(),
    }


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


def _resolve_sim_cfg_name(sim_cfg_path: Optional[str], sim_cfg_name: Optional[str]) -> str:
    configs_root = (PROJECT_ROOT / "configs").resolve()
    if not _is_none_like(sim_cfg_path):
        cfg_path = Path(str(sim_cfg_path)).expanduser().resolve()
        try:
            relative = cfg_path.relative_to(configs_root)
        except ValueError as exc:
            raise ValueError(
                f"`sim_cfg_path` must be under {configs_root}, got: {cfg_path}"
            ) from exc
        return relative.as_posix()

    if _is_none_like(sim_cfg_name):
        return "sim_robotwin.yaml"
    return str(sim_cfg_name)


def _compose_sim_cfg(
    sim_cfg_path: Optional[str],
    sim_cfg_name: Optional[str],
    sim_task: Optional[str],
) -> DictConfig:
    config_name = _resolve_sim_cfg_name(sim_cfg_path=sim_cfg_path, sim_cfg_name=sim_cfg_name)
    configs_root = (PROJECT_ROOT / "configs").resolve()
    overrides = []
    if not _is_none_like(sim_task):
        overrides.append(f"task={str(sim_task)}")

    if GlobalHydra.instance().is_initialized():
        GlobalHydra.instance().clear()

    with initialize_config_dir(version_base="1.3", config_dir=str(configs_root)):
        cfg = compose(config_name=config_name, overrides=overrides)
    return cfg


def _resolve_dataset_stats_path(dataset_stats_path: Optional[str]) -> Path:
    if _is_none_like(dataset_stats_path):
        raise FileNotFoundError(
            "`dataset_stats_path` is required. "
            "Please pass it from eval entrypoint overrides."
        )
    resolved = Path(str(dataset_stats_path)).expanduser().resolve()
    if not resolved.exists():
        raise FileNotFoundError(f"Dataset stats path not found: {resolved}")
    return resolved


def _resize_rgb(image: np.ndarray, size_wh: tuple[int, int]) -> np.ndarray:
    pil_image = Image.fromarray(image.astype(np.uint8), mode="RGB")
    resized = pil_image.resize(size_wh, resample=Image.BILINEAR)
    return np.asarray(resized, dtype=np.uint8)


class WorldActionRobotWinPolicy:
    def __init__(
        self,
        model_cfg: DictConfig,
        processor_cfg: DictConfig,
        checkpoint_path: str,
        dataset_stats_path: Path,
        device: str,
        model_dtype: torch.dtype,
        action_horizon: int,
        replan_steps: int,
        num_inference_steps: int,
        sigma_shift: Optional[float],
        seed: Optional[int],
        text_cfg_scale: float,
        negative_prompt: str,
        rand_device: str,
        tiled: bool,
        timing_enabled: bool,
        num_video_frames: int,
        prompt_template: str,
        prompt_require_subtask: bool,
        current_subtask: Optional[str],
        compare_joint_action_diff: bool,
        compare_action_diff_each_chunk: bool,
        execute_action_from: Optional[str],
        log_action_diff_per_step: bool,
        record_policy_actions: bool,
        eval_output_dir: Optional[str],
    ) -> None:
        model_cfg_copy = OmegaConf.create(OmegaConf.to_container(model_cfg, resolve=True))
        model_cfg_copy.load_text_encoder = True

        self.model = instantiate(model_cfg_copy, model_dtype=model_dtype, device=device)
        self.model.load_checkpoint(checkpoint_path)
        self.model = self.model.to(device).eval()

        self.processor: FastWAMProcessor = instantiate(processor_cfg).eval()
        dataset_stats = load_dataset_stats_from_json(str(dataset_stats_path))
        self.processor.set_normalizer_from_stats(dataset_stats)

        self.action_horizon = int(action_horizon)
        self.replan_steps = int(max(1, min(replan_steps, action_horizon)))
        self.num_inference_steps = int(num_inference_steps)
        self.sigma_shift = sigma_shift
        self.seed = seed
        self.text_cfg_scale = float(text_cfg_scale)
        self.negative_prompt = str(negative_prompt)
        self.rand_device = str(rand_device)
        self.tiled = bool(tiled)
        self.timing_enabled = bool(timing_enabled)
        self._num_video_frames = int(num_video_frames)
        self.prompt_template = str(prompt_template)
        self.prompt_require_subtask = bool(prompt_require_subtask)
        self.current_subtask = current_subtask
        self.compare_joint_action_diff = bool(compare_joint_action_diff or compare_action_diff_each_chunk)
        self.log_action_diff_per_step = bool(log_action_diff_per_step)
        self.record_policy_actions = bool(record_policy_actions)
        self.execute_action_from = self._normalize_execute_action_from(execute_action_from)
        self.eval_output_dir = (
            None
            if _is_none_like(eval_output_dir)
            else Path(str(eval_output_dir)).expanduser().resolve()
        )
        self.analysis_report_path = (
            None if self.eval_output_dir is None else self.eval_output_dir / "joint_action_diff_report.json"
        )
        self._analysis_written_once = False
        self._episode_active = False
        self._episode_idx = -1
        self._episode_replan_idx = 0
        self._current_episode_diff_records: list[dict[str, Any]] = []
        self._current_episode_actions: list[list[float]] = []
        self._analysis_payload: dict[str, Any] = {
            "config": {
                "compare_joint_action_diff": bool(self.compare_joint_action_diff),
                "execute_action_from": self.execute_action_from,
                "log_action_diff_per_step": bool(self.log_action_diff_per_step),
                "record_policy_actions": bool(self.record_policy_actions),
                "seed": None if self.seed is None else int(self.seed),
                "replan_steps": int(self.replan_steps),
                "action_horizon": int(self.action_horizon),
            },
            "episodes": [],
            "overall": {
                "num_episodes": 0,
                "mean_of_episode_mean_max_abs_diff": None,
                "mean_of_episode_mean_mean_l2": None,
            },
        }
        atexit.register(self._finalize_and_dump_report)
        if self.compare_joint_action_diff and self.seed is None:
            raise ValueError(
                "compare_joint_action_diff requires a fixed seed "
                "to align diffusion noise between infer_joint and infer_action."
            )
        if self.compare_joint_action_diff and not hasattr(self.model, "infer_joint"):
            raise ValueError("Model does not provide infer_joint; cannot enable compare_joint_action_diff.")
        if not self.compare_joint_action_diff and self.execute_action_from == "joint" and not hasattr(self.model, "infer_joint"):
            raise ValueError("Model does not provide infer_joint; cannot use execute_action_from=joint.")

        self.pending_actions: deque[np.ndarray] = deque()
        self.episode_count = 0
        self.step_count = 0
        self._timing_rollout = {"infer_s": 0.0, "sim_s": 0.0}

        logger.info(
            "Initialized WorldActionRobotWinPolicy | ckpt=%s | stats=%s | horizon=%d | replan=%d",
            checkpoint_path,
            dataset_stats_path,
            self.action_horizon,
            self.replan_steps,
        )
        if self.compare_joint_action_diff:
            logger.info(
                "RobotWin action diff comparison enabled: every replan runs infer_action + infer_joint; "
                "execute_action_from=%s",
                self.execute_action_from,
            )
        if self.record_policy_actions:
            logger.info("RobotWin policy action recording enabled.")

    def _normalize_execute_action_from(self, execute_action_from: Optional[str]) -> str:
        if _is_none_like(execute_action_from):
            return "joint" if self.compare_joint_action_diff else "action_only"
        key = str(execute_action_from).strip().lower()
        if key in {"joint"}:
            return "joint"
        if key in {"action_only", "action-only", "action"}:
            return "action_only"
        raise ValueError(
            "execute_action_from must be one of: joint, action_only. "
            f"Got {execute_action_from!r}."
        )

    def _resolve_chunk_seed(self) -> Optional[int]:
        if self.seed is None:
            return None
        return int(self.seed) + int(self._episode_replan_idx)

    def _should_execute_joint_action(self) -> bool:
        return self.execute_action_from == "joint"

    def _start_new_episode(self) -> None:
        self._episode_idx += 1
        self._episode_replan_idx = 0
        self._episode_active = True
        self._current_episode_diff_records = []
        self._current_episode_actions = []

    def _finalize_current_episode(self) -> None:
        if not self._episode_active:
            return
        episode_payload: dict[str, Any] = {
            "episode_idx": int(self._episode_idx),
            "num_actions": int(len(self._current_episode_actions)),
            "num_replans": int(self._episode_replan_idx),
        }
        if self.compare_joint_action_diff:
            chunk_max_abs = [float(x["max_abs_diff"]) for x in self._current_episode_diff_records]
            chunk_mean_l2 = [float(x["mean_l2"]) for x in self._current_episode_diff_records]
            episode_payload["joint_action_diff"] = {
                "num_chunks": int(len(self._current_episode_diff_records)),
                "mean_max_abs_diff": float(np.mean(chunk_max_abs)) if chunk_max_abs else None,
                "max_max_abs_diff": float(np.max(chunk_max_abs)) if chunk_max_abs else None,
                "mean_mean_l2": float(np.mean(chunk_mean_l2)) if chunk_mean_l2 else None,
                "per_replan": self._current_episode_diff_records,
            }
        if self.record_policy_actions:
            episode_payload["policy_actions"] = self._current_episode_actions
        self._analysis_payload["episodes"].append(episode_payload)
        self._episode_active = False
        self._update_overall_summary()
        self._dump_analysis_report()

    def _update_overall_summary(self) -> None:
        episodes = self._analysis_payload["episodes"]
        self._analysis_payload["overall"]["num_episodes"] = int(len(episodes))
        if not self.compare_joint_action_diff:
            return
        mean_max_abs_values: list[float] = []
        mean_mean_l2_values: list[float] = []
        for episode in episodes:
            joint_diff = episode.get("joint_action_diff", {})
            mean_max_abs = joint_diff.get("mean_max_abs_diff")
            mean_mean_l2 = joint_diff.get("mean_mean_l2")
            if mean_max_abs is not None:
                mean_max_abs_values.append(float(mean_max_abs))
            if mean_mean_l2 is not None:
                mean_mean_l2_values.append(float(mean_mean_l2))
        self._analysis_payload["overall"]["mean_of_episode_mean_max_abs_diff"] = (
            float(np.mean(mean_max_abs_values)) if mean_max_abs_values else None
        )
        self._analysis_payload["overall"]["mean_of_episode_mean_mean_l2"] = (
            float(np.mean(mean_mean_l2_values)) if mean_mean_l2_values else None
        )

    def _dump_analysis_report(self) -> None:
        if self.analysis_report_path is None:
            return
        if not (self.compare_joint_action_diff or self.record_policy_actions):
            return
        self.analysis_report_path.parent.mkdir(parents=True, exist_ok=True)
        self.analysis_report_path.write_text(
            json.dumps(self._analysis_payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        if not self._analysis_written_once:
            logger.info("RobotWin analysis report path: %s", self.analysis_report_path)
            self._analysis_written_once = True

    def _finalize_and_dump_report(self) -> None:
        self._finalize_current_episode()
        self._dump_analysis_report()

    def _normalize_state(self, state: np.ndarray) -> torch.Tensor:
        state_meta = self.processor.shape_meta["state"]
        if len(state_meta) != 1:
            raise ValueError("Expected exactly one merged state key in shape_meta['state'].")
        state_key = state_meta[0]["key"]

        state_batch = {"state": {state_key: torch.as_tensor(state, dtype=torch.float32).unsqueeze(0)}}
        state_batch = self.processor.action_state_transform(state_batch)
        state_batch = self.processor.normalizer.forward(state_batch)
        return state_batch["state"][state_key]

    def _denormalize_action(self, action: torch.Tensor) -> np.ndarray:
        if action.ndim == 2:
            action = action.unsqueeze(0)
        if action.ndim != 3:
            raise ValueError(f"Expected action tensor [B,T,D], got {tuple(action.shape)}")

        action_meta = self.processor.shape_meta["action"]
        if len(action_meta) != 1:
            raise ValueError("Expected exactly one merged action key in shape_meta['action'].")

        action_key = action_meta[0]["key"]
        normalizer = self.processor.normalizer.normalizers["action"][action_key]
        denorm = normalizer.backward(action.to(dtype=torch.float32, device="cpu"))
        return denorm.numpy()

    def _build_robotwin_image_tensor(self, observation: Dict[str, Any]) -> torch.Tensor:
        obs_data = observation["observation"]
        head = _resize_rgb(obs_data["head_camera"]["rgb"], (320, 256))
        left = _resize_rgb(obs_data["left_camera"]["rgb"], (160, 128))
        right = _resize_rgb(obs_data["right_camera"]["rgb"], (160, 128))
        bottom = np.concatenate([left, right], axis=1)
        image = np.concatenate([head, bottom], axis=0)  # [384, 320, 3]

        image_tensor = torch.from_numpy(image).permute(2, 0, 1).unsqueeze(0).to(
            device=self.model.device,
            dtype=self.model.torch_dtype,
        )
        image_tensor = image_tensor * (2.0 / 255.0) - 1.0
        return image_tensor

    def _infer_action_chunk(self, observation: Dict[str, Any], instruction: str) -> np.ndarray:
        image_tensor = self._build_robotwin_image_tensor(observation)
        state_vector = np.asarray(observation["joint_action"]["vector"], dtype=np.float32)
        proprio = self._normalize_state(state_vector)

        prompt = format_instruction_prompt(
            task=instruction,
            prompt_template=self.prompt_template,
            subtask=self.current_subtask,
            require_subtask=self.prompt_require_subtask,
        )
        infer_kwargs = {
            "prompt": prompt,
            "input_image": image_tensor,
            "action_horizon": self.action_horizon,
            "proprio": proprio,
            "negative_prompt": self.negative_prompt,
            "text_cfg_scale": self.text_cfg_scale,
            "num_inference_steps": self.num_inference_steps,
            "sigma_shift": self.sigma_shift,
            "seed": self._resolve_chunk_seed(),
            "rand_device": self.rand_device,
            "tiled": self.tiled,
        }
        infer_t0 = time.perf_counter() if self.timing_enabled else 0.0
        with torch.no_grad():
            if self.compare_joint_action_diff:
                action_only_pred = self.model.infer_action(**infer_kwargs)
                joint_kwargs = dict(infer_kwargs)
                if "num_video_frames" in inspect.signature(self.model.infer_joint).parameters:
                    joint_kwargs["num_video_frames"] = int(self._num_video_frames)
                joint_pred = self.model.infer_joint(**joint_kwargs, test_action_with_infer_action=False)
                action_only_chunk = self._denormalize_action(action_only_pred["action"])[0]
                joint_chunk = self._denormalize_action(joint_pred["action"])[0]
                exec_joint = self._should_execute_joint_action()
                action_chunk = joint_chunk if exec_joint else action_only_chunk
                diff_record = {
                    "replan_idx": int(self._episode_replan_idx),
                    "executed_with_joint": bool(exec_joint),
                    **_compute_action_diff_metrics(
                        joint_action=joint_chunk,
                        action_only_action=action_only_chunk,
                        replan_steps=min(self.replan_steps, action_chunk.shape[0]),
                    ),
                }
                self._current_episode_diff_records.append(diff_record)
                logger.info(
                    "Episode %d replan %d joint/action diff: max_abs=%.6f mean_abs=%.6f mean_l2=%.6f max_l2=%.6f",
                    self._episode_idx,
                    self._episode_replan_idx,
                    diff_record["max_abs_diff"],
                    diff_record["mean_abs_diff"],
                    diff_record["mean_l2"],
                    diff_record["max_l2"],
                )
                if self.log_action_diff_per_step:
                    for step_idx, (step_max_abs, step_l2) in enumerate(
                        zip(diff_record["per_step_max_abs"], diff_record["per_step_l2"])
                    ):
                        logger.info(
                            "Episode %d replan %d step %d diff: max_abs=%.6f l2=%.6f",
                            self._episode_idx,
                            self._episode_replan_idx,
                            step_idx,
                            float(step_max_abs),
                            float(step_l2),
                        )
            elif self._should_execute_joint_action():
                # joint-only mode: skip infer_action entirely, only run infer_joint
                joint_kwargs = dict(infer_kwargs)
                if "num_video_frames" in inspect.signature(self.model.infer_joint).parameters:
                    joint_kwargs["num_video_frames"] = int(self._num_video_frames)
                pred = self.model.infer_joint(**joint_kwargs, test_action_with_infer_action=False)
                action_chunk = self._denormalize_action(pred["action"])[0]
            else:
                if "num_video_frames" in inspect.signature(self.model.infer_action).parameters:
                    infer_kwargs["num_video_frames"] = int(self._num_video_frames)
                pred = self.model.infer_action(**infer_kwargs)
                action_chunk = self._denormalize_action(pred["action"])[0]
        if self.timing_enabled:
            self._timing_rollout["infer_s"] += time.perf_counter() - infer_t0

        self._episode_replan_idx += 1
        return action_chunk

    def _fill_action_queue(self, observation: Dict[str, Any], instruction: str) -> None:
        action_chunk = self._infer_action_chunk(observation=observation, instruction=instruction)
        n_exec = min(self.replan_steps, action_chunk.shape[0])
        for i in range(n_exec):
            self.pending_actions.append(np.asarray(action_chunk[i], dtype=np.float32))

    def should_request_observation(self) -> bool:
        return not self.pending_actions

    def step(self, task_env, observation: Optional[Dict[str, Any]]) -> None:
        if not self._episode_active:
            self._start_new_episode()
        if not self.pending_actions:
            if observation is None:
                raise ValueError(
                    "Observation is required when action queue is empty "
                    "(replan step for fastwam)."
                )
            instruction = task_env.get_instruction()
            self._fill_action_queue(observation=observation, instruction=instruction)

        if not self.pending_actions:
            logger.warning("No action generated; skip current eval step.")
            return

        action = self.pending_actions.popleft()
        if self.record_policy_actions:
            self._current_episode_actions.append([float(x) for x in np.asarray(action).tolist()])
        sim_t0 = time.perf_counter() if self.timing_enabled else 0.0
        task_env.take_action(action, action_type="qpos")
        if self.timing_enabled:
            self._timing_rollout["sim_s"] += time.perf_counter() - sim_t0
        self.step_count += 1

    def reset_timing_rollout(self) -> None:
        self._timing_rollout["infer_s"] = 0.0
        self._timing_rollout["sim_s"] = 0.0

    def get_timing_rollout(self) -> Dict[str, float]:
        return {
            "infer_s": float(self._timing_rollout["infer_s"]),
            "sim_s": float(self._timing_rollout["sim_s"]),
        }

    def reset(self) -> None:
        self._finalize_current_episode()
        self.pending_actions.clear()
        self._start_new_episode()
        self.episode_count += 1
        self.step_count = 0
        self.reset_timing_rollout()

    def switch_interleave_mode(self, execute_action_from: str, eval_output_dir: Optional[str]) -> None:
        """在同一 episode 内交叉对比时，在 joint/action_only 两次运行之间调用。
        刷新当前分析报告，切换输出目录和执行模式，重置 payload，使两次记录写入各自的文件。
        """
        # 先把已有记录落盘到旧路径
        self._dump_analysis_report()

        self.execute_action_from = self._normalize_execute_action_from(execute_action_from)
        new_output_dir = (
            None if _is_none_like(eval_output_dir)
            else Path(str(eval_output_dir)).expanduser().resolve()
        )
        self.eval_output_dir = new_output_dir
        self.analysis_report_path = (
            None if new_output_dir is None
            else new_output_dir / "joint_action_diff_report.json"
        )
        self._analysis_written_once = False
        # 重置 payload，以便新模式下的 episodes 独立写入
        self._analysis_payload = {
            "config": {
                "compare_joint_action_diff": bool(self.compare_joint_action_diff),
                "execute_action_from": self.execute_action_from,
                "log_action_diff_per_step": bool(self.log_action_diff_per_step),
                "record_policy_actions": bool(self.record_policy_actions),
                "seed": None if self.seed is None else int(self.seed),
                "replan_steps": int(self.replan_steps),
                "action_horizon": int(self.action_horizon),
            },
            "episodes": [],
            "overall": {
                "num_episodes": 0,
                "mean_of_episode_mean_max_abs_diff": None,
                "mean_of_episode_mean_mean_l2": None,
            },
        }
        # 重置 episode 索引，使两次运行的 episode_idx 对齐（都从 0 开始）
        self._episode_idx = -1
        self._episode_active = False
        logger.info(
            "switch_interleave_mode: execute_action_from=%s, output_dir=%s",
            self.execute_action_from, self.eval_output_dir,
        )


def encode_obs(observation: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    return observation


def get_model(usr_args: Dict[str, Any]):
    sim_cfg_path = usr_args.get("sim_cfg_path")
    sim_cfg_name = usr_args.get("sim_cfg_name")
    sim_task = usr_args.get("sim_task")
    cfg = _compose_sim_cfg(
        sim_cfg_path=sim_cfg_path,
        sim_cfg_name=sim_cfg_name,
        sim_task=sim_task,
    )

    checkpoint_path = usr_args.get("ckpt_setting")
    if _is_none_like(checkpoint_path):
        raise ValueError("`ckpt_setting` is required and must be a valid checkpoint path.")

    device = str(usr_args.get("device") or cfg.EVALUATION.get("device") or "cuda")
    if device.startswith("cuda") and not torch.cuda.is_available():
        logger.warning("CUDA is unavailable; fallback device to cpu.")
        device = "cpu"

    mixed_precision = str(usr_args.get("mixed_precision") or cfg.get("mixed_precision", "bf16"))
    model_dtype = _mixed_precision_to_model_dtype(mixed_precision)

    dataset_stats_path = _resolve_dataset_stats_path(
        dataset_stats_path=usr_args.get("dataset_stats_path"),
    )

    action_horizon = _parse_optional_int(usr_args.get("action_horizon"))
    if action_horizon is None:
        eval_horizon = _parse_optional_int(cfg.EVALUATION.get("action_horizon"))
        action_horizon = eval_horizon if eval_horizon is not None else int(cfg.data.train.num_frames) - 1
    if action_horizon <= 0:
        raise ValueError(f"`action_horizon` must be positive, got {action_horizon}")

    replan_steps = _parse_optional_int(usr_args.get("replan_steps"))
    if replan_steps is None:
        replan_steps = int(cfg.EVALUATION.get("replan_steps", 8))

    num_inference_steps = _parse_optional_int(usr_args.get("num_inference_steps"))
    if num_inference_steps is None:
        num_inference_steps = int(cfg.EVALUATION.get("num_inference_steps", cfg.eval_num_inference_steps))

    sigma_shift = _parse_optional_float(usr_args.get("sigma_shift"))
    if sigma_shift is None:
        sigma_shift = _parse_optional_float(cfg.EVALUATION.get("sigma_shift"))

    seed = _parse_optional_int(usr_args.get("seed"))
    text_cfg_scale = float(usr_args.get("text_cfg_scale", cfg.EVALUATION.get("text_cfg_scale", 1.0)))
    negative_prompt = str(usr_args.get("negative_prompt", cfg.EVALUATION.get("negative_prompt", "")))
    rand_device = str(usr_args.get("rand_device", cfg.EVALUATION.get("rand_device", "cpu")))
    tiled = _parse_bool(usr_args.get("tiled", cfg.EVALUATION.get("tiled", False)))
    timing_enabled = _parse_bool(
        usr_args.get("timing_enabled", cfg.EVALUATION.get("timing_enabled", False))
    )

    policy = WorldActionRobotWinPolicy(
        model_cfg=cfg.model,
        processor_cfg=cfg.data.train.processor,
        checkpoint_path=str(checkpoint_path),
        dataset_stats_path=dataset_stats_path,
        device=device,
        model_dtype=model_dtype,
        action_horizon=action_horizon,
        replan_steps=replan_steps,
        num_inference_steps=num_inference_steps,
        sigma_shift=sigma_shift,
        seed=seed,
        text_cfg_scale=text_cfg_scale,
        negative_prompt=negative_prompt,
        rand_device=rand_device,
        tiled=tiled,
        timing_enabled=timing_enabled,
        num_video_frames=(int(cfg.data.train.num_frames) - 1) // int(cfg.data.train.action_video_freq_ratio) + 1,
        prompt_template=str(
            usr_args.get(
                "prompt_template",
                cfg.data.train.get(
                    "prompt_template",
                    "A video recorded from a robot's point of view executing the following instruction: {task}",
                ),
            )
        ),
        prompt_require_subtask=_parse_bool(
            usr_args.get(
                "prompt_require_subtask",
                cfg.data.train.get("prompt_require_subtask", False),
            )
        ),
        current_subtask=(
            None if _is_none_like(usr_args.get("current_subtask", None)) else str(usr_args.get("current_subtask"))
        ),
        compare_joint_action_diff=_parse_bool(
            usr_args.get(
                "compare_joint_action_diff",
                cfg.EVALUATION.get("compare_joint_action_diff", False),
            )
        ),
        compare_action_diff_each_chunk=_parse_bool(
            usr_args.get(
                "compare_action_diff_each_chunk",
                cfg.EVALUATION.get("compare_action_diff_each_chunk", False),
            )
        ),
        execute_action_from=usr_args.get(
            "execute_action_from",
            cfg.EVALUATION.get("execute_action_from", None),
        ),
        log_action_diff_per_step=_parse_bool(
            usr_args.get(
                "log_action_diff_per_step",
                cfg.EVALUATION.get("log_action_diff_per_step", False),
            )
        ),
        record_policy_actions=_parse_bool(
            usr_args.get(
                "record_policy_actions",
                cfg.EVALUATION.get("record_policy_actions", False),
            )
        ),
        eval_output_dir=usr_args.get("eval_output_dir", None),
    )
    return policy


def eval(TASK_ENV, model, observation: Optional[Dict[str, Any]]):
    obs = encode_obs(observation)
    model.step(TASK_ENV, obs)


def reset_model(model):
    model.reset()
