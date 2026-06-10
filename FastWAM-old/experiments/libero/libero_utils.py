"""Utils for evaluating policies in LIBERO simulation environments."""

import sys
from pathlib import Path

# Running scripts from this folder puts it on sys.path[0] and shadows the LIBERO package.
_experiments_libero_dir = Path(__file__).resolve().parent
if sys.path and Path(sys.path[0]).resolve() == _experiments_libero_dir:
    sys.path.pop(0)

import math
import time
import pathlib

import imageio
from PIL import Image, ImageDraw
import numpy as np
from libero.libero import get_libero_path
from libero.libero.envs import OffScreenRenderEnv, SubprocVectorEnv
from fastwam.utils.video_io import save_mp4

DATE = time.strftime("%Y_%m_%d")
DATE_TIME = time.strftime("%Y_%m_%d-%H_%M_%S")
LIBERO_ENV_RESOLUTION = 256  # resolution used to render training data


def get_libero_env(task, resolution, seed, env_num=1):
    """Initializes and returns the LIBERO environment, along with the task description."""
    task_description = task.language
    task_bddl_file = (
        pathlib.Path(get_libero_path("bddl_files"))
        / task.problem_folder
        / task.bddl_file
    )
    env_args = {
        "bddl_file_name": task_bddl_file,
        "camera_heights": resolution,
        "camera_widths": resolution,
    }
    if env_num > 1:
        env = SubprocVectorEnv([lambda: OffScreenRenderEnv(**env_args) for _ in range(env_num)])
    else:
        env = OffScreenRenderEnv(**env_args)
    env.seed(
        seed
    )  # IMPORTANT: seed seems to affect object positions even when using fixed initial state
    return env, task_description

def get_libero_dummy_action():
    """Get dummy/no-op action, used to roll out the simulation while the robot does nothing."""
    return [0, 0, 0, 0, 0, 0, -1]

def get_libero_image(obs):
    """Extracts image from observations and preprocesses it."""
    img = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])
    # IMPORTANT: rotate 180 degrees to match train preprocessing
    
    # [yc] wrist image
    wrist_img = np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1])
    # IMPORTANT: rotate 180 degrees to match train preprocessing
    
    return {
        "image": img,
        "wrist_image": wrist_img
    }

def save_rollout_video(rollout_dir, rollout_images, idx, success, task_description, log_file=None, fps=5):
    """Saves an MP4 replay of an episode."""
    processed_task_description = task_description.lower().replace(" ", "_").replace("\n", "_").replace(".", "_")[:50]
    frame_count = len(rollout_images)
    mp4_path = (
        f"{rollout_dir}/{DATE_TIME}--episode={idx}--success={success}"
        f"--frames={frame_count}--task={processed_task_description}.mp4"
    )
    video_writer = imageio.get_writer(mp4_path, fps=fps)
    for frame_idx, img in enumerate(rollout_images):
        if isinstance(img, dict):
            image = []
            for key, value in img.items():
                value_array = np.array(value) if isinstance(value, Image.Image) else value.copy()
                pil_img = Image.fromarray(value_array)
                draw = ImageDraw.Draw(pil_img)
                draw.text((10, 10), f"{key} frame={frame_idx}", fill=(255, 255, 255))
                image.append(np.array(pil_img))
            frame = np.concatenate(image, axis=1)
        elif isinstance(img, Image.Image):
            pil_img = img.convert("RGB")
            ImageDraw.Draw(pil_img).text((10, 10), f"frame={frame_idx}", fill=(255, 255, 255))
            frame = np.array(pil_img)
        else:
            frame = np.array(img)
            pil_img = Image.fromarray(frame)
            ImageDraw.Draw(pil_img).text((10, 10), f"frame={frame_idx}", fill=(255, 255, 255))
            frame = np.array(pil_img)
        video_writer.append_data(frame)
    video_writer.close()
    print(f"Saved rollout MP4 at path {mp4_path}")
    if log_file is not None:
        log_file.write(f"Saved rollout MP4 at path {mp4_path}\n")
    return mp4_path


def save_prediction_video(
    rollout_dir,
    gt_frames,
    pred_frames,
    idx,
    replan_idx,
    success,
    task_description,
    log_file=None,
    fps=5,
):
    """Saves an MP4 comparison of ground-truth and predicted future frames for one replanning clip."""
    num_frames = min(len(gt_frames), len(pred_frames))
    if num_frames <= 0:
        raise ValueError("Cannot save prediction video with empty GT/pred frame lists.")

    stitched_frames = []
    for gt_frame, pred_frame in zip(gt_frames[:num_frames], pred_frames[:num_frames]):
        if isinstance(gt_frame, dict):
            gt_images = []
            for value in gt_frame.values():
                value_array = np.array(value) if isinstance(value, Image.Image) else value.copy()
                gt_images.append(value_array)
            gt_image = np.concatenate(gt_images, axis=1)
        elif isinstance(gt_frame, Image.Image):
            gt_image = np.array(gt_frame.convert("RGB"))
        else:
            gt_image = np.array(gt_frame)

        if isinstance(pred_frame, Image.Image):
            pred_image = np.array(pred_frame.convert("RGB"))
        else:
            pred_image = np.array(pred_frame)

        target_h, target_w = pred_image.shape[:2]
        if gt_image.shape[:2] != (target_h, target_w):
            gt_image = np.array(
                Image.fromarray(gt_image).resize((target_w, target_h), resample=Image.BILINEAR)
            )

        gt_pil = Image.fromarray(gt_image)
        ImageDraw.Draw(gt_pil).text((10, 10), "gt", fill=(255, 255, 255))
        pred_pil = Image.fromarray(pred_image)
        ImageDraw.Draw(pred_pil).text((10, 10), "pred", fill=(255, 255, 255))
        stitched_frames.append(
            Image.fromarray(np.concatenate([np.array(pred_pil), np.array(gt_pil)], axis=0))
        )

    processed_task_description = task_description.lower().replace(" ", "_").replace("\n", "_").replace(".", "_")[:50]
    try:
        replan_tag = f"{int(replan_idx):04d}"
    except (TypeError, ValueError):
        replan_tag = str(replan_idx)
    mp4_path = (
        f"{rollout_dir}/{DATE_TIME}--episode={idx}--success={success}"
        f"--frames={num_frames}--task={processed_task_description}--replan={replan_tag}--gt-pred.mp4"
    )
    save_mp4(stitched_frames, mp4_path, fps=fps)
    print(f"Saved predicted future comparison MP4 at path {mp4_path}")
    if log_file is not None:
        log_file.write(f"Saved predicted future comparison MP4 at path {mp4_path}\n")
    return mp4_path


def _frame_to_rgb_array(frame):
    if isinstance(frame, dict):
        images = []
        for value in frame.values():
            value_array = np.array(value) if isinstance(value, Image.Image) else value.copy()
            images.append(value_array)
        return np.concatenate(images, axis=1)
    if isinstance(frame, Image.Image):
        return np.array(frame.convert("RGB"))
    return np.array(frame)


def save_dual_action_chunk_video(
    rollout_dir,
    joint_frames,
    action_only_frames,
    idx,
    replan_idx,
    success,
    task_description,
    per_step_max_abs=None,
    per_step_l2=None,
    log_file=None,
    fps=5,
):
    """Save side-by-side joint/action-only chunk rollouts with per-step diff overlay."""
    if len(joint_frames) == 0 or len(action_only_frames) == 0:
        raise ValueError("Cannot save dual action chunk video with empty frame lists.")

    total_frames = max(len(joint_frames), len(action_only_frames))
    joint_last = joint_frames[-1]
    action_last = action_only_frames[-1]
    stitched_frames = []

    for frame_idx in range(total_frames):
        joint_frame = joint_frames[frame_idx] if frame_idx < len(joint_frames) else joint_last
        action_frame = action_only_frames[frame_idx] if frame_idx < len(action_only_frames) else action_last
        joint_image = _frame_to_rgb_array(joint_frame)
        action_image = _frame_to_rgb_array(action_frame)

        target_h = min(joint_image.shape[0], action_image.shape[0])
        if joint_image.shape[0] != target_h:
            joint_image = np.array(
                Image.fromarray(joint_image).resize(
                    (joint_image.shape[1], target_h), resample=Image.BILINEAR
                )
            )
        if action_image.shape[0] != target_h:
            action_image = np.array(
                Image.fromarray(action_image).resize(
                    (action_image.shape[1], target_h), resample=Image.BILINEAR
                )
            )

        joint_pil = Image.fromarray(joint_image)
        ImageDraw.Draw(joint_pil).text((10, 10), "joint", fill=(255, 255, 255))
        action_pil = Image.fromarray(action_image)
        ImageDraw.Draw(action_pil).text((10, 10), "action_only", fill=(255, 255, 255))

        concat = np.concatenate([np.array(joint_pil), np.array(action_pil)], axis=1)
        concat_pil = Image.fromarray(concat)
        draw = ImageDraw.Draw(concat_pil)
        if frame_idx == 0:
            diff_text = "step=0 pre-action"
        else:
            diff_idx = frame_idx - 1
            max_abs_text = "n/a"
            l2_text = "n/a"
            if per_step_max_abs is not None and diff_idx < len(per_step_max_abs):
                max_abs_text = f"{float(per_step_max_abs[diff_idx]):.6f}"
            if per_step_l2 is not None and diff_idx < len(per_step_l2):
                l2_text = f"{float(per_step_l2[diff_idx]):.6f}"
            diff_text = f"step={frame_idx} diff_max_abs={max_abs_text} diff_l2={l2_text}"
        draw.text((10, target_h - 20), diff_text, fill=(255, 255, 255))
        stitched_frames.append(concat_pil)

    processed_task_description = task_description.lower().replace(" ", "_").replace("\n", "_").replace(".", "_")[:50]
    replan_tag = f"{int(replan_idx):04d}"
    mp4_path = (
        f"{rollout_dir}/{DATE_TIME}--episode={idx}--success={success}"
        f"--frames={total_frames}--task={processed_task_description}--replan={replan_tag}--joint-vs-action.mp4"
    )
    save_mp4(stitched_frames, mp4_path, fps=fps)
    print(f"Saved dual action chunk rollout MP4 at path {mp4_path}")
    if log_file is not None:
        log_file.write(f"Saved dual action chunk rollout MP4 at path {mp4_path}\n")
    return mp4_path

def save_dual_action_chunk_images(
    rollout_dir,
    joint_frames,
    action_only_frames,
    idx,
    replan_idx,
    task_description,
    per_step_max_abs=None,
    per_step_l2=None,
    diff_threshold=None,
    context_frames=2,
):
    """Save per-step side-by-side images with diff in filename.

    If `diff_threshold` is set, only saves frames within `context_frames` of
    steps where max_abs diff exceeds the threshold.
    """
    if len(joint_frames) == 0 or len(action_only_frames) == 0:
        return []

    total_frames = max(len(joint_frames), len(action_only_frames))
    joint_last = joint_frames[-1]
    action_last = action_only_frames[-1]
    processed_task = task_description.lower().replace(" ", "_").replace("\n", "_").replace(".", "_")[:40]
    replan_tag = f"{int(replan_idx):04d}"

    # Determine which frame indices to save
    if diff_threshold is not None and per_step_max_abs is not None:
        save_indices = set()
        for diff_idx, val in enumerate(per_step_max_abs):
            if float(val) >= float(diff_threshold):
                trigger_frame = diff_idx + 1  # frame_idx corresponding to this diff step
                for offset in range(-context_frames, context_frames + 1):
                    candidate = trigger_frame + offset
                    if 0 <= candidate < total_frames:
                        save_indices.add(candidate)
    else:
        save_indices = set(range(total_frames))

    saved_paths = []
    for frame_idx in sorted(save_indices):
        joint_frame = joint_frames[frame_idx] if frame_idx < len(joint_frames) else joint_last
        action_frame = action_only_frames[frame_idx] if frame_idx < len(action_only_frames) else action_last
        joint_image = _frame_to_rgb_array(joint_frame)
        action_image = _frame_to_rgb_array(action_frame)

        target_h = min(joint_image.shape[0], action_image.shape[0])
        if joint_image.shape[0] != target_h:
            joint_image = np.array(
                Image.fromarray(joint_image).resize(
                    (joint_image.shape[1], target_h), resample=Image.BILINEAR
                )
            )
        if action_image.shape[0] != target_h:
            action_image = np.array(
                Image.fromarray(action_image).resize(
                    (action_image.shape[1], target_h), resample=Image.BILINEAR
                )
            )

        joint_pil = Image.fromarray(joint_image)
        ImageDraw.Draw(joint_pil).text((10, 10), "joint", fill=(255, 255, 255))
        action_pil = Image.fromarray(action_image)
        ImageDraw.Draw(action_pil).text((10, 10), "action_only", fill=(255, 255, 255))

        concat = np.concatenate([np.array(joint_pil), np.array(action_pil)], axis=1)
        concat_pil = Image.fromarray(concat)
        draw = ImageDraw.Draw(concat_pil)

        if frame_idx == 0:
            diff_text = "step=0 pre-action"
            max_abs_val = 0.0
            l2_val = 0.0
        else:
            diff_idx = frame_idx - 1
            max_abs_val = float(per_step_max_abs[diff_idx]) if per_step_max_abs is not None and diff_idx < len(per_step_max_abs) else 0.0
            l2_val = float(per_step_l2[diff_idx]) if per_step_l2 is not None and diff_idx < len(per_step_l2) else 0.0
            diff_text = f"step={frame_idx} diff_max_abs={max_abs_val:.6f} diff_l2={l2_val:.6f}"
        draw.text((10, target_h - 20), diff_text, fill=(255, 255, 255))

        img_path = (
            f"{rollout_dir}/{idx}--replan={replan_tag}--step={frame_idx:03d}"
            f"--maxabs={max_abs_val:.4f}--l2={l2_val:.4f}"
            f"--task={processed_task}.png"
        )
        concat_pil.save(img_path)
        saved_paths.append(img_path)

    if saved_paths:
        print(f"Saved {len(saved_paths)} dual action chunk images in {rollout_dir} (threshold={diff_threshold})")
    return saved_paths


def binarize_gripper_open(open_val: np.ndarray | float) -> np.ndarray:
    arr = np.asarray(open_val, dtype=np.float32).reshape(-1)
    v = float(arr[0])
    bin_val = (v > 0.5)
    return np.asarray(bin_val, dtype=np.float32)


def quat2axisangle(quat):
    """
    Copied from robosuite: https://github.com/ARISE-Initiative/robosuite/blob/eafb81f54ffc104f905ee48a16bb15f059176ad3/robosuite/utils/transform_utils.py#L490C1-L512C55

    Converts quaternion to axis-angle format.
    Returns a unit vector direction scaled by its angle in radians.

    Args:
        quat (np.array): (x,y,z,w) vec4 float angles

    Returns:
        np.array: (ax,ay,az) axis-angle exponential coordinates
    """
    # clip quaternion
    if quat[3] > 1.0:
        quat[3] = 1.0
    elif quat[3] < -1.0:
        quat[3] = -1.0

    den = np.sqrt(1.0 - quat[3] * quat[3])
    if math.isclose(den, 0.0):
        # This is (close to) a zero degree rotation, immediately return
        return np.zeros(3)

    return (quat[:3] * 2.0 * math.acos(quat[3])) / den

def invert_gripper_action(action):
    """
    Flips the sign of the gripper action (last dimension of action vector).
    This is necessary for some environments where -1 = open, +1 = close, since
    the RLDS dataloader aligns gripper actions such that 0 = close, 1 = open.
    """
    action[..., -1] = action[..., -1] * -1.0
    return action
