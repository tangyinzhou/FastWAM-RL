import argparse
import json
from io import BytesIO
from pathlib import Path
import re

import imageio
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw


def _find_trial_video(videos_dir: Path, task_id: int, trial_idx: int) -> Path:
    token = f"episode=task{task_id}_trial{trial_idx}"
    candidates = sorted([p for p in videos_dir.glob("*.mp4") if token in p.name])
    if not candidates:
        raise FileNotFoundError(f"No video found in {videos_dir} with token `{token}`.")
    candidates = sorted(candidates, key=lambda p: p.stat().st_mtime, reverse=True)
    return candidates[0]


def _extract_success_flag(video_name: str) -> str:
    m = re.search(r"success=(True|False)", video_name)
    return m.group(1) if m else "Unknown"


def _load_trial_actions(results_json: Path, trial_idx: int) -> np.ndarray:
    with results_json.open("r", encoding="utf-8") as f:
        data = json.load(f)
    per_trial = data.get("policy_actions_per_trial", [])
    for item in per_trial:
        if int(item.get("trial_idx", -1)) == int(trial_idx):
            return np.asarray(item.get("actions", []), dtype=np.float32)
    return np.zeros((0, 0), dtype=np.float32)


def _render_diff_plot(
    per_step_l2: np.ndarray,
    per_step_max_abs: np.ndarray,
    current_step: int,
    width: int,
    height: int,
) -> np.ndarray:
    fig = plt.figure(figsize=(width / 100.0, height / 100.0), dpi=100)
    ax1 = fig.add_subplot(2, 1, 1)
    ax2 = fig.add_subplot(2, 1, 2, sharex=ax1)

    steps = np.arange(len(per_step_l2), dtype=np.int32)
    shown = min(current_step + 1, len(steps))

    ax1.plot(steps, per_step_l2, color="#1f77b4", alpha=0.35, linewidth=1.0, label="L2(all)")
    if shown > 0:
        ax1.plot(steps[:shown], per_step_l2[:shown], color="#1f77b4", linewidth=2.0, label="L2(seen)")
        ax1.axvline(shown - 1, linestyle="--", color="k", linewidth=1.0)
    ax1.set_ylabel("L2")
    ax1.grid(alpha=0.3)
    ax1.legend(loc="upper right", fontsize=8)

    ax2.plot(steps, per_step_max_abs, color="#d62728", alpha=0.35, linewidth=1.0, label="MaxAbs(all)")
    if shown > 0:
        ax2.plot(steps[:shown], per_step_max_abs[:shown], color="#d62728", linewidth=2.0, label="MaxAbs(seen)")
        ax2.axvline(shown - 1, linestyle="--", color="k", linewidth=1.0)
    ax2.set_ylabel("MaxAbs")
    ax2.set_xlabel("Step")
    ax2.grid(alpha=0.3)
    ax2.legend(loc="upper right", fontsize=8)

    fig.tight_layout()
    buffer = BytesIO()
    fig.savefig(buffer, format="png")
    plt.close(fig)
    buffer.seek(0)
    return np.array(Image.open(buffer).convert("RGB"))


def _resize_to_height(img: np.ndarray, target_h: int) -> np.ndarray:
    if img.shape[0] == target_h:
        return img
    pil = Image.fromarray(img)
    new_w = int(round(img.shape[1] * (target_h / float(img.shape[0]))))
    return np.array(pil.resize((new_w, target_h), Image.BILINEAR))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Create a video for one trial with joint/action-only rollout and stepwise diff curves."
    )
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--task-suite", type=str, default="libero_10")
    parser.add_argument("--task-id", type=int, default=0)
    parser.add_argument("--trial-idx", type=int, required=True)
    parser.add_argument("--fps", type=int, default=24)
    parser.add_argument("--output-path", type=Path, default=None)
    parser.add_argument("--plot-height", type=int, default=320)
    args = parser.parse_args()

    joint_videos_dir = args.run_root / "joint_only" / args.task_suite / "videos"
    action_videos_dir = args.run_root / "action_only" / args.task_suite / "videos"
    joint_results_json = args.run_root / "joint_only" / args.task_suite / f"gpu0_task{args.task_id}_results.json"
    action_results_json = args.run_root / "action_only" / args.task_suite / f"gpu0_task{args.task_id}_results.json"

    joint_video = _find_trial_video(joint_videos_dir, args.task_id, args.trial_idx)
    action_video = _find_trial_video(action_videos_dir, args.task_id, args.trial_idx)
    joint_actions = _load_trial_actions(joint_results_json, args.trial_idx)
    action_actions = _load_trial_actions(action_results_json, args.trial_idx)

    aligned_steps = int(min(joint_actions.shape[0] if joint_actions.ndim == 2 else 0, action_actions.shape[0] if action_actions.ndim == 2 else 0))
    aligned_dims = int(min(joint_actions.shape[1] if joint_actions.ndim == 2 else 0, action_actions.shape[1] if action_actions.ndim == 2 else 0))
    if aligned_steps > 0 and aligned_dims > 0:
        diff = joint_actions[:aligned_steps, :aligned_dims] - action_actions[:aligned_steps, :aligned_dims]
        per_step_l2 = np.linalg.norm(diff, axis=-1)
        per_step_max_abs = np.max(np.abs(diff), axis=-1)
    else:
        per_step_l2 = np.zeros((1,), dtype=np.float32)
        per_step_max_abs = np.zeros((1,), dtype=np.float32)

    if args.output_path is None:
        out_dir = args.run_root / "analysis"
        out_dir.mkdir(parents=True, exist_ok=True)
        output_path = out_dir / f"trial_{args.trial_idx:03d}_joint_action_diff_video.mp4"
    else:
        output_path = args.output_path
        output_path.parent.mkdir(parents=True, exist_ok=True)

    joint_reader = imageio.get_reader(str(joint_video))
    action_reader = imageio.get_reader(str(action_video))
    writer = imageio.get_writer(str(output_path), fps=args.fps)
    try:
        frame_count = int(min(joint_reader.count_frames(), action_reader.count_frames()))
        joint_success = _extract_success_flag(joint_video.name)
        action_success = _extract_success_flag(action_video.name)

        for step in range(frame_count):
            joint_frame = joint_reader.get_data(step)
            action_frame = action_reader.get_data(step)

            target_h = min(joint_frame.shape[0], action_frame.shape[0])
            joint_frame = _resize_to_height(joint_frame, target_h)
            action_frame = _resize_to_height(action_frame, target_h)

            joint_img = Image.fromarray(joint_frame)
            action_img = Image.fromarray(action_frame)
            ImageDraw.Draw(joint_img).text((10, 10), f"joint success={joint_success}", fill=(255, 255, 255))
            ImageDraw.Draw(action_img).text((10, 10), f"action_only success={action_success}", fill=(255, 255, 255))

            top = np.concatenate([np.array(joint_img), np.array(action_img)], axis=1)
            plot = _render_diff_plot(
                per_step_l2=per_step_l2,
                per_step_max_abs=per_step_max_abs,
                current_step=min(step, len(per_step_l2) - 1),
                width=top.shape[1],
                height=args.plot_height,
            )
            panel = np.concatenate([top, plot], axis=0)
            panel_img = Image.fromarray(panel)
            current_idx = min(step, len(per_step_l2) - 1)
            cur_l2 = float(per_step_l2[current_idx])
            cur_max_abs = float(per_step_max_abs[current_idx])
            ImageDraw.Draw(panel_img).text(
                (10, target_h + 10),
                f"step={step}  diff_l2={cur_l2:.6f}  diff_max_abs={cur_max_abs:.6f}",
                fill=(255, 255, 255),
            )
            writer.append_data(np.array(panel_img))
    finally:
        joint_reader.close()
        action_reader.close()
        writer.close()

    print(f"Joint video: {joint_video}")
    print(f"Action-only video: {action_video}")
    print(f"Output video: {output_path}")


if __name__ == "__main__":
    main()
import argparse
import json
import re
from pathlib import Path

import imageio
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image


def _find_trial_video(videos_dir: Path, task_id: int, trial_idx: int) -> Path:
    token = f"episode=task{task_id}_trial{trial_idx}"
    candidates = sorted([p for p in videos_dir.glob("*.mp4") if token in p.name])
    if len(candidates) == 0:
        raise FileNotFoundError(f"No video found in {videos_dir} with token `{token}`.")
    if len(candidates) > 1:
        candidates = sorted(candidates, key=lambda p: p.stat().st_mtime, reverse=True)
    return candidates[0]


def _extract_success_flag(video_name: str) -> str:
    m = re.search(r"success=(True|False)", video_name)
    return m.group(1) if m else "Unknown"


def _load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _load_trial_actions(results_json: Path, trial_idx: int) -> np.ndarray:
    data = _load_json(results_json)
    for item in data.get("policy_actions_per_trial", []):
        if int(item.get("trial_idx", -1)) == int(trial_idx):
            return np.asarray(item.get("actions", []), dtype=np.float32)
    return np.zeros((0, 0), dtype=np.float32)


def _to_rgb(frame: np.ndarray) -> np.ndarray:
    if frame.ndim == 2:
        frame = np.stack([frame] * 3, axis=-1)
    return frame.astype(np.uint8)


def _resize_height_keep_ratio(frame: np.ndarray, target_h: int) -> np.ndarray:
    if frame.shape[0] == target_h:
        return frame
    pil = Image.fromarray(frame)
    new_w = int(round(frame.shape[1] * target_h / max(frame.shape[0], 1)))
    return np.array(pil.resize((new_w, target_h), Image.BILINEAR))


def _plot_to_array(
    joint_frame: np.ndarray,
    action_frame: np.ndarray,
    per_step_l2: np.ndarray,
    per_step_max_abs: np.ndarray,
    current_step: int,
    trial_idx: int,
    joint_success: str,
    action_success: str,
) -> np.ndarray:
    steps = np.arange(len(per_step_l2))
    fig = plt.figure(figsize=(16, 9), dpi=120)
    gs = fig.add_gridspec(2, 1, height_ratios=[3, 2])

    ax0 = fig.add_subplot(gs[0, 0])
    h = min(joint_frame.shape[0], action_frame.shape[0])
    joint_vis = _resize_height_keep_ratio(joint_frame, h)
    action_vis = _resize_height_keep_ratio(action_frame, h)
    canvas = np.concatenate([joint_vis, action_vis], axis=1)
    ax0.imshow(canvas)
    ax0.axis("off")
    ax0.text(10, 20, f"joint success={joint_success}", color="white", fontsize=10)
    ax0.text(joint_vis.shape[1] + 10, 20, f"action_only success={action_success}", color="white", fontsize=10)
    ax0.text(10, h - 12, f"trial={trial_idx} frame_step={current_step}", color="white", fontsize=10)

    ax1 = fig.add_subplot(gs[1, 0])
    if len(steps) > 0:
        ax1.plot(steps, per_step_l2, label="per_step_l2", linewidth=1.8)
        ax1.plot(steps, per_step_max_abs, label="per_step_max_abs", linewidth=1.8)
        step_marker = int(np.clip(current_step, 0, len(steps) - 1))
        ax1.axvline(step_marker, color="red", linestyle="--", linewidth=1.2, label="current_step")
    ax1.set_xlabel("step")
    ax1.set_ylabel("diff")
    ax1.set_title("Joint vs Action-only action diff curve")
    ax1.grid(alpha=0.3)
    ax1.legend(loc="upper right")

    fig.tight_layout()
    fig.canvas.draw()
    w, h = fig.canvas.get_width_height()
    arr = np.frombuffer(fig.canvas.buffer_rgba(), dtype=np.uint8).reshape(h, w, 4)[..., :3].copy()
    plt.close(fig)
    return arr


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Create a single video with joint/action-only rollout and per-step action diff curves."
    )
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--task-suite", type=str, default="libero_10")
    parser.add_argument("--task-id", type=int, default=0)
    parser.add_argument("--trial-idx", type=int, required=True)
    parser.add_argument("--output-path", type=Path, default=None)
    parser.add_argument("--fps", type=int, default=10)
    args = parser.parse_args()

    joint_videos_dir = args.run_root / "joint_only" / args.task_suite / "videos"
    action_videos_dir = args.run_root / "action_only" / args.task_suite / "videos"
    joint_results_json = args.run_root / "joint_only" / args.task_suite / f"gpu0_task{args.task_id}_results.json"
    action_results_json = args.run_root / "action_only" / args.task_suite / f"gpu0_task{args.task_id}_results.json"

    joint_video = _find_trial_video(joint_videos_dir, args.task_id, args.trial_idx)
    action_video = _find_trial_video(action_videos_dir, args.task_id, args.trial_idx)
    joint_success = _extract_success_flag(joint_video.name)
    action_success = _extract_success_flag(action_video.name)

    joint_actions = _load_trial_actions(joint_results_json, args.trial_idx)
    action_actions = _load_trial_actions(action_results_json, args.trial_idx)

    if joint_actions.ndim == 2 and action_actions.ndim == 2:
        aligned_steps = int(min(joint_actions.shape[0], action_actions.shape[0]))
        aligned_dims = int(min(joint_actions.shape[1], action_actions.shape[1]))
    else:
        aligned_steps = 0
        aligned_dims = 0

    if aligned_steps > 0 and aligned_dims > 0:
        diff = joint_actions[:aligned_steps, :aligned_dims] - action_actions[:aligned_steps, :aligned_dims]
        per_step_l2 = np.linalg.norm(diff, axis=-1)
        per_step_max_abs = np.max(np.abs(diff), axis=-1)
    else:
        per_step_l2 = np.zeros((1,), dtype=np.float32)
        per_step_max_abs = np.zeros((1,), dtype=np.float32)

    out_path = (
        args.output_path
        if args.output_path is not None
        else args.run_root / "analysis" / f"trial_{args.trial_idx:03d}_joint_action_diff_video.mp4"
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)

    joint_reader = imageio.get_reader(str(joint_video))
    action_reader = imageio.get_reader(str(action_video))
    writer = imageio.get_writer(str(out_path), fps=int(args.fps))

    try:
        frame_count = min(int(joint_reader.count_frames()), int(action_reader.count_frames()))
        for frame_idx in range(frame_count):
            jf = _to_rgb(joint_reader.get_data(frame_idx))
            af = _to_rgb(action_reader.get_data(frame_idx))
            current_step = min(frame_idx, max(len(per_step_l2) - 1, 0))
            panel = _plot_to_array(
                joint_frame=jf,
                action_frame=af,
                per_step_l2=per_step_l2,
                per_step_max_abs=per_step_max_abs,
                current_step=current_step,
                trial_idx=int(args.trial_idx),
                joint_success=joint_success,
                action_success=action_success,
            )
            writer.append_data(panel)
    finally:
        writer.close()
        joint_reader.close()
        action_reader.close()

    print(f"Joint video: {joint_video}")
    print(f"Action-only video: {action_video}")
    print(f"Saved merged diff video to: {out_path}")


if __name__ == "__main__":
    main()
