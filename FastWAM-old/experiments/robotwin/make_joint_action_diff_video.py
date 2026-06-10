import argparse
import json
from io import BytesIO
from pathlib import Path
import re
from typing import Any

import imageio
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw


def _find_episode_video(run_dir: Path, episode_idx: int) -> Path:
    candidates = sorted(run_dir.glob(f"episode{episode_idx}_randomized-*_success-*.mp4"))
    if not candidates:
        fallback = run_dir / f"episode{episode_idx}.mp4"
        if fallback.exists():
            return fallback
        raise FileNotFoundError(f"No episode video found in {run_dir} for episode{episode_idx}.")
    candidates = sorted(candidates, key=lambda p: p.stat().st_mtime, reverse=True)
    return candidates[0]


def _extract_success_flag(video_name: str) -> str:
    match = re.search(r"success-(true|false)", video_name.lower())
    return match.group(1) if match else "unknown"


def _load_episode_actions(run_dir: Path, episode_idx: int) -> np.ndarray:
    report_path = run_dir / "joint_action_diff_report.json"
    if not report_path.exists():
        raise FileNotFoundError(
            f"Missing {report_path}. Please run eval with EVALUATION.record_policy_actions=true."
        )
    with report_path.open("r", encoding="utf-8") as f:
        payload = json.load(f)
    for episode in payload.get("episodes", []):
        if int(episode.get("episode_idx", -1)) == int(episode_idx):
            return np.asarray(episode.get("policy_actions", []), dtype=np.float32)
    return np.zeros((0, 0), dtype=np.float32)


def _resize_to_height(img: np.ndarray, target_h: int) -> np.ndarray:
    if img.shape[0] == target_h:
        return img
    pil = Image.fromarray(img)
    new_w = int(round(img.shape[1] * (target_h / float(max(img.shape[0], 1)))))
    return np.array(pil.resize((new_w, target_h), Image.BILINEAR))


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
        ax2.plot(
            steps[:shown],
            per_step_max_abs[:shown],
            color="#d62728",
            linewidth=2.0,
            label="MaxAbs(seen)",
        )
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


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Create RobotWin joint/action-only comparison video with dynamic diff curves."
    )
    parser.add_argument("--joint-run-dir", type=Path, required=True)
    parser.add_argument("--action-only-run-dir", type=Path, required=True)
    parser.add_argument("--episode-idx", type=int, required=True)
    parser.add_argument("--fps", type=int, default=24)
    parser.add_argument("--plot-height", type=int, default=320)
    parser.add_argument("--output-path", type=Path, default=None)
    args = parser.parse_args()

    joint_video = _find_episode_video(args.joint_run_dir, args.episode_idx)
    action_video = _find_episode_video(args.action_only_run_dir, args.episode_idx)
    joint_actions = _load_episode_actions(args.joint_run_dir, args.episode_idx)
    action_actions = _load_episode_actions(args.action_only_run_dir, args.episode_idx)

    aligned_steps = int(
        min(
            joint_actions.shape[0] if joint_actions.ndim == 2 else 0,
            action_actions.shape[0] if action_actions.ndim == 2 else 0,
        )
    )
    aligned_dims = int(
        min(
            joint_actions.shape[1] if joint_actions.ndim == 2 else 0,
            action_actions.shape[1] if action_actions.ndim == 2 else 0,
        )
    )
    if aligned_steps > 0 and aligned_dims > 0:
        diff = joint_actions[:aligned_steps, :aligned_dims] - action_actions[:aligned_steps, :aligned_dims]
        per_step_l2 = np.linalg.norm(diff, axis=-1)
        per_step_max_abs = np.max(np.abs(diff), axis=-1)
    else:
        per_step_l2 = np.zeros((1,), dtype=np.float32)
        per_step_max_abs = np.zeros((1,), dtype=np.float32)

    if args.output_path is None:
        output_dir = args.joint_run_dir.parent / "analysis"
        output_dir.mkdir(parents=True, exist_ok=True)
        output_path = output_dir / f"episode_{args.episode_idx:03d}_joint_action_diff_video.mp4"
    else:
        output_path = args.output_path
        output_path.parent.mkdir(parents=True, exist_ok=True)

    joint_success = _extract_success_flag(joint_video.name)
    action_success = _extract_success_flag(action_video.name)

    joint_reader = imageio.get_reader(str(joint_video))
    action_reader = imageio.get_reader(str(action_video))
    writer = imageio.get_writer(str(output_path), fps=args.fps)
    try:
        frame_count = int(min(joint_reader.count_frames(), action_reader.count_frames()))
        for step in range(frame_count):
            joint_frame = joint_reader.get_data(step)
            action_frame = action_reader.get_data(step)

            target_h = min(joint_frame.shape[0], action_frame.shape[0])
            joint_frame = _resize_to_height(joint_frame, target_h)
            action_frame = _resize_to_height(action_frame, target_h)

            joint_img = Image.fromarray(joint_frame)
            action_img = Image.fromarray(action_frame)
            ImageDraw.Draw(joint_img).text((10, 10), f"joint success={joint_success}", fill=(255, 255, 255))
            ImageDraw.Draw(action_img).text(
                (10, 10), f"action_only success={action_success}", fill=(255, 255, 255)
            )

            top = np.concatenate([np.array(joint_img), np.array(action_img)], axis=1)
            current_idx = min(step, len(per_step_l2) - 1)
            plot = _render_diff_plot(
                per_step_l2=per_step_l2,
                per_step_max_abs=per_step_max_abs,
                current_step=current_idx,
                width=top.shape[1],
                height=args.plot_height,
            )
            panel = np.concatenate([top, plot], axis=0)
            panel_img = Image.fromarray(panel)
            ImageDraw.Draw(panel_img).text(
                (10, target_h + 10),
                (
                    f"episode={args.episode_idx} step={step}  "
                    f"diff_l2={float(per_step_l2[current_idx]):.6f}  "
                    f"diff_max_abs={float(per_step_max_abs[current_idx]):.6f}"
                ),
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
