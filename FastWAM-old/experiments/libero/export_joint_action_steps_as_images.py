import argparse
from pathlib import Path
import re

import numpy as np
from PIL import Image, ImageDraw
import imageio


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


def _read_frame(reader, frame_idx: int) -> np.ndarray:
    frame = reader.get_data(frame_idx)
    if frame.ndim == 2:
        frame = np.stack([frame] * 3, axis=-1)
    return frame.astype(np.uint8)


def _save_step_frames(
    joint_video: Path,
    action_video: Path,
    out_dir: Path,
    task_id: int,
    trial_idx: int,
    start_step: int,
    end_step: int,
    save_side_by_side: bool,
    save_individual: bool,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    joint_reader = imageio.get_reader(str(joint_video))
    action_reader = imageio.get_reader(str(action_video))
    try:
        joint_count = int(joint_reader.count_frames())
        action_count = int(action_reader.count_frames())
        max_available = min(joint_count, action_count) - 1
        if max_available < 0:
            raise ValueError("Video has no frames.")

        start = max(0, int(start_step))
        end = min(int(end_step), max_available)
        if start > end:
            raise ValueError(
                f"Invalid range after clamping: start={start}, end={end}, max_available={max_available}."
            )

        joint_success = _extract_success_flag(joint_video.name)
        action_success = _extract_success_flag(action_video.name)

        for step in range(start, end + 1):
            joint_frame = _read_frame(joint_reader, step)
            action_frame = _read_frame(action_reader, step)

            h = min(joint_frame.shape[0], action_frame.shape[0])
            if joint_frame.shape[0] != h:
                joint_frame = np.array(Image.fromarray(joint_frame).resize((joint_frame.shape[1], h), Image.BILINEAR))
            if action_frame.shape[0] != h:
                action_frame = np.array(
                    Image.fromarray(action_frame).resize((action_frame.shape[1], h), Image.BILINEAR)
                )

            joint_img = Image.fromarray(joint_frame)
            action_img = Image.fromarray(action_frame)
            ImageDraw.Draw(joint_img).text((10, 10), f"joint success={joint_success}", fill=(255, 255, 255))
            ImageDraw.Draw(action_img).text((10, 10), f"action_only success={action_success}", fill=(255, 255, 255))

            base = f"task{task_id}_trial{trial_idx:03d}_step{step:04d}"
            if save_individual:
                joint_img.save(out_dir / f"{base}__joint.png")
                action_img.save(out_dir / f"{base}__action_only.png")

            if save_side_by_side:
                concat = np.concatenate([np.array(joint_img), np.array(action_img)], axis=1)
                concat_img = Image.fromarray(concat)
                ImageDraw.Draw(concat_img).text(
                    (10, h - 22),
                    f"step={step}",
                    fill=(255, 255, 255),
                )
                concat_img.save(out_dir / f"{base}__joint_vs_action.png")
    finally:
        joint_reader.close()
        action_reader.close()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Export selected step range as images for joint vs action-only rollout videos."
    )
    parser.add_argument("--run-root", type=Path, required=True, help="Root dir like .../joint_vs_action_only_YYYYMMDD_HHMMSS")
    parser.add_argument("--task-suite", type=str, default="libero_10")
    parser.add_argument("--task-id", type=int, default=0)
    parser.add_argument("--trial-idx", type=int, required=True)
    parser.add_argument("--step-start", type=int, required=True)
    parser.add_argument("--step-end", type=int, required=True)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--no-side-by-side", action="store_true", help="Do not save side-by-side images.")
    parser.add_argument("--no-individual", action="store_true", help="Do not save individual branch images.")
    args = parser.parse_args()

    joint_videos_dir = args.run_root / "joint_only" / args.task_suite / "videos"
    action_videos_dir = args.run_root / "action_only" / args.task_suite / "videos"
    if not joint_videos_dir.exists():
        raise FileNotFoundError(f"Joint videos dir not found: {joint_videos_dir}")
    if not action_videos_dir.exists():
        raise FileNotFoundError(f"Action-only videos dir not found: {action_videos_dir}")

    joint_video = _find_trial_video(joint_videos_dir, args.task_id, args.trial_idx)
    action_video = _find_trial_video(action_videos_dir, args.task_id, args.trial_idx)

    output_dir = (
        args.output_dir
        if args.output_dir is not None
        else args.run_root / "analysis" / f"trial_{args.trial_idx:03d}_steps_{args.step_start}_{args.step_end}"
    )
    _save_step_frames(
        joint_video=joint_video,
        action_video=action_video,
        out_dir=output_dir,
        task_id=args.task_id,
        trial_idx=args.trial_idx,
        start_step=args.step_start,
        end_step=args.step_end,
        save_side_by_side=not args.no_side_by_side,
        save_individual=not args.no_individual,
    )

    print(f"Joint video: {joint_video}")
    print(f"Action-only video: {action_video}")
    print(f"Saved images to: {output_dir}")


if __name__ == "__main__":
    main()
