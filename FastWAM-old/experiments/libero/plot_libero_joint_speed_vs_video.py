import argparse
import json
from pathlib import Path

import av
import imageio.v2 as imageio
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create synchronized analysis videos: top is episode video, bottom shows motion curves."
    )
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=Path("data/libero_mujoco3.3.2/libero_10_no_noops_lerobot"),
        help="Path to one LeRobot subset directory.",
    )
    parser.add_argument(
        "--camera-key",
        type=str,
        default="observation.images.image",
        help="Video camera key folder name under videos/chunk-xxx. Falls back automatically if missing.",
    )
    parser.add_argument(
        "--num-episodes",
        type=int,
        default=3,
        help="How many episodes to sample if --episode-indices is not set.",
    )
    parser.add_argument(
        "--episode-indices",
        type=int,
        nargs="*",
        default=None,
        help="Explicit episode indices to visualize. Overrides --num-episodes.",
    )
    parser.add_argument(
        "--output-kind",
        type=str,
        choices=["video", "png", "both"],
        default="video",
        help="Choose output artifact type.",
    )
    parser.add_argument(
        "--num-thumbnails",
        type=int,
        default=8,
        help="How many thumbnails for static png (only used in png/both mode).",
    )
    parser.add_argument(
        "--video-fps",
        type=float,
        default=0.0,
        help="Override output fps for analysis video. <=0 means use source fps.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("evaluate_results/libero/joint_speed_vs_video"),
        help="Output directory for figures and CSVs.",
    )
    return parser.parse_args()


def read_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def read_episodes_meta(path: Path) -> dict[int, dict]:
    episode_meta = {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            episode_meta[int(row["episode_index"])] = row
    return episode_meta


def pick_episode_indices(total_episodes: int, num_episodes: int) -> list[int]:
    if num_episodes <= 0:
        raise ValueError("--num-episodes must be positive.")
    if num_episodes >= total_episodes:
        return list(range(total_episodes))
    picks = np.linspace(0, total_episodes - 1, num=num_episodes, dtype=int)
    return sorted(set(int(x) for x in picks))


def load_video_frames(video_path: Path) -> tuple[list[np.ndarray], float]:
    container = av.open(str(video_path))
    if len(container.streams.video) == 0:
        raise FileNotFoundError(f"No video stream found: {video_path}")
    video_stream = container.streams.video[0]
    fps = float(video_stream.average_rate) if video_stream.average_rate is not None else 0.0
    frames = []
    for frame in container.decode(video=0):
        frames.append(frame.to_ndarray(format="rgb24"))
    container.close()
    return frames, fps


def extract_arm_joint_state_without_gripper(df: pd.DataFrame) -> np.ndarray:
    if "observation.states.joint_state" in df.columns:
        # LeRobot LIBERO format: arm joints only (gripper is in observation.states.gripper_state).
        return np.stack(df["observation.states.joint_state"].to_numpy(), axis=0).astype(np.float64)
    if "observation.state" in df.columns:
        # Fallback for mixed formats where observation.state may append gripper dims at the end.
        full_state = np.stack(df["observation.state"].to_numpy(), axis=0).astype(np.float64)
        if full_state.shape[1] == 14:
            # RobotWin Aloha: [left 6 joints + left gripper + right 6 joints + right gripper]
            keep_indices = list(range(0, 6)) + list(range(7, 13))
            return full_state[:, keep_indices]
        if full_state.shape[1] > 2:
            return full_state[:, :-2]
        raise ValueError("observation.state has too few dims to remove gripper dims safely.")
    raise KeyError("Neither observation.states.joint_state nor observation.state found in dataframe.")


def compute_joint_motion_metrics(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    joint_state = extract_arm_joint_state_without_gripper(df)
    timestamps = df["timestamp"].to_numpy(dtype=np.float64)
    if len(timestamps) < 2:
        raise ValueError("Episode has fewer than 2 steps, cannot compute speed.")
    dt = np.diff(timestamps)
    dt = np.maximum(dt, 1e-8)
    joint_vel = np.zeros_like(joint_state, dtype=np.float64)
    joint_vel[1:] = (joint_state[1:] - joint_state[:-1]) / dt[:, None]
    joint_speed = np.linalg.norm(joint_vel, axis=1)
    joint_acc = np.zeros_like(joint_state, dtype=np.float64)
    joint_acc[1:] = (joint_vel[1:] - joint_vel[:-1]) / dt[:, None]
    joint_acceleration = np.linalg.norm(joint_acc, axis=1)
    return timestamps, joint_speed, joint_acceleration


def compute_gripper_opening(df: pd.DataFrame) -> np.ndarray | None:
    col = "observation.states.gripper_state"
    if col not in df.columns:
        return None
    gripper = np.stack(df[col].to_numpy(), axis=0).astype(np.float64)
    if gripper.ndim != 2:
        return None
    if gripper.shape[1] < 2:
        return None
    # Use finger distance (width) as gripper opening; robust to symmetric +/- encoding.
    return np.abs(gripper[:, 0] - gripper[:, 1])


def compute_gripper_signals(df: pd.DataFrame) -> list[dict]:
    signals = []
    gripper_opening = compute_gripper_opening(df)
    if gripper_opening is not None:
        signals.append(
            {
                "name": "Gripper opening",
                "values": gripper_opening,
                "color": "tab:orange",
                "ylabel": "opening",
                "csv_key": "gripper_opening",
            }
        )
        return signals

    if "observation.state" in df.columns:
        full_state = np.stack(df["observation.state"].to_numpy(), axis=0).astype(np.float64)
        if full_state.ndim == 2 and full_state.shape[1] == 14:
            # RobotWin: left/right gripper as separate scalars.
            signals.append(
                {
                    "name": "Left gripper",
                    "values": full_state[:, 6],
                    "color": "tab:orange",
                    "ylabel": "L-grip",
                    "csv_key": "left_gripper",
                }
            )
            signals.append(
                {
                    "name": "Right gripper",
                    "values": full_state[:, 13],
                    "color": "tab:brown",
                    "ylabel": "R-grip",
                    "csv_key": "right_gripper",
                }
            )
    return signals


def column_to_2d_array(df: pd.DataFrame, column: str) -> np.ndarray | None:
    if column not in df.columns:
        return None
    values = df[column].to_numpy()
    first = values[0]
    if isinstance(first, (np.ndarray, list, tuple)):
        arr = np.stack(values, axis=0).astype(np.float64)
    else:
        arr = values.astype(np.float64)[:, None]
    if arr.ndim != 2:
        return None
    return arr


def infer_goal_distance(df: pd.DataFrame) -> tuple[np.ndarray | None, str | None]:
    target_cols = [
        c
        for c in df.columns
        if any(k in c.lower() for k in ["target", "goal", "desired"])
    ]
    if not target_cols:
        return None, None

    current_candidates = [
        "observation.states.ee_state",
        "observation.state",
        "observation.states.joint_state",
    ]
    for target_col in target_cols:
        target_arr = column_to_2d_array(df, target_col)
        if target_arr is None:
            continue
        for current_col in current_candidates:
            current_arr = column_to_2d_array(df, current_col)
            if current_arr is None:
                continue
            if target_arr.shape[0] != current_arr.shape[0]:
                continue
            dim = min(target_arr.shape[1], current_arr.shape[1])
            if dim <= 0:
                continue
            distance = np.linalg.norm(current_arr[:, :dim] - target_arr[:, :dim], axis=1)
            metric_name = f"distance({current_col} -> {target_col})"
            return distance, metric_name
    return None, None


def make_metric_panels(
    timestamps: np.ndarray,
    joint_speed: np.ndarray,
    joint_acceleration: np.ndarray,
    gripper_signals: list[dict],
    goal_distance: np.ndarray | None,
    goal_metric_name: str | None,
) -> list[dict]:
    panels = [
        {
            "name": "Joint speed ||dq/dt||_2",
            "values": joint_speed,
            "color": "tab:blue",
            "ylabel": "speed",
        }
    ]
    panels.append(
        {
            "name": "Joint acceleration ||d2q/dt2||_2",
            "values": joint_acceleration,
            "color": "tab:purple",
            "ylabel": "acc",
        }
    )
    for gripper_signal in gripper_signals:
        panels.append(
            {
                "name": gripper_signal["name"],
                "values": gripper_signal["values"],
                "color": gripper_signal["color"],
                "ylabel": gripper_signal["ylabel"],
                "csv_key": gripper_signal["csv_key"],
            }
        )
    if goal_distance is not None and goal_metric_name is not None:
        panels.append(
            {
                "name": goal_metric_name,
                "values": goal_distance,
                "color": "tab:green",
                "ylabel": "distance",
            }
        )
    for panel in panels:
        panel["interp"] = np.interp
        panel["values_frame"] = None
    return panels


def build_frame_timestamps(frame_count: int, video_fps: float, episode_timestamps: np.ndarray) -> np.ndarray:
    if frame_count <= 0:
        return np.array([], dtype=np.float64)
    if video_fps > 0:
        return np.arange(frame_count, dtype=np.float64) / video_fps
    if len(episode_timestamps) <= 1:
        return np.arange(frame_count, dtype=np.float64)
    return np.linspace(episode_timestamps[0], episode_timestamps[-1], num=frame_count)


def make_figure(
    frames: list[np.ndarray],
    timestamps: np.ndarray,
    metric_panels: list[dict],
    num_thumbnails: int,
    title: str,
    output_png: Path,
) -> None:
    if len(frames) == 0:
        raise ValueError("Video has no frames.")
    frame_count = len(frames)
    sampled_frame_indices = np.linspace(0, frame_count - 1, num=min(num_thumbnails, frame_count), dtype=int)
    sampled_frame_indices = sorted(set(int(i) for i in sampled_frame_indices))

    fig = plt.figure(figsize=(18, 7), constrained_layout=True)
    gs = fig.add_gridspec(2, 1, height_ratios=[1.1, 1.0], hspace=0.12)

    gs_top = gs[0].subgridspec(1, len(sampled_frame_indices), wspace=0.02)
    for col, frame_idx in enumerate(sampled_frame_indices):
        ax = fig.add_subplot(gs_top[0, col])
        ax.imshow(frames[frame_idx])
        ax.axis("off")
        if len(timestamps) > 1:
            time_idx = min(frame_idx, len(timestamps) - 1)
            ax.set_title(f"f={frame_idx}\nt={timestamps[time_idx]:.2f}s", fontsize=8)

    ax_curve = fig.add_subplot(gs[1])
    for panel in metric_panels:
        ax_curve.plot(
            timestamps,
            panel["values"],
            linewidth=1.4,
            color=panel["color"],
            label=panel["name"],
        )
    ax_curve.set_xlabel("Time (s)")
    ax_curve.set_ylabel("value")
    ax_curve.grid(alpha=0.25)
    ax_curve.legend(loc="upper right", fontsize=8)
    ax_curve.set_title(title, fontsize=11)

    output_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_png, dpi=180)
    plt.close(fig)


def make_analysis_video(
    frames: list[np.ndarray],
    episode_timestamps: np.ndarray,
    metric_panels: list[dict],
    title: str,
    output_mp4: Path,
    video_fps: float,
) -> None:
    if len(frames) == 0:
        raise ValueError("Video has no frames.")
    frame_count = len(frames)
    frame_timestamps = build_frame_timestamps(
        frame_count=frame_count,
        video_fps=video_fps,
        episode_timestamps=episode_timestamps,
    )
    output_fps = video_fps if video_fps > 0 else 20.0
    for panel in metric_panels:
        panel["values_frame"] = np.interp(frame_timestamps, episode_timestamps, panel["values"])

    n_metric = len(metric_panels)
    height_ratios = [2.2] + [1.0] * n_metric
    fig = plt.figure(figsize=(12, 3.2 + 1.8 * n_metric), constrained_layout=True)
    gs = fig.add_gridspec(n_metric + 1, 1, height_ratios=height_ratios)

    ax_video = fig.add_subplot(gs[0])
    image_artist = ax_video.imshow(frames[0])
    ax_video.axis("off")

    metric_axes = []
    current_lines = []
    current_points = []
    for idx, panel in enumerate(metric_panels, start=1):
        ax = fig.add_subplot(gs[idx], sharex=metric_axes[0] if metric_axes else None)
        ax.plot(
            episode_timestamps,
            panel["values"],
            color=panel["color"],
            linewidth=1.3,
            label=panel["name"],
        )
        line = ax.axvline(frame_timestamps[0], color="red", linewidth=1.0, alpha=0.9)
        point = ax.plot(
            [frame_timestamps[0]],
            [panel["values_frame"][0]],
            "o",
            color="red",
            markersize=4,
        )[0]
        ax.set_ylabel(panel["ylabel"])
        ax.grid(alpha=0.25)
        ax.legend(loc="upper right", fontsize=8)
        metric_axes.append(ax)
        current_lines.append(line)
        current_points.append(point)
    metric_axes[-1].set_xlabel("Time (s)")

    output_mp4.parent.mkdir(parents=True, exist_ok=True)
    with imageio.get_writer(
        str(output_mp4),
        fps=output_fps,
        codec="libx264",
        quality=8,
        macro_block_size=None,
    ) as writer:
        for i in range(frame_count):
            t_cur = frame_timestamps[i]
            image_artist.set_data(frames[i])
            ax_video.set_title(f"{title}\nCurrent time: {t_cur:.2f}s", fontsize=10)
            for panel_idx, panel in enumerate(metric_panels):
                current_lines[panel_idx].set_xdata([t_cur, t_cur])
                current_points[panel_idx].set_data(
                    [t_cur],
                    [panel["values_frame"][i]],
                )
            fig.canvas.draw()
            rgba = np.asarray(fig.canvas.buffer_rgba(), dtype=np.uint8)
            rgb = rgba[:, :, :3]
            writer.append_data(rgb)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    dataset_dir = args.dataset_dir
    info = read_json(dataset_dir / "meta" / "info.json")
    episodes_meta = read_episodes_meta(dataset_dir / "meta" / "episodes.jsonl")
    total_episodes = int(info["total_episodes"])
    chunk_size = int(info.get("chunks_size", 1000))
    video_keys = [
        key
        for key, spec in info.get("features", {}).items()
        if isinstance(spec, dict) and spec.get("dtype") == "video"
    ]
    camera_key = args.camera_key if args.camera_key in video_keys else (video_keys[0] if video_keys else args.camera_key)

    if args.episode_indices is None or len(args.episode_indices) == 0:
        selected = pick_episode_indices(total_episodes=total_episodes, num_episodes=args.num_episodes)
    else:
        selected = sorted(set(args.episode_indices))

    output_dir = args.output_dir / dataset_dir.name
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Dataset: {dataset_dir}")
    print(f"Selected episodes: {selected}")
    print(f"Camera key: {camera_key}")
    print(f"Output dir: {output_dir}")

    for ep_idx in selected:
        ep_chunk = ep_idx // chunk_size
        chunk_name = f"chunk-{ep_chunk:03d}"
        ep_path = dataset_dir / "data" / chunk_name / f"episode_{ep_idx:06d}.parquet"
        video_path = (
            dataset_dir
            / "videos"
            / chunk_name
            / camera_key
            / f"episode_{ep_idx:06d}.mp4"
        )
        if not ep_path.exists():
            print(f"[Skip] Missing parquet: {ep_path}")
            continue
        if not video_path.exists():
            print(f"[Skip] Missing video: {video_path}")
            continue

        df = pd.read_parquet(ep_path)
        timestamps, joint_speed, joint_acceleration = compute_joint_motion_metrics(df)
        gripper_signals = compute_gripper_signals(df)
        goal_distance, goal_metric_name = infer_goal_distance(df)
        frames, video_fps = load_video_frames(video_path)
        if args.video_fps > 0:
            video_fps = args.video_fps

        metric_panels = make_metric_panels(
            timestamps=timestamps,
            joint_speed=joint_speed,
            joint_acceleration=joint_acceleration,
            gripper_signals=gripper_signals,
            goal_distance=goal_distance,
            goal_metric_name=goal_metric_name,
        )

        task_text = ""
        if ep_idx in episodes_meta:
            task_text = episodes_meta[ep_idx]["tasks"][0]

        title = (
            f"Episode {ep_idx} | task={task_text}\n"
            f"steps={len(timestamps)}, video_frames={len(frames)}, video_fps={video_fps:.2f}"
        )
        output_png = output_dir / f"episode_{ep_idx:06d}_joint_speed_vs_video.png"
        output_mp4 = output_dir / f"episode_{ep_idx:06d}_video_plus_curves.mp4"
        if args.output_kind in ["png", "both"]:
            make_figure(
                frames=frames,
                timestamps=timestamps,
                metric_panels=metric_panels,
                num_thumbnails=args.num_thumbnails,
                title=title,
                output_png=output_png,
            )
            print(f"[Saved] {output_png}")
        if args.output_kind in ["video", "both"]:
            make_analysis_video(
                frames=frames,
                episode_timestamps=timestamps,
                metric_panels=metric_panels,
                title=title,
                output_mp4=output_mp4,
                video_fps=video_fps,
            )
            print(f"[Saved] {output_mp4}")

        csv_path = output_dir / f"episode_{ep_idx:06d}_joint_speed.csv"
        csv_data = {
            "timestamp": timestamps,
            "joint_speed_l2": joint_speed,
            "joint_acceleration_l2": joint_acceleration,
        }
        for gripper_signal in gripper_signals:
            csv_data[gripper_signal["csv_key"]] = gripper_signal["values"]
        if goal_distance is not None and goal_metric_name is not None:
            csv_data["goal_distance"] = goal_distance
        pd.DataFrame(csv_data).to_csv(csv_path, index=False)
        print(f"[Saved] {csv_path}")


if __name__ == "__main__":
    main()
