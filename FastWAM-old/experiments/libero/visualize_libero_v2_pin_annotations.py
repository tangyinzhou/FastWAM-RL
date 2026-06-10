#!/usr/bin/env python3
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
        description="Visualize LIBERO v2-pin annotations with dual-view video and curves."
    )
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=Path("data/libero_10_v2-pin"),
        help="Path to libero_10_v2-pin dataset root.",
    )
    parser.add_argument(
        "--num-episodes",
        type=int,
        default=3,
        help="Number of episodes to sample if --episode-indices is not provided.",
    )
    parser.add_argument(
        "--episode-indices",
        type=int,
        nargs="*",
        default=None,
        help="Explicit episode indices to render.",
    )
    parser.add_argument(
        "--fps",
        type=float,
        default=0.0,
        help="Output fps. <=0 means use source video fps.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("evaluate_results/libero/libero_10_v2_pin_annotation_viz"),
        help="Directory to save output mp4 files.",
    )
    return parser.parse_args()


def read_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def load_video_frames(video_path: Path) -> tuple[list[np.ndarray], float]:
    container = av.open(str(video_path))
    if len(container.streams.video) == 0:
        raise RuntimeError(f"No video stream found: {video_path}")
    stream = container.streams.video[0]
    fps = float(stream.average_rate) if stream.average_rate is not None else 0.0
    frames = [frame.to_ndarray(format="rgb24") for frame in container.decode(video=0)]
    container.close()
    return frames, fps


def pick_episode_indices(total_episodes: int, num_episodes: int) -> list[int]:
    if num_episodes <= 0:
        raise ValueError("--num-episodes must be > 0.")
    if num_episodes >= total_episodes:
        return list(range(total_episodes))
    picks = np.linspace(0, total_episodes - 1, num=num_episodes, dtype=int)
    return sorted(set(int(x) for x in picks))


def sanitize_text(s: str, max_len: int = 90) -> str:
    if s is None:
        return ""
    s = str(s).strip().replace("\n", " ")
    if len(s) <= max_len:
        return s
    return s[: max_len - 3] + "..."


def build_frame_timestamps(frame_count: int, video_fps: float, episode_timestamps: np.ndarray) -> np.ndarray:
    if frame_count <= 0:
        return np.array([], dtype=np.float64)
    if video_fps > 0:
        return np.arange(frame_count, dtype=np.float64) / video_fps
    if len(episode_timestamps) <= 1:
        return np.arange(frame_count, dtype=np.float64)
    return np.linspace(episode_timestamps[0], episode_timestamps[-1], num=frame_count)


def render_episode(
    episode_idx: int,
    df: pd.DataFrame,
    frames_main: list[np.ndarray],
    frames_wrist: list[np.ndarray],
    source_fps: float,
    output_fps: float,
    output_path: Path,
) -> None:
    if len(frames_main) == 0 or len(frames_wrist) == 0:
        raise ValueError("Empty video frames encountered.")

    timestamps = df["timestamp"].to_numpy(dtype=np.float64)
    is_fine = df["annotation.is_fine"].to_numpy(dtype=np.int64)
    is_first = df["annotation.is_subtask_first_frame"].to_numpy(dtype=np.int64)
    subtask = df["annotation.current_subtask"].astype(str).to_numpy()

    unique_subtasks = list(dict.fromkeys(subtask.tolist()))
    subtask_to_id = {name: i for i, name in enumerate(unique_subtasks)}
    subtask_id = np.array([subtask_to_id[s] for s in subtask], dtype=np.int64)

    frame_count = min(len(frames_main), len(frames_wrist))
    frames_main = frames_main[:frame_count]
    frames_wrist = frames_wrist[:frame_count]
    frame_ts = build_frame_timestamps(frame_count, source_fps, timestamps)
    out_fps = output_fps if output_fps > 0 else (source_fps if source_fps > 0 else 10.0)

    is_fine_frame = np.interp(frame_ts, timestamps, is_fine)
    is_first_frame = np.interp(frame_ts, timestamps, is_first)
    subtask_id_frame = np.interp(frame_ts, timestamps, subtask_id)
    subtask_idx_frame = np.clip(np.rint(subtask_id_frame).astype(int), 0, max(len(unique_subtasks) - 1, 0))

    fig = plt.figure(figsize=(14, 10), constrained_layout=True)
    gs = fig.add_gridspec(4, 2, height_ratios=[3.0, 1.0, 1.0, 1.3], width_ratios=[1, 1])

    ax_main = fig.add_subplot(gs[0, 0])
    ax_wrist = fig.add_subplot(gs[0, 1])
    main_im = ax_main.imshow(frames_main[0])
    wrist_im = ax_wrist.imshow(frames_wrist[0])
    ax_main.set_title("observation.images.image", fontsize=10)
    ax_wrist.set_title("observation.images.wrist_image", fontsize=10)
    ax_main.axis("off")
    ax_wrist.axis("off")

    ax_fine = fig.add_subplot(gs[1, :])
    ax_first = fig.add_subplot(gs[2, :], sharex=ax_fine)
    ax_subtask = fig.add_subplot(gs[3, :], sharex=ax_fine)

    ax_fine.plot(timestamps, is_fine, color="tab:blue", linewidth=1.2, label="annotation.is_fine")
    ax_first.plot(
        timestamps,
        is_first,
        color="tab:orange",
        linewidth=1.2,
        label="annotation.is_subtask_first_frame",
    )
    ax_subtask.step(
        timestamps,
        subtask_id,
        where="post",
        color="tab:green",
        linewidth=1.2,
        label="annotation.current_subtask(id)",
    )

    vline_fine = ax_fine.axvline(frame_ts[0], color="red", linewidth=1.1)
    vline_first = ax_first.axvline(frame_ts[0], color="red", linewidth=1.1)
    vline_subtask = ax_subtask.axvline(frame_ts[0], color="red", linewidth=1.1)
    point_fine = ax_fine.plot([frame_ts[0]], [is_fine_frame[0]], "o", color="red", markersize=4)[0]
    point_first = ax_first.plot([frame_ts[0]], [is_first_frame[0]], "o", color="red", markersize=4)[0]
    point_subtask = ax_subtask.plot([frame_ts[0]], [subtask_id_frame[0]], "o", color="red", markersize=4)[0]

    for ax in [ax_fine, ax_first, ax_subtask]:
        ax.grid(alpha=0.25)
        ax.legend(loc="upper right", fontsize=8)

    ax_fine.set_ylim(-0.1, 1.1)
    ax_first.set_ylim(-0.1, 1.1)
    ax_fine.set_ylabel("is_fine")
    ax_first.set_ylabel("is_first")
    ax_subtask.set_ylabel("subtask id")
    ax_subtask.set_xlabel("time (s)")
    ax_subtask.set_yticks(np.arange(len(unique_subtasks)))
    ax_subtask.set_yticklabels([str(i) for i in range(len(unique_subtasks))], fontsize=8)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with imageio.get_writer(
        str(output_path),
        fps=out_fps,
        codec="libx264",
        quality=8,
        macro_block_size=None,
    ) as writer:
        for i in range(frame_count):
            t_cur = frame_ts[i]
            main_im.set_data(frames_main[i])
            wrist_im.set_data(frames_wrist[i])

            vline_fine.set_xdata([t_cur, t_cur])
            vline_first.set_xdata([t_cur, t_cur])
            vline_subtask.set_xdata([t_cur, t_cur])
            point_fine.set_data([t_cur], [is_fine_frame[i]])
            point_first.set_data([t_cur], [is_first_frame[i]])
            point_subtask.set_data([t_cur], [subtask_id_frame[i]])

            subtask_text = sanitize_text(unique_subtasks[subtask_idx_frame[i]])
            fig.suptitle(
                f"Episode {episode_idx:06d} | frame {i}/{frame_count-1} | t={t_cur:.2f}s\n"
                f"current_subtask: {subtask_text}",
                fontsize=11,
            )
            fig.canvas.draw()
            rgba = np.asarray(fig.canvas.buffer_rgba(), dtype=np.uint8)
            writer.append_data(rgba[:, :, :3])

    plt.close(fig)


def main() -> None:
    args = parse_args()
    info = read_json(args.dataset_dir / "meta" / "info.json")
    total_episodes = int(info["total_episodes"])
    chunk_size = int(info.get("chunks_size", 1000))

    selected = (
        sorted(set(args.episode_indices))
        if args.episode_indices
        else pick_episode_indices(total_episodes=total_episodes, num_episodes=args.num_episodes)
    )
    print(f"Dataset: {args.dataset_dir}")
    print(f"Selected episodes: {selected}")

    for ep_idx in selected:
        chunk_idx = ep_idx // chunk_size
        ep_path = args.dataset_dir / "data" / f"chunk-{chunk_idx:03d}" / f"episode_{ep_idx:06d}.parquet"
        main_video = (
            args.dataset_dir
            / "videos"
            / f"chunk-{chunk_idx:03d}"
            / "observation.images.image"
            / f"episode_{ep_idx:06d}.mp4"
        )
        wrist_video = (
            args.dataset_dir
            / "videos"
            / f"chunk-{chunk_idx:03d}"
            / "observation.images.wrist_image"
            / f"episode_{ep_idx:06d}.mp4"
        )
        if not ep_path.exists():
            print(f"[Skip] missing parquet: {ep_path}")
            continue
        if not main_video.exists() or not wrist_video.exists():
            print(f"[Skip] missing video for episode {ep_idx}")
            continue

        df = pd.read_parquet(ep_path)
        required_cols = [
            "timestamp",
            "annotation.is_fine",
            "annotation.is_subtask_first_frame",
            "annotation.current_subtask",
        ]
        for col in required_cols:
            if col not in df.columns:
                raise KeyError(f"Missing required column: {col}")

        frames_main, fps_main = load_video_frames(main_video)
        frames_wrist, fps_wrist = load_video_frames(wrist_video)
        src_fps = fps_main if fps_main > 0 else fps_wrist

        output_path = args.output_dir / f"episode_{ep_idx:06d}_annotation_timeline.mp4"
        render_episode(
            episode_idx=ep_idx,
            df=df,
            frames_main=frames_main,
            frames_wrist=frames_wrist,
            source_fps=src_fps,
            output_fps=args.fps,
            output_path=output_path,
        )
        print(f"[Saved] {output_path}")


if __name__ == "__main__":
    main()
