#!/usr/bin/env python3
import argparse
import json
import random
import shutil
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build LIBERO dataset v2 with additional per-step `joint_flag`."
    )
    parser.add_argument(
        "--src-root",
        type=Path,
        default=Path("data/libero_mujoco3.3.2"),
        help="Source dataset root containing subset folders.",
    )
    parser.add_argument(
        "--dst-root",
        type=Path,
        default=Path("data/libero_mujoco3.3.2_v2"),
        help="Destination root for v2 dataset.",
    )
    parser.add_argument(
        "--mode",
        choices=["full", "subset"],
        default="full",
        help="Conversion mode: full dataset or only part of episodes.",
    )
    parser.add_argument(
        "--subset-episode-count",
        type=int,
        default=10,
        help="Episodes per subset when --mode subset and --episode-indices not set.",
    )
    parser.add_argument(
        "--episode-indices",
        type=int,
        nargs="*",
        default=None,
        help="Optional explicit source episode indices to convert for each subset.",
    )
    parser.add_argument(
        "--sample-strategy",
        choices=["head", "random"],
        default="head",
        help="Subset episode sampling strategy when no explicit episode indices.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for random subset sampling.",
    )
    parser.add_argument(
        "--speed-threshold",
        type=float,
        default=0.25,
        help="joint_flag speed condition threshold: speed < threshold.",
    )
    parser.add_argument(
        "--gripper-change-threshold",
        type=float,
        default=1e-4,
        help="Gripper change threshold to trigger flag.",
    )
    parser.add_argument(
        "--subset-names",
        type=str,
        nargs="*",
        default=None,
        help="Optional subset folder names to process. Default: all *_lerobot folders.",
    )
    parser.add_argument(
        "--video-copy-mode",
        choices=["symlink", "copy"],
        default="symlink",
        help="How to put videos into v2 dataset.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Remove existing destination subset before writing.",
    )
    return parser.parse_args()


def read_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=4)


def read_jsonl(path: Path) -> List[dict]:
    rows: List[dict] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_jsonl(path: Path, rows: List[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def list_subset_dirs(src_root: Path, subset_names: List[str] | None) -> List[Path]:
    if subset_names:
        return [src_root / name for name in subset_names]
    return sorted([p for p in src_root.iterdir() if p.is_dir() and p.name.endswith("_lerobot")])


def compute_joint_flag(
    df: pd.DataFrame,
    speed_threshold: float,
    gripper_change_threshold: float,
) -> np.ndarray:
    if "observation.states.joint_state" not in df.columns:
        raise KeyError("Missing `observation.states.joint_state` for speed computation.")
    if "observation.states.gripper_state" not in df.columns:
        raise KeyError("Missing `observation.states.gripper_state` for gripper change detection.")

    joints = np.stack(df["observation.states.joint_state"].to_numpy(), axis=0).astype(np.float64)
    timestamps = df["timestamp"].to_numpy(dtype=np.float64)
    if len(timestamps) < 2:
        # Single-step episode: no motion observed, mark by threshold rule on speed=0.
        return np.array([1], dtype=np.int64)

    dt = np.diff(timestamps)
    dt = np.maximum(dt, 1e-8)

    vel = np.zeros_like(joints)
    vel[1:] = (joints[1:] - joints[:-1]) / dt[:, None]
    speed = np.linalg.norm(vel, axis=1)
    low_speed = speed < speed_threshold

    gripper = np.stack(df["observation.states.gripper_state"].to_numpy(), axis=0).astype(np.float64)
    if gripper.ndim != 2 or gripper.shape[1] < 2:
        raise ValueError("`observation.states.gripper_state` should be [T, 2].")
    gripper_opening = np.abs(gripper[:, 0] - gripper[:, 1])
    gripper_delta = np.abs(np.diff(gripper_opening))
    gripper_changed = np.zeros(len(df), dtype=bool)
    gripper_changed[1:] = gripper_delta > gripper_change_threshold

    return (low_speed | gripper_changed).astype(np.int64)


def compute_joint_flag_stats(joint_flag: np.ndarray) -> dict:
    return {
        "min": [int(joint_flag.min())],
        "max": [int(joint_flag.max())],
        "mean": [float(joint_flag.mean())],
        "std": [float(joint_flag.std())],
        "count": [int(joint_flag.shape[0])],
    }


def pick_source_episode_indices(
    all_episode_indices: List[int],
    mode: str,
    subset_episode_count: int,
    episode_indices: List[int] | None,
    sample_strategy: str,
    seed: int,
) -> List[int]:
    if mode == "full":
        return list(all_episode_indices)

    if episode_indices:
        source_set = set(all_episode_indices)
        chosen = [idx for idx in episode_indices if idx in source_set]
        if not chosen:
            raise ValueError("No valid episode indices found in subset for --episode-indices.")
        return sorted(set(chosen))

    if subset_episode_count <= 0:
        raise ValueError("--subset-episode-count must be > 0 in subset mode.")
    k = min(subset_episode_count, len(all_episode_indices))
    if sample_strategy == "head":
        return all_episode_indices[:k]

    rng = random.Random(seed)
    sampled = rng.sample(all_episode_indices, k=k)
    return sorted(sampled)


def ensure_clean_dir(path: Path, overwrite: bool) -> None:
    if path.exists():
        if not overwrite:
            raise FileExistsError(f"Destination exists: {path}. Use --overwrite.")
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)


def copy_or_link_file(src: Path, dst: Path, mode: str) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if mode == "symlink":
        dst.symlink_to(src.resolve())
    else:
        shutil.copy2(src, dst)


def materialize_videos_for_selected(
    src_subset: Path,
    dst_subset: Path,
    src_to_dst_ep: Dict[int, int],
    chunk_size: int,
    video_keys: List[str],
    mode: str,
) -> None:
    for src_ep_idx, dst_ep_idx in src_to_dst_ep.items():
        src_chunk = src_ep_idx // chunk_size
        dst_chunk = dst_ep_idx // chunk_size
        for key in video_keys:
            src_video = (
                src_subset
                / "videos"
                / f"chunk-{src_chunk:03d}"
                / key
                / f"episode_{src_ep_idx:06d}.mp4"
            )
            dst_video = (
                dst_subset
                / "videos"
                / f"chunk-{dst_chunk:03d}"
                / key
                / f"episode_{dst_ep_idx:06d}.mp4"
            )
            if not src_video.exists():
                raise FileNotFoundError(f"Missing source video: {src_video}")
            copy_or_link_file(src_video, dst_video, mode=mode)


def update_info(
    src_info: dict,
    selected_count: int,
    total_frames: int,
    total_tasks: int,
    total_videos: int,
) -> dict:
    info = dict(src_info)
    info["total_episodes"] = selected_count
    info["total_frames"] = total_frames
    info["total_tasks"] = total_tasks
    info["total_videos"] = total_videos
    info["splits"] = {"train": f"0:{selected_count}"}
    chunk_size = int(info.get("chunks_size", 1000))
    info["total_chunks"] = max(1, (selected_count + chunk_size - 1) // chunk_size)
    features = dict(info.get("features", {}))
    features["joint_flag"] = {
        "dtype": "int64",
        "shape": [1],
        "names": None,
    }
    info["features"] = features
    return info


def process_subset(
    src_subset: Path,
    dst_subset: Path,
    args: argparse.Namespace,
) -> None:
    src_meta = src_subset / "meta"
    src_info = read_json(src_meta / "info.json")
    src_episodes = read_jsonl(src_meta / "episodes.jsonl")
    src_episode_stats = read_jsonl(src_meta / "episodes_stats.jsonl")
    src_tasks = read_jsonl(src_meta / "tasks.jsonl")

    all_episode_indices = [int(x["episode_index"]) for x in src_episodes]
    selected_src_indices = pick_source_episode_indices(
        all_episode_indices=all_episode_indices,
        mode=args.mode,
        subset_episode_count=args.subset_episode_count,
        episode_indices=args.episode_indices,
        sample_strategy=args.sample_strategy,
        seed=args.seed,
    )
    src_to_dst_ep = {src_idx: dst_idx for dst_idx, src_idx in enumerate(selected_src_indices)}
    all_selected_and_identity = (
        len(selected_src_indices) == len(all_episode_indices)
        and selected_src_indices == all_episode_indices
    )

    chunk_size = int(src_info.get("chunks_size", 1000))
    dst_data_root = dst_subset / "data"
    dst_data_root.mkdir(parents=True, exist_ok=True)

    old_episodes_by_idx = {int(x["episode_index"]): x for x in src_episodes}
    old_stats_by_idx = {int(x["episode_index"]): x for x in src_episode_stats}
    new_episodes_rows: List[dict] = []
    new_stats_rows: List[dict] = []

    global_index_cursor = 0
    total_frames = 0
    used_task_indices = set()

    for src_ep_idx in selected_src_indices:
        dst_ep_idx = src_to_dst_ep[src_ep_idx]
        src_chunk = src_ep_idx // chunk_size
        dst_chunk = dst_ep_idx // chunk_size

        src_ep_path = src_subset / "data" / f"chunk-{src_chunk:03d}" / f"episode_{src_ep_idx:06d}.parquet"
        dst_chunk_dir = dst_data_root / f"chunk-{dst_chunk:03d}"
        dst_chunk_dir.mkdir(parents=True, exist_ok=True)
        dst_ep_path = dst_chunk_dir / f"episode_{dst_ep_idx:06d}.parquet"

        df = pd.read_parquet(src_ep_path)
        joint_flag = compute_joint_flag(
            df=df,
            speed_threshold=args.speed_threshold,
            gripper_change_threshold=args.gripper_change_threshold,
        )
        if len(joint_flag) != len(df):
            raise RuntimeError("joint_flag length mismatch.")

        df = df.copy()
        df["joint_flag"] = joint_flag.astype(np.int64)
        df["episode_index"] = np.full(len(df), dst_ep_idx, dtype=np.int64)
        df["index"] = np.arange(global_index_cursor, global_index_cursor + len(df), dtype=np.int64)
        global_index_cursor += len(df)
        total_frames += len(df)
        used_task_indices.update(set(df["task_index"].astype(int).tolist()))

        df.to_parquet(dst_ep_path, index=False)

        old_ep_meta = dict(old_episodes_by_idx[src_ep_idx])
        old_ep_meta["episode_index"] = dst_ep_idx
        new_episodes_rows.append(old_ep_meta)

        if src_ep_idx in old_stats_by_idx:
            old_stat_meta = dict(old_stats_by_idx[src_ep_idx])
            old_stat_meta["episode_index"] = dst_ep_idx
            stats_dict = dict(old_stat_meta.get("stats", {}))
            stats_dict["joint_flag"] = compute_joint_flag_stats(joint_flag)
            old_stat_meta["stats"] = stats_dict
            new_stats_rows.append(old_stat_meta)

    new_episodes_rows.sort(key=lambda x: int(x["episode_index"]))
    new_stats_rows.sort(key=lambda x: int(x["episode_index"]))

    selected_task_rows = [row for row in src_tasks if int(row["task_index"]) in used_task_indices]
    selected_task_rows.sort(key=lambda x: int(x["task_index"]))

    # Meta
    dst_meta = dst_subset / "meta"
    dst_meta.mkdir(parents=True, exist_ok=True)
    write_jsonl(dst_meta / "episodes.jsonl", new_episodes_rows)
    write_jsonl(dst_meta / "episodes_stats.jsonl", new_stats_rows)
    write_jsonl(dst_meta / "tasks.jsonl", selected_task_rows)

    video_keys = [
        k
        for k, spec in src_info.get("features", {}).items()
        if isinstance(spec, dict) and spec.get("dtype") == "video"
    ]
    new_info = update_info(
        src_info=src_info,
        selected_count=len(selected_src_indices),
        total_frames=total_frames,
        total_tasks=len(selected_task_rows),
        total_videos=len(selected_src_indices) * len(video_keys),
    )
    write_json(dst_meta / "info.json", new_info)

    # videos
    if all_selected_and_identity:
        src_videos = src_subset / "videos"
        dst_videos = dst_subset / "videos"
        if args.video_copy_mode == "symlink":
            dst_videos.symlink_to(src_videos.resolve(), target_is_directory=True)
        else:
            shutil.copytree(src_videos, dst_videos)
    else:
        materialize_videos_for_selected(
            src_subset=src_subset,
            dst_subset=dst_subset,
            src_to_dst_ep=src_to_dst_ep,
            chunk_size=chunk_size,
            video_keys=video_keys,
            mode=args.video_copy_mode,
        )

    print(
        f"[Done] {src_subset.name}: episodes {len(selected_src_indices)}, "
        f"frames {total_frames}, tasks {len(selected_task_rows)}"
    )


def main() -> None:
    args = parse_args()
    if not args.src_root.exists():
        raise FileNotFoundError(f"Source root not found: {args.src_root}")
    args.dst_root.mkdir(parents=True, exist_ok=True)

    subset_dirs = list_subset_dirs(args.src_root, args.subset_names)
    if not subset_dirs:
        raise RuntimeError("No subset directories found to process.")

    print(f"Source root: {args.src_root}")
    print(f"Destination root: {args.dst_root}")
    print(f"Mode: {args.mode}")
    print(f"Subset count: {len(subset_dirs)}")
    for src_subset in subset_dirs:
        dst_subset = args.dst_root / src_subset.name
        ensure_clean_dir(dst_subset, overwrite=args.overwrite)
        process_subset(src_subset=src_subset, dst_subset=dst_subset, args=args)

    print("All done.")


if __name__ == "__main__":
    main()
