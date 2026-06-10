#!/usr/bin/env python3
import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Convert LIBERO v2 dataset (with annotation fields) into a FastWAM-compatible "
            "LeRobot layout that current training scripts can load directly."
        )
    )
    parser.add_argument(
        "--src",
        type=Path,
        default=Path("data/libero_v2/libero_10_v2-pin"),
        help="Source dataset root (contains data/meta/videos).",
    )
    parser.add_argument(
        "--dst",
        type=Path,
        default=Path("data/libero_v2_compat/libero_10_v2_pin_lerobot"),
        help="Destination dataset root.",
    )
    parser.add_argument(
        "--video-mode",
        choices=["symlink", "copy"],
        default="symlink",
        help="How to materialize videos in destination.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite destination directory if it exists.",
    )
    parser.add_argument(
        "--max-episodes",
        type=int,
        default=0,
        help="Optional cap for quick debugging. <=0 means convert all episodes.",
    )
    return parser.parse_args()


def read_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def read_jsonl(path: Path) -> list[dict]:
    rows: list[dict] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def ensure_clean_dir(path: Path, overwrite: bool) -> None:
    if path.exists():
        if not overwrite:
            raise FileExistsError(f"Destination exists: {path}. Use --overwrite to replace.")
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)


def _as_float_vec(x) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float32).reshape(-1)
    if arr.size < 8:
        raise ValueError(f"`observation.state` expects >=8 dims, got {arr.size}")
    return arr


def convert_episode_parquet(src_path: Path, dst_path: Path) -> int:
    df = pd.read_parquet(src_path)
    if "observation.state" not in df.columns:
        raise KeyError(f"Missing `observation.state` in {src_path}")

    state_arr = np.stack([_as_float_vec(v) for v in df["observation.state"].to_numpy()], axis=0)
    state8 = state_arr[:, :8]
    ee_state = state8[:, :6]
    gripper_state = state8[:, 6:8]

    # LIBERO v2 usually has no joint-space state in this field set.
    # Keep a zero placeholder so downstream tooling expecting this key won't fail.
    joint_state = np.zeros((state8.shape[0], 7), dtype=np.float32)

    out_df = df.copy()
    out_df["observation.state"] = list(state8.astype(np.float32))
    out_df["observation.states.ee_state"] = list(ee_state.astype(np.float32))
    out_df["observation.states.gripper_state"] = list(gripper_state.astype(np.float32))
    out_df["observation.states.joint_state"] = list(joint_state.astype(np.float32))

    dst_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_parquet(dst_path, index=False)
    return int(len(out_df))


def build_converted_info(src_info: dict, total_chunks: int) -> dict:
    info = dict(src_info)
    info["codebase_version"] = "v2.1"
    features = dict(info.get("features", {}))
    info["total_chunks"] = int(total_chunks)
    info["total_videos"] = int(info.get("total_videos", 0))

    features["observation.state"] = {
        "dtype": "float32",
        "shape": [8],
        "names": {
            "motors": [
                "x",
                "y",
                "z",
                "roll",
                "pitch",
                "yaw",
                "gripper",
                "gripper",
            ]
        },
        "fps": info.get("fps", 10),
    }
    features["observation.states.ee_state"] = {
        "dtype": "float32",
        "shape": [6],
        "names": {"motors": ["x", "y", "z", "roll", "pitch", "yaw"]},
    }
    features["observation.states.gripper_state"] = {
        "dtype": "float32",
        "shape": [2],
        "names": {"motors": ["gripper", "gripper"]},
    }
    features["observation.states.joint_state"] = {
        "dtype": "float32",
        "shape": [7],
        "names": {"motors": [f"joint_{i}" for i in range(7)]},
    }
    # Align key naming style with v2.1 datasets.
    for k, spec in list(features.items()):
        if isinstance(spec, dict) and "video_info" in spec and "info" not in spec:
            spec = dict(spec)
            spec["info"] = spec.pop("video_info")
            features[k] = spec

    info["features"] = features
    return info


def _stats_from_array(arr: np.ndarray) -> dict:
    arr = np.asarray(arr)
    if arr.ndim == 1:
        arr = arr[:, None]
    return {
        "min": arr.min(axis=0).tolist(),
        "max": arr.max(axis=0).tolist(),
        "mean": arr.mean(axis=0).tolist(),
        "std": arr.std(axis=0).tolist(),
        "count": [int(arr.shape[0])],
    }


def _image_stats_placeholder(num_frames: int) -> dict:
    # Keep the same nested shape style used in existing episodes_stats files.
    return {
        "min": [[[0.0]], [[0.0]], [[0.0]]],
        "max": [[[1.0]], [[1.0]], [[1.0]]],
        "mean": [[[0.5]], [[0.5]], [[0.5]]],
        "std": [[[0.25]], [[0.25]], [[0.25]]],
        "count": [int(num_frames)],
    }


def _build_episode_stats_row(df: pd.DataFrame, episode_index: int) -> dict:
    stats = {}
    for key in [
        "observation.state",
        "observation.states.ee_state",
        "observation.states.joint_state",
        "observation.states.gripper_state",
        "action",
    ]:
        if key in df.columns:
            stats[key] = _stats_from_array(np.stack(df[key].to_numpy(), axis=0))

    for key in [
        "timestamp",
        "frame_index",
        "episode_index",
        "index",
        "task_index",
        "annotation.is_fine",
        "annotation.is_subtask_first_frame",
    ]:
        if key in df.columns:
            stats[key] = _stats_from_array(df[key].to_numpy())

    num_frames = int(len(df))
    stats["observation.images.image"] = _image_stats_placeholder(num_frames)
    stats["observation.images.wrist_image"] = _image_stats_placeholder(num_frames)
    return {"episode_index": int(episode_index), "stats": stats}


def copy_meta(
    src_root: Path,
    dst_root: Path,
    converted_info: dict,
    episode_stats_rows: list[dict],
) -> None:
    src_meta = src_root / "meta"
    dst_meta = dst_root / "meta"
    dst_meta.mkdir(parents=True, exist_ok=True)

    for name in ["tasks.jsonl", "episodes.jsonl"]:
        src = src_meta / name
        if src.exists():
            shutil.copy2(src, dst_meta / name)

    # Optional files
    for name in ["modality.json", "embodiment.json", "relative_stats_dreamzero.json", "libero10_planning.jsonl"]:
        src = src_meta / name
        if src.exists():
            shutil.copy2(src, dst_meta / name)

    write_jsonl(dst_meta / "episodes_stats.jsonl", episode_stats_rows)
    write_json(dst_meta / "info.json", converted_info)


def materialize_videos(src_root: Path, dst_root: Path, mode: str) -> None:
    src_videos = src_root / "videos"
    dst_videos = dst_root / "videos"
    if mode == "symlink":
        dst_videos.symlink_to(src_videos.resolve(), target_is_directory=True)
    else:
        shutil.copytree(src_videos, dst_videos)


def convert_dataset(src_root: Path, dst_root: Path, video_mode: str, max_episodes: int) -> None:
    src_info = read_json(src_root / "meta" / "info.json")
    chunk_size = int(src_info.get("chunks_size", 1000))
    src_episodes = read_jsonl(src_root / "meta" / "episodes.jsonl")
    episode_indices = sorted(int(row["episode_index"]) for row in src_episodes)
    if max_episodes > 0:
        episode_indices = episode_indices[:max_episodes]

    print(f"[Info] src={src_root}")
    print(f"[Info] dst={dst_root}")
    print(f"[Info] episodes={len(episode_indices)} chunk_size={chunk_size}")

    total_frames = 0
    episode_stats_rows: list[dict] = []
    for i, ep_idx in enumerate(episode_indices):
        chunk_idx = ep_idx // chunk_size
        src_ep = src_root / "data" / f"chunk-{chunk_idx:03d}" / f"episode_{ep_idx:06d}.parquet"
        dst_ep = dst_root / "data" / f"chunk-{chunk_idx:03d}" / f"episode_{ep_idx:06d}.parquet"
        frame_count = convert_episode_parquet(src_ep, dst_ep)
        total_frames += frame_count
        ep_df = pd.read_parquet(dst_ep)
        episode_stats_rows.append(_build_episode_stats_row(ep_df, episode_index=ep_idx))
        if (i + 1) % 50 == 0 or (i + 1) == len(episode_indices):
            print(f"[Progress] {i + 1}/{len(episode_indices)} episodes converted")

    total_chunks = max(1, (max(episode_indices) + 1 + chunk_size - 1) // chunk_size) if episode_indices else 1
    converted_info = build_converted_info(src_info=src_info, total_chunks=total_chunks)
    converted_info["total_frames"] = int(total_frames)
    converted_info["total_episodes"] = int(len(episode_indices))
    converted_info["splits"] = {"train": f"0:{len(episode_indices)}"}
    converted_info["total_videos"] = int(len(episode_indices) * 2)

    copy_meta(
        src_root=src_root,
        dst_root=dst_root,
        converted_info=converted_info,
        episode_stats_rows=episode_stats_rows,
    )
    materialize_videos(src_root=src_root, dst_root=dst_root, mode=video_mode)

    print(f"[Done] Converted dataset written to: {dst_root}")
    print("[Done] You can set data.train.dataset_dirs to this path directly.")


def main() -> None:
    args = parse_args()
    if not args.src.exists():
        raise FileNotFoundError(f"Source dataset not found: {args.src}")
    ensure_clean_dir(args.dst, overwrite=args.overwrite)
    convert_dataset(
        src_root=args.src,
        dst_root=args.dst,
        video_mode=args.video_mode,
        max_episodes=int(args.max_episodes),
    )


if __name__ == "__main__":
    main()
