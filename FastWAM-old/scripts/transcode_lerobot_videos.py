#!/usr/bin/env python3
import argparse
import json
import shutil
from fractions import Fraction
from pathlib import Path

import av
import numpy as np
from PIL import Image


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Transcode LeRobot dataset videos to target format while keeping data/meta layout. "
            "Useful for converting libero_v2_compat videos to libero_mujoco-style video format."
        )
    )
    parser.add_argument(
        "--src",
        type=Path,
        required=True,
        help="Source dataset root, e.g. data/libero_v2_compat/libero_10_v2_pin_lerobot",
    )
    parser.add_argument(
        "--dst",
        type=Path,
        required=True,
        help="Destination dataset root. Must be a NEW path (or use --overwrite).",
    )
    parser.add_argument("--width", type=int, default=512, help="Output video width.")
    parser.add_argument("--height", type=int, default=512, help="Output video height.")
    parser.add_argument("--fps", type=int, default=20, help="Output video fps.")
    parser.add_argument(
        "--vcodec",
        type=str,
        default="libsvtav1",
        help="Output codec for PyAV stream. e.g. libsvtav1 / libx264",
    )
    parser.add_argument("--pix-fmt", type=str, default="yuv420p", help="Output pixel format.")
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite destination directory if it already exists.",
    )
    parser.add_argument(
        "--max-videos",
        type=int,
        default=0,
        help="Debug option: only transcode first N videos (<=0 means all).",
    )
    return parser.parse_args()


def read_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def ensure_dst_clean(path: Path, overwrite: bool) -> None:
    if path.exists():
        if not overwrite:
            raise FileExistsError(f"Destination exists: {path}. Use --overwrite.")
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)


def collect_videos(src_root: Path) -> list[Path]:
    videos_root = src_root / "videos"
    if not videos_root.exists():
        raise FileNotFoundError(f"Missing videos directory: {videos_root}")
    paths = sorted(videos_root.glob("chunk-*/observation.images.*/episode_*.mp4"))
    if not paths:
        raise RuntimeError(f"No videos found under: {videos_root}")
    return paths


def _resize_rgb(arr: np.ndarray, width: int, height: int) -> np.ndarray:
    if arr.shape[1] == width and arr.shape[0] == height:
        return arr
    return np.asarray(Image.fromarray(arr).resize((width, height), resample=Image.BILINEAR), dtype=np.uint8)


def _resample_indices(num_in: int, src_fps: float, dst_fps: int) -> list[int]:
    if num_in <= 1:
        return [0] * max(num_in, 1)
    # Keep clip duration approximately unchanged.
    duration = (num_in - 1) / max(src_fps, 1e-6)
    num_out = max(1, int(round(duration * dst_fps)) + 1)
    idx = []
    for t in range(num_out):
        src_t = t / float(dst_fps)
        src_i = int(round(src_t * src_fps))
        idx.append(min(max(src_i, 0), num_in - 1))
    return idx


def transcode_one_video(
    src_video: Path,
    dst_video: Path,
    *,
    width: int,
    height: int,
    dst_fps: int,
    vcodec: str,
    pix_fmt: str,
) -> tuple[int, int]:
    src_container = av.open(str(src_video))
    src_stream = src_container.streams.video[0]
    src_fps = float(src_stream.average_rate) if src_stream.average_rate is not None else float(dst_fps)

    frames: list[np.ndarray] = []
    for frame in src_container.decode(video=0):
        frames.append(frame.to_ndarray(format="rgb24"))
    src_container.close()
    if not frames:
        raise RuntimeError(f"No decoded frames from {src_video}")

    indices = _resample_indices(num_in=len(frames), src_fps=src_fps, dst_fps=dst_fps)
    dst_video.parent.mkdir(parents=True, exist_ok=True)

    dst_container = av.open(str(dst_video), "w")
    stream = dst_container.add_stream(vcodec, rate=Fraction(dst_fps, 1))
    stream.width = int(width)
    stream.height = int(height)
    stream.pix_fmt = str(pix_fmt)

    for i in indices:
        arr = _resize_rgb(frames[i], width=width, height=height)
        out_frame = av.VideoFrame.from_ndarray(arr, format="rgb24")
        for packet in stream.encode(out_frame):
            dst_container.mux(packet)

    for packet in stream.encode():
        dst_container.mux(packet)
    dst_container.close()
    return len(frames), len(indices)


def update_info_for_videos(
    src_info: dict,
    *,
    width: int,
    height: int,
    fps: int,
    vcodec: str,
    pix_fmt: str,
    video_files_size_in_mb: float,
) -> dict:
    info = dict(src_info)
    info["fps"] = int(fps)
    info["video_files_size_in_mb"] = int(round(video_files_size_in_mb))
    features = dict(info.get("features", {}))
    for key, spec in features.items():
        if not isinstance(spec, dict) or spec.get("dtype") != "video":
            continue
        spec = dict(spec)
        spec["shape"] = [int(height), int(width), 3]
        spec["names"] = ["height", "width", "rgb"]
        spec["fps"] = int(fps)
        spec_info = dict(spec.get("info", {}))
        spec_info.update(
            {
                "video.height": int(height),
                "video.width": int(width),
                "video.codec": "av1" if "av1" in vcodec else vcodec,
                "video.pix_fmt": str(pix_fmt),
                "video.is_depth_map": False,
                "video.fps": int(fps),
                "video.channels": 3,
                "has_audio": False,
            }
        )
        spec["info"] = spec_info
        features[key] = spec
    info["features"] = features
    return info


def main() -> None:
    args = parse_args()
    src_root = args.src.resolve()
    dst_root = args.dst.resolve()
    if not src_root.exists():
        raise FileNotFoundError(f"Source dataset does not exist: {src_root}")

    ensure_dst_clean(dst_root, overwrite=args.overwrite)
    shutil.copytree(src_root / "data", dst_root / "data")
    shutil.copytree(src_root / "meta", dst_root / "meta")

    videos = collect_videos(src_root)
    if args.max_videos > 0:
        videos = videos[: int(args.max_videos)]
    total = len(videos)
    print(f"[Info] Transcoding {total} videos from {src_root} -> {dst_root}")

    src_total_frames = 0
    dst_total_frames = 0
    for i, src_video in enumerate(videos, start=1):
        rel = src_video.relative_to(src_root / "videos")
        dst_video = dst_root / "videos" / rel
        in_n, out_n = transcode_one_video(
            src_video=src_video,
            dst_video=dst_video,
            width=int(args.width),
            height=int(args.height),
            dst_fps=int(args.fps),
            vcodec=str(args.vcodec),
            pix_fmt=str(args.pix_fmt),
        )
        src_total_frames += int(in_n)
        dst_total_frames += int(out_n)
        if i % 20 == 0 or i == total:
            print(f"[Progress] {i}/{total} videos")

    # If only a subset transcoded for debugging, keep original info unchanged.
    if args.max_videos <= 0:
        src_info = read_json(src_root / "meta" / "info.json")
        bytes_total = sum(p.stat().st_size for p in (dst_root / "videos").glob("**/*.mp4"))
        info = update_info_for_videos(
            src_info=src_info,
            width=int(args.width),
            height=int(args.height),
            fps=int(args.fps),
            vcodec=str(args.vcodec),
            pix_fmt=str(args.pix_fmt),
            video_files_size_in_mb=bytes_total / (1024 * 1024),
        )
        write_json(dst_root / "meta" / "info.json", info)
    else:
        print("[Warn] --max-videos enabled, meta/info.json not rewritten for partial set.")

    print(f"[Done] Output dataset: {dst_root}")
    print(f"[Done] Frame count (decoded->encoded): {src_total_frames} -> {dst_total_frames}")


if __name__ == "__main__":
    main()
