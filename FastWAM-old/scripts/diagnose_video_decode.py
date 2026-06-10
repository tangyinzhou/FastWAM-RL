#!/usr/bin/env python3
import argparse
import json
import random
import shutil
import subprocess
from pathlib import Path

import av
import imageio.v2 as imageio
import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Diagnose decode quality for LeRobot-style mp4 videos. "
            "Runs ffmpeg bitstream check + pyav decode stats + frame dumps."
        )
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        required=True,
        help="Dataset root containing videos/chunk-*/observation.images.*/*.mp4",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("evaluate_results/video_decode_diagnose"),
        help="Directory to save json report and sampled frames.",
    )
    parser.add_argument(
        "--num-episodes",
        type=int,
        default=5,
        help="Number of random episodes to inspect.",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=120,
        help="Maximum frames to decode per video for fast diagnosis.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for episode sampling.",
    )
    return parser.parse_args()


def list_episode_ids(dataset_root: Path) -> list[int]:
    cam_dir = dataset_root / "videos" / "chunk-000" / "observation.images.image"
    if not cam_dir.exists():
        raise FileNotFoundError(f"Missing directory: {cam_dir}")
    ids = []
    for p in sorted(cam_dir.glob("episode_*.mp4")):
        stem = p.stem
        try:
            ids.append(int(stem.split("_")[-1]))
        except Exception:
            continue
    if not ids:
        raise RuntimeError(f"No episode mp4 found under: {cam_dir}")
    return ids


def blockiness_score(frame_rgb: np.ndarray, block: int = 16) -> float:
    # Simple block-boundary energy proxy:
    # ratio of gradient at block borders vs non-border pixels.
    frame = frame_rgb.astype(np.float32)
    gx = np.abs(frame[:, 1:, :] - frame[:, :-1, :]).mean(axis=2)
    gy = np.abs(frame[1:, :, :] - frame[:-1, :, :]).mean(axis=2)

    h, w, _ = frame.shape
    border_x = np.zeros((h, w - 1), dtype=bool)
    border_y = np.zeros((h - 1, w), dtype=bool)

    for c in range(block, w, block):
        if c - 1 < w - 1:
            border_x[:, c - 1] = True
    for r in range(block, h, block):
        if r - 1 < h - 1:
            border_y[r - 1, :] = True

    bx = gx[border_x]
    by = gy[border_y]
    nx = gx[~border_x]
    ny = gy[~border_y]

    border_mean = float(np.mean(np.concatenate([bx, by], axis=0))) if (bx.size + by.size) > 0 else 0.0
    non_border_mean = float(np.mean(np.concatenate([nx, ny], axis=0))) if (nx.size + ny.size) > 0 else 1e-6
    return border_mean / max(non_border_mean, 1e-6)


def ffmpeg_check(video_path: Path) -> dict:
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        return {"ffmpeg_available": False, "decode_error_lines": [], "return_code": None}

    cmd = [ffmpeg, "-v", "error", "-i", str(video_path), "-f", "null", "-"]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    stderr = proc.stderr.strip().splitlines() if proc.stderr.strip() else []
    return {
        "ffmpeg_available": True,
        "decode_error_lines": stderr[:50],
        "return_code": int(proc.returncode),
    }


def decode_and_stat(video_path: Path, max_frames: int, dump_dir: Path) -> dict:
    dump_dir.mkdir(parents=True, exist_ok=True)
    means = []
    stds = []
    blk = []
    dumped = 0
    errors = []

    container = av.open(str(video_path))
    stream = container.streams.video[0]
    fps = float(stream.average_rate) if stream.average_rate is not None else None
    codec = stream.codec_context.name

    try:
        for i, frame in enumerate(container.decode(video=0)):
            if i >= max_frames:
                break
            arr = frame.to_ndarray(format="rgb24")
            means.append(float(arr.mean()))
            stds.append(float(arr.std()))
            blk.append(blockiness_score(arr))
            if dumped < 6 and i in {0, 1, 2, 5, 10, 20}:
                out_path = dump_dir / f"frame_{i:04d}.png"
                imageio.imwrite(out_path, arr)
                dumped += 1
    except Exception as exc:
        errors.append(str(exc))
    finally:
        container.close()

    if not means:
        return {
            "codec": codec,
            "fps": fps,
            "decoded_frames": 0,
            "mean_pixel_mean": None,
            "mean_pixel_std": None,
            "mean_blockiness": None,
            "decode_errors": errors,
        }

    return {
        "codec": codec,
        "fps": fps,
        "decoded_frames": len(means),
        "mean_pixel_mean": float(np.mean(means)),
        "mean_pixel_std": float(np.mean(stds)),
        "mean_blockiness": float(np.mean(blk)),
        "decode_errors": errors,
        "sample_frame_means": means[:20],
    }


def main() -> None:
    args = parse_args()
    dataset = args.dataset.resolve()
    output_dir = args.output_dir.resolve() / dataset.name
    output_dir.mkdir(parents=True, exist_ok=True)

    episode_ids = list_episode_ids(dataset)
    rng = random.Random(args.seed)
    sample_n = min(max(1, args.num_episodes), len(episode_ids))
    selected = sorted(rng.sample(episode_ids, sample_n))

    report = {
        "dataset": str(dataset),
        "selected_episodes": selected,
        "videos": [],
    }

    for ep in selected:
        chunk = ep // 1000
        for cam_key in ["observation.images.image", "observation.images.wrist_image"]:
            video_path = dataset / "videos" / f"chunk-{chunk:03d}" / cam_key / f"episode_{ep:06d}.mp4"
            if not video_path.exists():
                report["videos"].append(
                    {
                        "episode": ep,
                        "camera": cam_key,
                        "path": str(video_path),
                        "missing": True,
                    }
                )
                continue

            dump_dir = output_dir / "frames" / f"episode_{ep:06d}" / cam_key.replace(".", "_")
            ffprobe = ffmpeg_check(video_path)
            decode_stats = decode_and_stat(video_path, max_frames=args.max_frames, dump_dir=dump_dir)
            report["videos"].append(
                {
                    "episode": ep,
                    "camera": cam_key,
                    "path": str(video_path),
                    "missing": False,
                    "ffmpeg_check": ffprobe,
                    "decode_stats": decode_stats,
                }
            )

    out_json = output_dir / "diagnose_report.json"
    with out_json.open("w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"[Done] report: {out_json}")
    print(f"[Done] sampled frames: {output_dir / 'frames'}")


if __name__ == "__main__":
    main()
