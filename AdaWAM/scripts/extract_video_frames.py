#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
将视频的每一帧保存为图片。

用法示例：
    python scripts/extract_video_frames.py --video /path/to/video.mp4 --output ./frames
    python scripts/extract_video_frames.py -v video.mp4 -o frames --format jpg --start 0 --end 100 --step 1

依赖：
    优先使用 OpenCV (cv2)；若未安装则回退到 imageio + ffmpeg。
"""

import argparse
import os
import sys
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser(
        description="将视频的每一帧保存为图片"
    )
    parser.add_argument(
        "-v", "--video", type=str, required=True,
        help="输入视频文件路径"
    )
    parser.add_argument(
        "-o", "--output", type=str, default=None,
        help="输出图片保存目录。默认为：与视频同目录下的 <视频名>_frames/"
    )
    parser.add_argument(
        "--format", type=str, default="png", choices=["png", "jpg", "jpeg", "bmp", "webp"],
        help="输出图片格式（默认 png）"
    )
    parser.add_argument(
        "--prefix", type=str, default="frame",
        help="输出文件名前缀（默认 frame），输出形如 frame_000001.png"
    )
    parser.add_argument(
        "--pad", type=int, default=6,
        help="帧号补零位数（默认 6）"
    )
    parser.add_argument(
        "--start", type=int, default=0,
        help="起始帧索引（包含），默认 0"
    )
    parser.add_argument(
        "--end", type=int, default=-1,
        help="结束帧索引（不包含），默认 -1 表示到结尾"
    )
    parser.add_argument(
        "--step", type=int, default=1,
        help="抽帧步长，默认 1（每一帧都保存）"
    )
    parser.add_argument(
        "--jpeg-quality", type=int, default=95,
        help="JPEG 质量（1-100），默认 95"
    )
    parser.add_argument(
        "--backend", type=str, default="auto", choices=["auto", "cv2", "imageio"],
        help="解码后端：auto / cv2 / imageio"
    )
    return parser.parse_args()


def ensure_output_dir(video_path: Path, output: str | None) -> Path:
    if output:
        out_dir = Path(output)
    else:
        out_dir = video_path.parent / f"{video_path.stem}_frames"
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir


def extract_with_cv2(video_path: Path, out_dir: Path, args) -> int:
    import cv2  # type: ignore

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"无法打开视频：{video_path}")

    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    print(f"[cv2] 视频总帧数={total}, FPS={fps:.2f}")

    start = max(0, args.start)
    end = total if args.end < 0 else min(args.end, total)
    step = max(1, args.step)

    # 跳到起始帧
    if start > 0:
        cap.set(cv2.CAP_PROP_POS_FRAMES, start)

    saved = 0
    idx = start
    ext = args.format.lower()
    write_params = []
    if ext in ("jpg", "jpeg"):
        write_params = [int(cv2.IMWRITE_JPEG_QUALITY), int(args.jpeg_quality)]
    elif ext == "webp":
        write_params = [int(cv2.IMWRITE_WEBP_QUALITY), int(args.jpeg_quality)]

    while idx < end:
        ret, frame = cap.read()
        if not ret:
            break
        if (idx - start) % step == 0:
            filename = f"{args.prefix}_{str(idx).zfill(args.pad)}.{ext}"
            out_path = out_dir / filename
            ok = cv2.imwrite(str(out_path), frame, write_params) if write_params else cv2.imwrite(str(out_path), frame)
            if not ok:
                print(f"[警告] 写入失败：{out_path}", file=sys.stderr)
            else:
                saved += 1
        idx += 1

        if saved % 100 == 0 and saved > 0:
            print(f"  已保存 {saved} 帧（当前帧索引 {idx}）")

    cap.release()
    return saved


def extract_with_imageio(video_path: Path, out_dir: Path, args) -> int:
    import imageio.v3 as iio  # type: ignore
    import numpy as np  # noqa: F401

    try:
        from PIL import Image  # type: ignore
    except ImportError:
        raise RuntimeError("使用 imageio 后端需要安装 Pillow：pip install pillow")

    start = max(0, args.start)
    end = args.end
    step = max(1, args.step)

    print("[imageio] 开始读取视频帧...")
    saved = 0
    ext = args.format.lower()

    for idx, frame in enumerate(iio.imiter(str(video_path), plugin="pyav")):
        if idx < start:
            continue
        if end >= 0 and idx >= end:
            break
        if (idx - start) % step != 0:
            continue

        filename = f"{args.prefix}_{str(idx).zfill(args.pad)}.{ext}"
        out_path = out_dir / filename
        img = Image.fromarray(frame)
        save_kwargs = {}
        if ext in ("jpg", "jpeg"):
            save_kwargs["quality"] = int(args.jpeg_quality)
        elif ext == "webp":
            save_kwargs["quality"] = int(args.jpeg_quality)
        img.save(out_path, **save_kwargs)
        saved += 1

        if saved % 100 == 0:
            print(f"  已保存 {saved} 帧（当前帧索引 {idx}）")

    return saved


def main():
    args = parse_args()
    video_path = Path(args.video).expanduser().resolve()
    if not video_path.is_file():
        print(f"[错误] 视频文件不存在：{video_path}", file=sys.stderr)
        sys.exit(1)

    out_dir = ensure_output_dir(video_path, args.output)
    print(f"输入视频：{video_path}")
    print(f"输出目录：{out_dir}")

    backend = args.backend
    if backend == "auto":
        try:
            import cv2  # noqa: F401
            backend = "cv2"
        except ImportError:
            backend = "imageio"

    print(f"使用后端：{backend}")

    if backend == "cv2":
        try:
            saved = extract_with_cv2(video_path, out_dir, args)
        except ImportError:
            print("[警告] 未安装 opencv-python，回退到 imageio 后端", file=sys.stderr)
            saved = extract_with_imageio(video_path, out_dir, args)
    else:
        saved = extract_with_imageio(video_path, out_dir, args)

    print(f"完成！共保存 {saved} 张图片到：{out_dir}")


if __name__ == "__main__":
    main()
