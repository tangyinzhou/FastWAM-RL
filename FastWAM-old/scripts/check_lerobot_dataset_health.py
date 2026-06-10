#!/usr/bin/env python3
"""Check LeRobot-style datasets for broken videos and empty task prompts."""

from __future__ import annotations

import argparse
import json
import math
import subprocess
from pathlib import Path
from typing import Any

try:
    from tqdm import tqdm
except ImportError:  # pragma: no cover
    tqdm = None


def _read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _format_template(
    template: str,
    episode_index: int,
    chunks_size: int,
    *,
    video_key: str | None = None,
) -> Path:
    episode_chunk = episode_index // chunks_size
    return Path(
        template.format(
            episode_index=episode_index,
            episode_chunk=episode_chunk,
            video_key=video_key,
        )
    )


def _load_parquet(path: Path):
    try:
        import pandas as pd
    except ImportError as exc:
        raise RuntimeError("This script requires pandas/pyarrow to read parquet files.") from exc
    return pd.read_parquet(path)


def _ffprobe_video(path: Path, timeout_s: float) -> tuple[dict[str, Any] | None, str | None]:
    command = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-count_frames",
        "-show_entries",
        "stream=width,height,avg_frame_rate,duration,nb_frames,nb_read_frames",
        "-of",
        "json",
        str(path),
    ]
    try:
        proc = subprocess.run(command, capture_output=True, text=True, timeout=timeout_s, check=False)
    except subprocess.TimeoutExpired:
        return None, f"ffprobe timeout after {timeout_s}s"
    if proc.returncode != 0:
        return None, proc.stderr.strip() or f"ffprobe exited {proc.returncode}"
    try:
        payload = json.loads(proc.stdout)
        streams = payload.get("streams") or []
        if not streams:
            return None, "ffprobe found no video stream"
        return streams[0], None
    except Exception as exc:
        return None, f"failed to parse ffprobe json: {exc}"


def _parse_float(value: Any) -> float | None:
    if value is None or value == "N/A":
        return None
    try:
        out = float(value)
    except Exception:
        return None
    if math.isnan(out) or math.isinf(out):
        return None
    return out


def _parse_int(value: Any) -> int | None:
    if value is None or value == "N/A":
        return None
    try:
        return int(value)
    except Exception:
        return None


def _decode_tail(path: Path, start_s: float, duration_s: float, timeout_s: float) -> str | None:
    command = [
        "ffmpeg",
        "-v",
        "error",
        "-ss",
        f"{max(start_s, 0.0):.6f}",
        "-i",
        str(path),
        "-t",
        f"{duration_s:.6f}",
        "-an",
        "-f",
        "null",
        "-",
    ]
    try:
        proc = subprocess.run(command, capture_output=True, text=True, timeout=timeout_s, check=False)
    except subprocess.TimeoutExpired:
        return f"ffmpeg tail decode timeout after {timeout_s}s"
    if proc.returncode != 0:
        return proc.stderr.strip() or f"ffmpeg tail decode exited {proc.returncode}"
    return None


def _task_map(dataset_dir: Path) -> dict[int, str]:
    tasks_path = dataset_dir / "meta" / "tasks.jsonl"
    task_rows = _read_jsonl(tasks_path)
    out: dict[int, str] = {}
    for row in task_rows:
        if "task_index" in row:
            out[int(row["task_index"])] = str(row.get("task", ""))
    return out


def _video_keys(info: dict[str, Any]) -> list[str]:
    features = info.get("features") or {}
    keys = []
    for key, value in features.items():
        if isinstance(value, dict) and value.get("dtype") == "video":
            keys.append(key)
    return sorted(keys)


def _episode_indices(
    info: dict[str, Any],
    max_episodes: int | None,
    episode_indices: str | None,
) -> list[int]:
    if episode_indices:
        return [int(x) for x in str(episode_indices).split(",") if x.strip()]
    total = int(info.get("total_episodes", 0))
    indices = list(range(total))
    if max_episodes is not None:
        indices = indices[: max(0, int(max_episodes))]
    return indices


def check_dataset(args: argparse.Namespace) -> dict[str, Any]:
    dataset_dir = Path(args.dataset_dir).expanduser().resolve()
    info = _read_json(dataset_dir / "meta" / "info.json")
    tasks = _task_map(dataset_dir)
    chunks_size = int(info.get("chunks_size", 1000))
    data_template = str(info["data_path"])
    video_template = str(info["video_path"])
    video_keys = _video_keys(info)
    fps = float(info.get("fps", 0) or 0)
    frame_dt = 1.0 / fps if fps > 0 else 0.0

    report: dict[str, Any] = {
        "dataset_dir": str(dataset_dir),
        "fps": fps,
        "video_keys": video_keys,
        "checked_episodes": 0,
        "bad_video_files": [],
        "bad_video_episodes": [],
        "empty_task_rows": [],
        "empty_subtask_rows": [],
        "missing_parquet": [],
        "summary": {},
    }
    bad_video_episode_set: set[int] = set()

    indices = _episode_indices(info, args.max_episodes, args.episode_indices)
    iterator = indices
    if tqdm is not None:
        iterator = tqdm(indices, desc="Checking episodes", unit="episode", dynamic_ncols=True)

    for ep_idx in iterator:
        parquet_rel = _format_template(data_template, ep_idx, chunks_size)
        parquet_path = dataset_dir / parquet_rel
        if not parquet_path.exists():
            report["missing_parquet"].append({"episode_index": ep_idx, "path": str(parquet_rel)})
            continue

        try:
            frame = _load_parquet(parquet_path)
        except Exception as exc:
            report["missing_parquet"].append(
                {"episode_index": ep_idx, "path": str(parquet_rel), "error": str(exc)}
            )
            continue

        report["checked_episodes"] += 1
        num_rows = int(len(frame))
        max_ts = None
        if "timestamp" in frame.columns and num_rows > 0:
            max_ts = float(frame["timestamp"].max())

        if "task_index" in frame.columns:
            for row_idx, task_index in enumerate(frame["task_index"].tolist()):
                task = tasks.get(int(task_index), "")
                if str(task).strip() == "":
                    report["empty_task_rows"].append(
                        {
                            "episode_index": ep_idx,
                            "row": row_idx,
                            "task_index": int(task_index),
                        }
                    )
                    break
        elif "task" in frame.columns:
            empty = frame["task"].fillna("").astype(str).str.strip() == ""
            if bool(empty.any()):
                row_idx = int(empty[empty].index[0])
                report["empty_task_rows"].append({"episode_index": ep_idx, "row": row_idx})

        subtask_col = "annotation.current_subtask"
        if subtask_col in frame.columns:
            empty_subtask = frame[subtask_col].fillna("").astype(str).str.strip() == ""
            if bool(empty_subtask.any()):
                row_idx = int(empty_subtask[empty_subtask].index[0])
                report["empty_subtask_rows"].append({"episode_index": ep_idx, "row": row_idx})

        for video_key in video_keys:
            video_rel = _format_template(
                video_template,
                ep_idx,
                chunks_size,
                video_key=video_key,
            )
            video_path = dataset_dir / video_rel
            video_record = {
                "episode_index": ep_idx,
                "video_key": video_key,
                "path": str(video_rel),
            }
            if not video_path.exists():
                video_record["error"] = "missing video file"
                report["bad_video_files"].append(video_record)
                bad_video_episode_set.add(ep_idx)
                continue

            stream, error = _ffprobe_video(video_path, args.ffprobe_timeout)
            if error is not None or stream is None:
                video_record["error"] = error
                report["bad_video_files"].append(video_record)
                bad_video_episode_set.add(ep_idx)
                continue

            duration = _parse_float(stream.get("duration"))
            nb_read_frames = _parse_int(stream.get("nb_read_frames")) or _parse_int(stream.get("nb_frames"))
            issues = []
            if duration is not None and max_ts is not None:
                # LeRobot may request a short future window; allow a small margin.
                required_end = max_ts
                if duration + args.timestamp_tolerance_s + frame_dt < required_end:
                    issues.append(
                        f"video duration {duration:.4f}s shorter than parquet max timestamp {max_ts:.4f}s"
                    )
            if nb_read_frames is not None and num_rows > 0 and nb_read_frames + 1 < num_rows:
                issues.append(f"video frames {nb_read_frames} fewer than parquet rows {num_rows}")
            if args.decode_tail_s > 0 and max_ts is not None:
                decode_error = _decode_tail(
                    video_path,
                    start_s=max_ts - args.decode_tail_s,
                    duration_s=args.decode_tail_s,
                    timeout_s=args.ffmpeg_timeout,
                )
                if decode_error:
                    issues.append(f"tail decode failed: {decode_error}")

            if issues:
                video_record["issues"] = issues
                video_record["duration"] = duration
                video_record["nb_read_frames"] = nb_read_frames
                video_record["parquet_rows"] = num_rows
                video_record["parquet_max_timestamp"] = max_ts
                report["bad_video_files"].append(video_record)
                bad_video_episode_set.add(ep_idx)

    report["bad_video_episodes"] = sorted(bad_video_episode_set)
    report["summary"] = {
        "bad_video_file_count": len(report["bad_video_files"]),
        "bad_video_episode_count": len(report["bad_video_episodes"]),
        "empty_task_episode_count": len({x["episode_index"] for x in report["empty_task_rows"]}),
        "empty_subtask_episode_count": len({x["episode_index"] for x in report["empty_subtask_rows"]}),
        "missing_or_unreadable_parquet_count": len(report["missing_parquet"]),
    }
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-dir", default="./data/robotwin2.0_selected")
    parser.add_argument("--output", default="./data/robotwin2.0_selected/health_report.json")
    parser.add_argument("--max-episodes", type=int, default=None)
    parser.add_argument("--episode-indices", default=None, help="Comma-separated episode ids, e.g. 956,957")
    parser.add_argument("--timestamp-tolerance-s", type=float, default=0.03)
    parser.add_argument("--decode-tail-s", type=float, default=0.5)
    parser.add_argument("--ffprobe-timeout", type=float, default=20.0)
    parser.add_argument("--ffmpeg-timeout", type=float, default=20.0)
    args = parser.parse_args()

    report = check_dataset(args)
    output = Path(args.output).expanduser()
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print(json.dumps(report["summary"], ensure_ascii=False, indent=2))
    print(f"Wrote report: {output}")
    if report["bad_video_episodes"]:
        episodes = ",".join(str(i) for i in report["bad_video_episodes"])
        print(f"Bad video episodes for Hydra exclude_episode_indices=[{episodes}]")


if __name__ == "__main__":
    main()
