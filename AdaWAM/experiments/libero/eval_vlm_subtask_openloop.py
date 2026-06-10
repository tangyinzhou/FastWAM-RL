#!/usr/bin/env python3
import argparse
import json
import random
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import imageio.v2 as imageio
import pandas as pd
from tqdm.auto import tqdm

# Ensure project root is importable when running as:
# python experiments/libero/eval_vlm_subtask_openloop.py
project_root = Path(__file__).resolve().parents[2]
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from experiments.libero.vlm_subtask_router import (
    VLMRouterConfig,
    VLMSubtaskRouter,
    load_task_subtask_candidates,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Offline open-loop subtask routing eval using VLM."
    )
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=Path("./data/libero_10_v2_pin_lerobot_512_20av1"),
    )
    parser.add_argument("--base-url", type=str, default="http://127.0.0.1:8000/v1")
    parser.add_argument(
        "--model-name",
        type=str,
        default="/workspace/tangyinzhou/FastWAM-RL/AdaWAM/checkpoints/Qwen/Qwen3.5-0.8B",
    )
    parser.add_argument("--api-key", type=str, default="")
    parser.add_argument("--max-samples", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--history-stride", type=int, default=32)
    parser.add_argument("--obs-frame-lag", type=int, default=1)
    parser.add_argument(
        "--camera-keys",
        type=str,
        default="",
        help="Comma-separated camera keys to use. Empty means all available cameras.",
    )
    parser.add_argument(
        "--max-images-per-prompt",
        type=int,
        default=8,
        help="Hard cap of images in one VLM prompt to fit server limit.",
    )
    parser.add_argument("--max-retries", type=int, default=5)
    parser.add_argument("--retry-sleep-s", type=float, default=1.0)
    parser.add_argument("--timeout-s", type=float, default=30.0)
    parser.add_argument(
        "--disable-response-format",
        action="store_true",
        help="Disable OpenAI response_format=json_object (useful for some vLLM/model combos).",
    )
    parser.add_argument(
        "--continue-on-routing-error",
        action="store_true",
        help="Continue evaluation when one sample fails to get a valid router response.",
    )
    parser.add_argument("--image-max-side", type=int, default=384)
    parser.add_argument(
        "--only-subtask-first-frame",
        action="store_true",
        help="Only evaluate frames that are the first frame of a subtask segment.",
    )
    parser.add_argument("--output-dir", type=Path, default=Path("./evaluate_results/libero/vlm_openloop"))
    return parser.parse_args()


def _load_episode_frame(camera_video_path: Path, frame_idx: int):
    if not camera_video_path.exists():
        raise FileNotFoundError(f"Missing camera video: {camera_video_path}")
    reader = imageio.get_reader(str(camera_video_path))
    try:
        frame = reader.get_data(int(frame_idx))
    finally:
        reader.close()
    return frame


def _collect_samples(
    dataset_dir: Path,
    max_samples: int,
    history_stride: int,
    obs_frame_lag: int,
    camera_keys: list[str] | None,
    max_images_per_prompt: int,
) -> list[dict[str, Any]]:
    episode_files = sorted((dataset_dir / "data").glob("chunk-*/episode_*.parquet"))
    if len(episode_files) == 0:
        raise FileNotFoundError(f"No episode parquet found under: {dataset_dir / 'data'}")

    samples: list[dict[str, Any]] = []
    for ep_path in episode_files:
        chunk_name = ep_path.parent.name
        episode_name = ep_path.stem
        df = pd.read_parquet(ep_path)
        required_cols = {"annotation.current_subtask"}
        missing = [x for x in required_cols if x not in df.columns]
        if missing:
            raise KeyError(f"Missing columns in {ep_path}: {missing}")
        task_col = None
        for candidate in (
            "instruction",
            "annotation.language.language_instruction",
            "task",
        ):
            if candidate in df.columns:
                task_col = candidate
                break
        if task_col is None:
            raise KeyError(
                f"Missing task text column in {ep_path}. "
                "Expected one of: instruction, annotation.language.language_instruction, task"
            )

        camera_dirs = sorted((dataset_dir / "videos" / chunk_name).glob("observation.images.*"))
        if len(camera_dirs) == 0:
            raise FileNotFoundError(f"No camera dirs under: {dataset_dir / 'videos' / chunk_name}")
        video_paths = {}
        for camera_dir in camera_dirs:
            camera_key = camera_dir.name.split("observation.images.", 1)[-1]
            if camera_keys is not None and camera_key not in camera_keys:
                continue
            candidate = camera_dir / f"{episode_name}.mp4"
            if candidate.exists():
                video_paths[camera_key] = candidate
        if len(video_paths) == 0:
            continue

        prev_subtask: str | None = None
        for frame_idx in range(len(df)):
            row = df.iloc[frame_idx]
            task = str(row[task_col])
            gt_subtask = str(row["annotation.current_subtask"])
            if gt_subtask.strip() == "":
                continue
            is_subtask_first_frame = (
                prev_subtask is None or str(gt_subtask) != str(prev_subtask)
            )
            prev_subtask = str(gt_subtask)
            obs_frame_idx = max(0, int(frame_idx) - int(obs_frame_lag))
            history_frame_indices = list(
                range(0, int(obs_frame_idx), max(1, int(history_stride)))
            )
            image_items: list[tuple[str, Any, bool, int]] = []
            for cam_name, path in video_paths.items():
                for hist_idx in history_frame_indices:
                    tag = f"{cam_name}|history_f{int(hist_idx):06d}"
                    image_items.append(
                        (
                            tag,
                            _load_episode_frame(path, int(hist_idx)),
                            False,
                            int(hist_idx),
                        )
                    )
                cur_tag = f"{cam_name}|current_f{int(obs_frame_idx):06d}"
                image_items.append(
                    (
                        cur_tag,
                        _load_episode_frame(path, int(obs_frame_idx)),
                        True,
                        int(obs_frame_idx),
                    )
                )

            limit = int(max_images_per_prompt)
            if limit > 0 and len(image_items) > limit:
                current_items = [x for x in image_items if x[2]]
                history_items = [x for x in image_items if not x[2]]
                history_items.sort(key=lambda x: x[3], reverse=True)
                kept: list[tuple[str, Any, bool, int]] = current_items[:limit]
                remain = max(0, limit - len(kept))
                if remain > 0:
                    kept.extend(history_items[:remain])
                # Preserve temporal presentation order old->new within kept items.
                kept.sort(key=lambda x: x[3])
                image_items = kept

            obs_images = {tag: image for tag, image, _, _ in image_items}
            samples.append(
                {
                    "task": task,
                    "gt_subtask": gt_subtask,
                    "obs_images": obs_images,
                    "episode": episode_name,
                    "frame_idx": int(frame_idx),
                    "obs_frame_idx": int(obs_frame_idx),
                    "history_frame_indices": history_frame_indices,
                    "history_stride": int(history_stride),
                    "is_subtask_first_frame": bool(is_subtask_first_frame),
                }
            )
            if len(samples) >= max_samples:
                return samples
    return samples


def main():
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    selected_camera_keys: list[str] | None = None
    if str(args.camera_keys).strip() != "":
        selected_camera_keys = [x.strip() for x in str(args.camera_keys).split(",") if x.strip()]

    task_to_candidates = load_task_subtask_candidates(str(args.dataset_dir))
    router = VLMSubtaskRouter(
        VLMRouterConfig(
            base_url=args.base_url,
            model_name=args.model_name,
            api_key=args.api_key,
            timeout_s=float(args.timeout_s),
            max_retries=int(args.max_retries),
            retry_sleep_s=float(args.retry_sleep_s),
            image_max_side=int(args.image_max_side),
            use_response_format=not bool(args.disable_response_format),
        )
    )

    samples = _collect_samples(
        args.dataset_dir,
        max_samples=int(args.max_samples),
        history_stride=int(args.history_stride),
        obs_frame_lag=int(args.obs_frame_lag),
        camera_keys=selected_camera_keys,
        max_images_per_prompt=int(args.max_images_per_prompt),
    )
    if len(samples) == 0:
        raise RuntimeError("No valid samples collected.")
    random.Random(int(args.seed)).shuffle(samples)

    details = []
    total = 0
    correct = 0
    total_first_frame = 0
    correct_first_frame = 0
    total_other_frame = 0
    correct_other_frame = 0
    skipped_no_candidate = 0
    skipped_non_first_frame = 0
    invalid_response_samples = 0
    per_task = defaultdict(lambda: {"total": 0, "correct": 0})
    confusion = defaultdict(lambda: defaultdict(int))

    progress = tqdm(samples, desc="Open-loop eval", unit="sample")
    for idx, sample in enumerate(progress):
        task = sample["task"]
        gt_subtask = sample["gt_subtask"]
        is_subtask_first_frame = bool(sample.get("is_subtask_first_frame", False))
        if args.only_subtask_first_frame and not is_subtask_first_frame:
            skipped_non_first_frame += 1
            continue
        candidates = task_to_candidates.get(task, [])
        if len(candidates) == 0:
            skipped_no_candidate += 1
            details.append(
                {
                    "sample_idx": idx,
                    "task": task,
                    "episode": sample["episode"],
                    "frame_idx": sample["frame_idx"],
                    "error": "no_candidates_for_task",
                }
            )
            continue
        if gt_subtask not in candidates:
            skipped_no_candidate += 1
            details.append(
                {
                    "sample_idx": idx,
                    "task": task,
                    "episode": sample["episode"],
                    "frame_idx": sample["frame_idx"],
                    "error": "gt_subtask_not_in_candidates",
                    "gt_subtask": gt_subtask,
                }
            )
            continue

        try:
            pred_id, pred_subtask = router.predict_subtask_id(
                task=task,
                candidates=candidates,
                obs_images=sample["obs_images"],
                temporal_context={
                    "obs_frame_idx": int(sample.get("obs_frame_idx", sample["frame_idx"])),
                    "history_frame_indices": list(sample.get("history_frame_indices", [])),
                    "history_stride": int(sample.get("history_stride", args.history_stride)),
                },
            )
        except Exception as exc:
            invalid_response_samples += 1
            details.append(
                {
                    "sample_idx": idx,
                    "task": task,
                    "episode": sample["episode"],
                    "frame_idx": sample["frame_idx"],
                    "obs_frame_idx": int(sample.get("obs_frame_idx", sample["frame_idx"])),
                    "is_subtask_first_frame": is_subtask_first_frame,
                    "error": "routing_failed",
                    "error_message": str(exc),
                    "router_debug": getattr(router, "last_debug", {}),
                    "num_candidates": len(candidates),
                    "candidates": candidates,
                }
            )
            if bool(args.continue_on_routing_error):
                progress.set_postfix(
                    evaluated=total,
                    correct=correct,
                    invalid=invalid_response_samples,
                    acc=f"{(float(correct) / float(total)) if total > 0 else 0.0:.3f}",
                    refresh=False,
                )
                continue
            raise
        gt_id = candidates.index(gt_subtask)
        is_correct = int(pred_id == gt_id)
        total += 1
        correct += is_correct
        if is_subtask_first_frame:
            total_first_frame += 1
            correct_first_frame += is_correct
        else:
            total_other_frame += 1
            correct_other_frame += is_correct
        per_task[task]["total"] += 1
        per_task[task]["correct"] += is_correct
        confusion[str(gt_id)][str(pred_id)] += 1

        details.append(
            {
                "sample_idx": idx,
                "task": task,
                "episode": sample["episode"],
                "frame_idx": sample["frame_idx"],
                "obs_frame_idx": int(sample.get("obs_frame_idx", sample["frame_idx"])),
                "history_frame_indices": list(sample.get("history_frame_indices", [])),
                "is_subtask_first_frame": is_subtask_first_frame,
                "gt_subtask": gt_subtask,
                "gt_subtask_id": gt_id,
                "pred_subtask_id": pred_id,
                "pred_subtask": pred_subtask,
                "correct": bool(is_correct),
                "num_candidates": len(candidates),
                "candidates": candidates,
            }
        )
        debug = getattr(router, "last_debug", {})
        print("\n===== VLM Open-Loop Debug =====", flush=True)
        print(f"[sample={idx}] task={task}", flush=True)
        print("[Question]", flush=True)
        print(str(debug.get("question_text", "")), flush=True)
        print("[VLM Raw Answer]", flush=True)
        print(str(debug.get("vlm_raw_content", "")), flush=True)
        print("[Decoded Answer]", flush=True)
        print(
            json.dumps(
                {
                    "parsed_json": debug.get("vlm_parsed_json", {}),
                    "pred_subtask_id": int(pred_id),
                    "pred_subtask": str(pred_subtask),
                    "gt_subtask_id": int(gt_id),
                    "gt_subtask": str(gt_subtask),
                    "is_subtask_first_frame": bool(is_subtask_first_frame),
                    "correct": bool(is_correct),
                },
                ensure_ascii=False,
            ),
            flush=True,
        )
        current_acc = (float(correct) / float(total)) if total > 0 else 0.0
        progress.set_postfix(
            evaluated=total,
            correct=correct,
            invalid=invalid_response_samples,
            acc=f"{current_acc:.3f}",
            refresh=False,
        )

    per_task_metrics = {}
    for task, stat in per_task.items():
        t = int(stat["total"])
        c = int(stat["correct"])
        per_task_metrics[task] = {
            "total": t,
            "correct": c,
            "accuracy": (float(c) / float(t)) if t > 0 else None,
        }

    summary = {
        "dataset_dir": str(args.dataset_dir),
        "base_url": args.base_url,
        "model_name": args.model_name,
        "history_stride": int(args.history_stride),
        "obs_frame_lag": int(args.obs_frame_lag),
        "camera_keys": selected_camera_keys if selected_camera_keys is not None else "all",
        "max_images_per_prompt": int(args.max_images_per_prompt),
        "total_collected_samples": len(samples),
        "evaluated_samples": total,
        "correct_samples": correct,
        "accuracy": (float(correct) / float(total)) if total > 0 else None,
        "only_subtask_first_frame": bool(args.only_subtask_first_frame),
        "first_frame_evaluated_samples": int(total_first_frame),
        "first_frame_correct_samples": int(correct_first_frame),
        "first_frame_accuracy": (
            float(correct_first_frame) / float(total_first_frame)
        )
        if total_first_frame > 0
        else None,
        "other_frame_evaluated_samples": int(total_other_frame),
        "other_frame_correct_samples": int(correct_other_frame),
        "other_frame_accuracy": (
            float(correct_other_frame) / float(total_other_frame)
        )
        if total_other_frame > 0
        else None,
        "skipped_no_candidate": skipped_no_candidate,
        "skipped_non_first_frame": int(skipped_non_first_frame),
        "invalid_response_samples": int(invalid_response_samples),
        "per_task_metrics": per_task_metrics,
        "confusion_matrix_by_id": {
            gt: dict(preds) for gt, preds in confusion.items()
        },
        "details": details,
    }

    output_path = args.output_dir / "vlm_subtask_openloop_metrics.json"
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"Saved: {output_path}")
    print(
        "Open-loop accuracy: "
        f"{summary['correct_samples']}/{summary['evaluated_samples']} "
        f"({summary['accuracy'] if summary['accuracy'] is not None else 'N/A'})"
    )
    print(
        "First-frame accuracy: "
        f"{summary['first_frame_correct_samples']}/{summary['first_frame_evaluated_samples']} "
        f"({summary['first_frame_accuracy'] if summary['first_frame_accuracy'] is not None else 'N/A'})"
    )
    print(
        "Other-frame accuracy: "
        f"{summary['other_frame_correct_samples']}/{summary['other_frame_evaluated_samples']} "
        f"({summary['other_frame_accuracy'] if summary['other_frame_accuracy'] is not None else 'N/A'})"
    )


if __name__ == "__main__":
    main()
