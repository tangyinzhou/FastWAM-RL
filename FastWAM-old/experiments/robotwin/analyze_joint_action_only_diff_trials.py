import argparse
import json
from pathlib import Path
import re
from typing import Any

import matplotlib.pyplot as plt
import numpy as np


def _load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _load_policy_actions(run_dir: Path) -> dict[int, np.ndarray]:
    report_path = run_dir / "joint_action_diff_report.json"
    if not report_path.exists():
        raise FileNotFoundError(
            f"Missing analysis report: {report_path}. "
            "Please run eval with EVALUATION.record_policy_actions=true."
        )
    report = _load_json(report_path)
    out: dict[int, np.ndarray] = {}
    for episode in report.get("episodes", []):
        episode_idx = int(episode.get("episode_idx", -1))
        actions = np.asarray(episode.get("policy_actions", []), dtype=np.float32)
        if episode_idx >= 0:
            out[episode_idx] = actions
    return out


def _load_episode_success(run_dir: Path) -> dict[int, bool]:
    episode_result_path = run_dir / "_episode_results.json"
    if episode_result_path.exists():
        payload = _load_json(episode_result_path)
        out: dict[int, bool] = {}
        for item in payload.get("episodes", []):
            idx = int(item.get("episode_idx", -1))
            if idx >= 0:
                out[idx] = bool(item.get("success", False))
        return out

    # Fallback: infer from renamed eval videos when _episode_results.json is missing.
    out: dict[int, bool] = {}
    pattern = re.compile(r"episode(\d+)_randomized-(true|false)_success-(true|false)\.mp4")
    for video in run_dir.glob("episode*_randomized-*_success-*.mp4"):
        m = pattern.fullmatch(video.name)
        if m is None:
            continue
        episode_idx = int(m.group(1))
        success = m.group(3).lower() == "true"
        out[episode_idx] = success
    if not out:
        raise FileNotFoundError(
            "Cannot load episode success labels. "
            f"Expected {episode_result_path} or renamed episode videos under {run_dir}."
        )
    return out


def _plot_trial_actions(
    episode_idx: int,
    joint_actions: np.ndarray,
    action_only_actions: np.ndarray,
    joint_success: bool,
    action_only_success: bool,
    output_dir: Path,
) -> None:
    action_dim = int(
        max(
            joint_actions.shape[1] if joint_actions.ndim == 2 and joint_actions.size > 0 else 0,
            action_only_actions.shape[1] if action_only_actions.ndim == 2 and action_only_actions.size > 0 else 0,
        )
    )
    if action_dim == 0:
        return

    ncols = 2
    nrows = int(np.ceil(action_dim / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(16, 3.2 * nrows), sharex=False)
    axes = np.array(axes).reshape(-1)

    for dim in range(action_dim):
        ax = axes[dim]
        if joint_actions.ndim == 2 and dim < joint_actions.shape[1]:
            ax.plot(np.arange(joint_actions.shape[0]), joint_actions[:, dim], label="joint", linewidth=1.5)
        if action_only_actions.ndim == 2 and dim < action_only_actions.shape[1]:
            ax.plot(
                np.arange(action_only_actions.shape[0]),
                action_only_actions[:, dim],
                label="action_only",
                linewidth=1.5,
            )
        ax.set_title(f"action_dim_{dim}")
        ax.grid(alpha=0.3)
        if dim == 0:
            ax.legend()

    for i in range(action_dim, len(axes)):
        axes[i].axis("off")

    fig.suptitle(
        f"episode={episode_idx} | joint_success={joint_success} | action_only_success={action_only_success}",
        fontsize=12,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    out_path = output_dir / f"episode_{episode_idx:03d}_action_traces.png"
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def _plot_trial_diff(
    episode_idx: int,
    joint_actions: np.ndarray,
    action_only_actions: np.ndarray,
    output_dir: Path,
) -> dict[str, Any]:
    if joint_actions.ndim != 2 or action_only_actions.ndim != 2:
        return {"aligned_steps": 0, "aligned_dims": 0, "mean_l2": None, "max_l2": None}

    aligned_steps = int(min(joint_actions.shape[0], action_only_actions.shape[0]))
    aligned_dims = int(min(joint_actions.shape[1], action_only_actions.shape[1]))
    if aligned_steps <= 0 or aligned_dims <= 0:
        return {"aligned_steps": 0, "aligned_dims": 0, "mean_l2": None, "max_l2": None}

    joint_aligned = joint_actions[:aligned_steps, :aligned_dims]
    action_aligned = action_only_actions[:aligned_steps, :aligned_dims]
    diff = joint_aligned - action_aligned
    per_step_l2 = np.linalg.norm(diff, axis=-1)
    per_step_max_abs = np.max(np.abs(diff), axis=-1)

    ncols = 2
    nrows = int(np.ceil(aligned_dims / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(16, 3.2 * nrows), sharex=True)
    axes = np.array(axes).reshape(-1)

    steps = np.arange(aligned_steps)
    for dim in range(aligned_dims):
        ax = axes[dim]
        ax.plot(steps, diff[:, dim], label=f"dim_{dim}", linewidth=1.2)
        ax.axhline(0.0, linestyle="--", linewidth=0.8, color="gray")
        ax.set_title(f"diff_dim_{dim} (joint - action_only)")
        ax.grid(alpha=0.3)
        if dim == 0:
            ax.legend()

    for i in range(aligned_dims, len(axes)):
        axes[i].axis("off")

    fig.suptitle(f"episode={episode_idx} per-dim action diff", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    diff_path = output_dir / f"episode_{episode_idx:03d}_action_diff_dims.png"
    fig.savefig(diff_path, dpi=180)
    plt.close(fig)

    fig2, ax2 = plt.subplots(1, 1, figsize=(10, 4))
    ax2.plot(steps, per_step_l2, label="per_step_l2", linewidth=1.5)
    ax2.plot(steps, per_step_max_abs, label="per_step_max_abs", linewidth=1.5)
    ax2.set_title(f"episode={episode_idx} action diff magnitude")
    ax2.set_xlabel("step")
    ax2.grid(alpha=0.3)
    ax2.legend()
    fig2.tight_layout()
    mag_path = output_dir / f"episode_{episode_idx:03d}_action_diff_magnitude.png"
    fig2.savefig(mag_path, dpi=180)
    plt.close(fig2)

    return {
        "aligned_steps": aligned_steps,
        "aligned_dims": aligned_dims,
        "mean_l2": float(np.mean(per_step_l2)),
        "max_l2": float(np.max(per_step_l2)),
        "mean_max_abs": float(np.mean(per_step_max_abs)),
        "max_max_abs": float(np.max(per_step_max_abs)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare RobotWin joint-only vs action-only runs and plot mismatched-success episodes."
    )
    parser.add_argument("--joint-run-dir", type=Path, required=True)
    parser.add_argument("--action-only-run-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    joint_actions_map = _load_policy_actions(args.joint_run_dir)
    action_actions_map = _load_policy_actions(args.action_only_run_dir)
    joint_success = _load_episode_success(args.joint_run_dir)
    action_success = _load_episode_success(args.action_only_run_dir)

    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    common_episodes = sorted(set(joint_success.keys()) & set(action_success.keys()))
    mismatch_episodes = [idx for idx in common_episodes if joint_success[idx] != action_success[idx]]

    summary: dict[str, Any] = {
        "joint_run_dir": str(args.joint_run_dir),
        "action_only_run_dir": str(args.action_only_run_dir),
        "num_common_episodes": int(len(common_episodes)),
        "num_mismatch_episodes": int(len(mismatch_episodes)),
        "mismatch_episodes": [],
    }

    for episode_idx in mismatch_episodes:
        joint_actions = joint_actions_map.get(episode_idx, np.zeros((0, 0), dtype=np.float32))
        action_only_actions = action_actions_map.get(episode_idx, np.zeros((0, 0), dtype=np.float32))
        _plot_trial_actions(
            episode_idx=episode_idx,
            joint_actions=joint_actions,
            action_only_actions=action_only_actions,
            joint_success=joint_success[episode_idx],
            action_only_success=action_success[episode_idx],
            output_dir=output_dir,
        )
        diff_stats = _plot_trial_diff(
            episode_idx=episode_idx,
            joint_actions=joint_actions,
            action_only_actions=action_only_actions,
            output_dir=output_dir,
        )
        summary["mismatch_episodes"].append(
            {
                "episode_idx": int(episode_idx),
                "joint_success": bool(joint_success[episode_idx]),
                "action_only_success": bool(action_success[episode_idx]),
                "joint_num_actions": int(joint_actions.shape[0]) if joint_actions.ndim == 2 else 0,
                "action_only_num_actions": int(action_only_actions.shape[0]) if action_only_actions.ndim == 2 else 0,
                "diff_stats": diff_stats,
            }
        )

    summary_path = output_dir / "mismatch_summary.json"
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(f"Compared {len(common_episodes)} common episodes.")
    print(f"Mismatched episodes: {len(mismatch_episodes)}")
    print(f"Summary saved to: {summary_path}")


if __name__ == "__main__":
    main()
