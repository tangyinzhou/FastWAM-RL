import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def _load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _actions_by_trial(results: dict) -> dict[int, np.ndarray]:
    per_trial = results.get("policy_actions_per_trial", [])
    out: dict[int, np.ndarray] = {}
    for item in per_trial:
        trial_idx = int(item["trial_idx"])
        arr = np.asarray(item.get("actions", []), dtype=np.float32)
        out[trial_idx] = arr
    return out


def _success_by_trial(results: dict, num_trials: int) -> dict[int, bool]:
    success_set = set(int(x) for x in results.get("success_episodes", []))
    return {i: (i in success_set) for i in range(num_trials)}


def _plot_trial(
    trial_idx: int,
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
        f"trial={trial_idx} | joint_success={joint_success} | action_only_success={action_only_success}",
        fontsize=12,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    out_path = output_dir / f"trial_{trial_idx:03d}_action_traces.png"
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def _plot_trial_diff(
    trial_idx: int,
    joint_actions: np.ndarray,
    action_only_actions: np.ndarray,
    output_dir: Path,
) -> dict:
    """Plot per-step action difference (joint - action_only)."""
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

    fig.suptitle(f"trial={trial_idx} per-dim action diff", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    diff_path = output_dir / f"trial_{trial_idx:03d}_action_diff_dims.png"
    fig.savefig(diff_path, dpi=180)
    plt.close(fig)

    fig2, ax2 = plt.subplots(1, 1, figsize=(10, 4))
    ax2.plot(steps, per_step_l2, label="per_step_l2", linewidth=1.5)
    ax2.plot(steps, per_step_max_abs, label="per_step_max_abs", linewidth=1.5)
    ax2.set_title(f"trial={trial_idx} action diff magnitude")
    ax2.set_xlabel("step")
    ax2.grid(alpha=0.3)
    ax2.legend()
    fig2.tight_layout()
    mag_path = output_dir / f"trial_{trial_idx:03d}_action_diff_magnitude.png"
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
        description="Compare joint vs action-only eval results and plot action traces for mismatched success trials."
    )
    parser.add_argument("--joint-results", type=Path, required=True)
    parser.add_argument("--action-only-results", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    joint_results = _load_json(args.joint_results)
    action_results = _load_json(args.action_only_results)
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    num_trials = int(min(joint_results.get("total_episodes", 0), action_results.get("total_episodes", 0)))
    joint_success = _success_by_trial(joint_results, num_trials)
    action_success = _success_by_trial(action_results, num_trials)

    mismatch_trials = [i for i in range(num_trials) if joint_success[i] != action_success[i]]
    joint_actions_map = _actions_by_trial(joint_results)
    action_actions_map = _actions_by_trial(action_results)

    summary = {
        "joint_results": str(args.joint_results),
        "action_only_results": str(args.action_only_results),
        "num_trials_compared": num_trials,
        "num_mismatch_trials": len(mismatch_trials),
        "mismatch_trials": [],
    }

    for trial_idx in mismatch_trials:
        joint_actions = joint_actions_map.get(trial_idx, np.zeros((0, 0), dtype=np.float32))
        action_only_actions = action_actions_map.get(trial_idx, np.zeros((0, 0), dtype=np.float32))
        _plot_trial(
            trial_idx=trial_idx,
            joint_actions=joint_actions,
            action_only_actions=action_only_actions,
            joint_success=joint_success[trial_idx],
            action_only_success=action_success[trial_idx],
            output_dir=output_dir,
        )
        diff_stats = _plot_trial_diff(
            trial_idx=trial_idx,
            joint_actions=joint_actions,
            action_only_actions=action_only_actions,
            output_dir=output_dir,
        )
        summary["mismatch_trials"].append(
            {
                "trial_idx": trial_idx,
                "joint_success": bool(joint_success[trial_idx]),
                "action_only_success": bool(action_success[trial_idx]),
                "joint_num_actions": int(joint_actions.shape[0]) if joint_actions.ndim == 2 else 0,
                "action_only_num_actions": int(action_only_actions.shape[0]) if action_only_actions.ndim == 2 else 0,
                "diff_stats": diff_stats,
            }
        )

    summary_path = output_dir / "mismatch_summary.json"
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(f"Compared {num_trials} trials.")
    print(f"Mismatched trials: {len(mismatch_trials)}")
    print(f"Summary saved to: {summary_path}")


if __name__ == "__main__":
    main()
