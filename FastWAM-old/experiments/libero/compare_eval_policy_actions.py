import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def _load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _actions_for_trial(results: dict, trial_idx: int) -> np.ndarray:
    for item in results.get("policy_actions_per_trial", []):
        if int(item.get("trial_idx", -1)) == int(trial_idx):
            return np.asarray(item.get("actions", []), dtype=np.float32)
    return np.zeros((0, 0), dtype=np.float32)


def _is_success(results: dict, trial_idx: int) -> bool:
    return int(trial_idx) in {int(x) for x in results.get("success_episodes", [])}


def _plot_action_overlay(
    *,
    baseline: np.ndarray,
    candidate: np.ndarray,
    baseline_label: str,
    candidate_label: str,
    trial_idx: int,
    output_path: Path,
) -> None:
    action_dim = int(
        max(
            baseline.shape[1] if baseline.ndim == 2 and baseline.size > 0 else 0,
            candidate.shape[1] if candidate.ndim == 2 and candidate.size > 0 else 0,
        )
    )
    if action_dim == 0:
        raise ValueError("No recorded actions found to plot.")

    ncols = 2
    nrows = int(np.ceil(action_dim / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(16, 3.2 * nrows), sharex=True)
    axes = np.asarray(axes).reshape(-1)

    for dim in range(action_dim):
        ax = axes[dim]
        if baseline.ndim == 2 and dim < baseline.shape[1]:
            ax.plot(
                np.arange(baseline.shape[0]),
                baseline[:, dim],
                label=baseline_label,
                linewidth=1.4,
            )
        if candidate.ndim == 2 and dim < candidate.shape[1]:
            ax.plot(
                np.arange(candidate.shape[0]),
                candidate[:, dim],
                label=candidate_label,
                linewidth=1.4,
            )
        ax.set_title(f"action_dim_{dim}")
        ax.grid(alpha=0.3)
        if dim == 0:
            ax.legend()

    for idx in range(action_dim, len(axes)):
        axes[idx].axis("off")

    fig.suptitle(f"trial={trial_idx} policy action traces", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def _plot_action_diff(
    *,
    baseline: np.ndarray,
    candidate: np.ndarray,
    baseline_label: str,
    candidate_label: str,
    trial_idx: int,
    output_dir: Path,
) -> dict:
    if baseline.ndim != 2 or candidate.ndim != 2:
        return {"aligned_steps": 0, "aligned_dims": 0}

    aligned_steps = int(min(baseline.shape[0], candidate.shape[0]))
    aligned_dims = int(min(baseline.shape[1], candidate.shape[1]))
    if aligned_steps <= 0 or aligned_dims <= 0:
        return {"aligned_steps": 0, "aligned_dims": 0}

    baseline_aligned = baseline[:aligned_steps, :aligned_dims]
    candidate_aligned = candidate[:aligned_steps, :aligned_dims]
    diff = candidate_aligned - baseline_aligned
    per_step_l2 = np.linalg.norm(diff, axis=-1)
    per_step_max_abs = np.max(np.abs(diff), axis=-1)

    ncols = 2
    nrows = int(np.ceil(aligned_dims / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(16, 3.2 * nrows), sharex=True)
    axes = np.asarray(axes).reshape(-1)
    steps = np.arange(aligned_steps)

    for dim in range(aligned_dims):
        ax = axes[dim]
        ax.plot(steps, diff[:, dim], linewidth=1.2)
        ax.axhline(0.0, color="gray", linestyle="--", linewidth=0.8)
        ax.set_title(f"diff_dim_{dim} ({candidate_label} - {baseline_label})")
        ax.grid(alpha=0.3)

    for idx in range(aligned_dims, len(axes)):
        axes[idx].axis("off")

    fig.suptitle(f"trial={trial_idx} per-dim action diff", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(output_dir / f"trial_{trial_idx:03d}_action_diff_dims.png", dpi=180)
    plt.close(fig)

    fig2, ax2 = plt.subplots(1, 1, figsize=(10, 4))
    ax2.plot(steps, per_step_l2, label="per_step_l2", linewidth=1.5)
    ax2.plot(steps, per_step_max_abs, label="per_step_max_abs", linewidth=1.5)
    ax2.set_title(f"trial={trial_idx} action diff magnitude")
    ax2.set_xlabel("policy step")
    ax2.grid(alpha=0.3)
    ax2.legend()
    fig2.tight_layout()
    fig2.savefig(output_dir / f"trial_{trial_idx:03d}_action_diff_magnitude.png", dpi=180)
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
    parser = argparse.ArgumentParser(description="Compare recorded policy actions from two LIBERO eval JSON files.")
    parser.add_argument("--baseline-results", type=Path, required=True)
    parser.add_argument("--candidate-results", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--baseline-label", type=str, default="baseline")
    parser.add_argument("--candidate-label", type=str, default="candidate")
    parser.add_argument("--trial-idx", type=int, default=0)
    args = parser.parse_args()

    baseline_results = _load_json(args.baseline_results)
    candidate_results = _load_json(args.candidate_results)
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    baseline_actions = _actions_for_trial(baseline_results, args.trial_idx)
    candidate_actions = _actions_for_trial(candidate_results, args.trial_idx)
    if baseline_actions.size == 0 or candidate_actions.size == 0:
        raise ValueError(
            "Missing recorded actions. Re-run eval with EVALUATION.record_policy_actions=true "
            "for both result files."
        )

    _plot_action_overlay(
        baseline=baseline_actions,
        candidate=candidate_actions,
        baseline_label=args.baseline_label,
        candidate_label=args.candidate_label,
        trial_idx=args.trial_idx,
        output_path=output_dir / f"trial_{args.trial_idx:03d}_action_overlay.png",
    )
    diff_stats = _plot_action_diff(
        baseline=baseline_actions,
        candidate=candidate_actions,
        baseline_label=args.baseline_label,
        candidate_label=args.candidate_label,
        trial_idx=args.trial_idx,
        output_dir=output_dir,
    )

    summary = {
        "baseline_results": str(args.baseline_results),
        "candidate_results": str(args.candidate_results),
        "baseline_label": args.baseline_label,
        "candidate_label": args.candidate_label,
        "trial_idx": int(args.trial_idx),
        "baseline_success": _is_success(baseline_results, args.trial_idx),
        "candidate_success": _is_success(candidate_results, args.trial_idx),
        "baseline_action_shape": list(baseline_actions.shape),
        "candidate_action_shape": list(candidate_actions.shape),
        "diff_stats": diff_stats,
    }
    summary_path = output_dir / "action_compare_summary.json"
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(f"Saved action comparison to: {output_dir}")
    print(f"Summary: {summary_path}")


if __name__ == "__main__":
    main()
