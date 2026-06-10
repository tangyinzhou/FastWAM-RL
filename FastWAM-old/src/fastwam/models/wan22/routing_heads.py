from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn


class RoutingHeads(nn.Module):
    """Classification heads attached to MoT video-prefill tokens."""

    def __init__(
        self,
        hidden_dim: int,
        text_reasoning_head_num_classes: int = 2,
        video_reasoning_head_num_classes: int = 2,
        pooling: str = "first_frame_mean",
        mlp_hidden_dim: int | None = None,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.text_reasoning_head_num_classes = int(text_reasoning_head_num_classes)
        self.video_reasoning_head_num_classes = int(video_reasoning_head_num_classes)
        self.pooling = str(pooling).strip().lower()
        if self.text_reasoning_head_num_classes <= 0 or self.video_reasoning_head_num_classes <= 0:
            raise ValueError("Routing head class counts must be positive.")
        if self.pooling not in {"first_frame_mean", "all_mean", "first_and_all_mean"}:
            raise ValueError(
                "Unsupported routing pooling mode: "
                f"{pooling}. Expected one of: first_frame_mean, all_mean, first_and_all_mean."
            )

        pooled_dim = self.hidden_dim * (2 if self.pooling == "first_and_all_mean" else 1)
        mlp_hidden_dim = int(mlp_hidden_dim or pooled_dim)
        self.backbone = nn.Sequential(
            nn.LayerNorm(pooled_dim),
            nn.Linear(pooled_dim, mlp_hidden_dim),
            nn.GELU(),
            nn.Dropout(float(dropout)),
            nn.Linear(mlp_hidden_dim, self.hidden_dim),
            nn.GELU(),
        )
        self.text_reasoning_head = nn.Linear(self.hidden_dim, self.text_reasoning_head_num_classes)
        self.video_reasoning_head = nn.Linear(self.hidden_dim, self.video_reasoning_head_num_classes)

    @classmethod
    def from_config(cls, hidden_dim: int, cfg: dict[str, Any]) -> "RoutingHeads":
        return cls(
            hidden_dim=hidden_dim,
            text_reasoning_head_num_classes=int(cfg.get("text_reasoning_head_num_classes", 2)),
            video_reasoning_head_num_classes=int(cfg.get("video_reasoning_head_num_classes", 2)),
            pooling=str(cfg.get("pooling", "first_frame_mean")),
            mlp_hidden_dim=cfg.get("mlp_hidden_dim", None),
            dropout=float(cfg.get("dropout", 0.0)),
        )

    def _pool(self, video_tokens: torch.Tensor, video_tokens_per_frame: int) -> torch.Tensor:
        if video_tokens.ndim != 3:
            raise ValueError(f"`video_tokens` must be [B,S,D], got {tuple(video_tokens.shape)}")
        if video_tokens.shape[-1] != self.hidden_dim:
            raise ValueError(
                f"`video_tokens` hidden dim mismatch: got {video_tokens.shape[-1]}, expected {self.hidden_dim}"
            )
        video_tokens_per_frame = int(video_tokens_per_frame)
        if video_tokens_per_frame <= 0:
            raise ValueError(f"`video_tokens_per_frame` must be positive, got {video_tokens_per_frame}")
        first_frame_tokens = video_tokens[:, : min(video_tokens_per_frame, video_tokens.shape[1])]
        first_mean = first_frame_tokens.mean(dim=1)
        if self.pooling == "first_frame_mean":
            return first_mean
        all_mean = video_tokens.mean(dim=1)
        if self.pooling == "all_mean":
            return all_mean
        return torch.cat([first_mean, all_mean], dim=-1)

    def forward(self, video_tokens: torch.Tensor, video_tokens_per_frame: int) -> dict[str, torch.Tensor]:
        pooled = self._pool(video_tokens, video_tokens_per_frame)
        hidden = self.backbone(pooled)
        return {
            "text_reasoning_head_logits": self.text_reasoning_head(hidden),
            "video_reasoning_head_logits": self.video_reasoning_head(hidden),
            "pooled": pooled,
            "hidden": hidden,
        }

