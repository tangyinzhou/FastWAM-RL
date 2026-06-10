from typing import Any, Optional, Sequence, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

from fastwam.utils.logging_config import get_logger

from .action_dit import ActionDiT
from .helpers.loader import load_wan22_ti2v_5b_components
from .mot import MoT
from .routing_heads import RoutingHeads
from .schedulers.scheduler_continuous import WanContinuousFlowMatchScheduler

logger = get_logger(__name__)


class FastWAM(torch.nn.Module):
    """MoT world model with video/action experts."""

    def __init__(
        self,
        video_expert,
        action_expert: ActionDiT,
        mot: MoT,
        vae,
        text_encoder=None,
        tokenizer=None,
        text_dim: Optional[int] = None,
        proprio_dim: Optional[int] = None,
        device: str = "cpu",
        torch_dtype: torch.dtype = torch.float32,
        video_train_shift: float = 5.0,
        video_infer_shift: float = 5.0,
        video_num_train_timesteps: int = 1000,
        action_train_shift: float = 5.0,
        action_infer_shift: float = 5.0,
        action_num_train_timesteps: int = 1000,
        loss_lambda_video: float = 1.0,
        loss_lambda_action: float = 1.0,
        aux_head: Optional[dict[str, Any]] = None,
        routing_heads: Optional[dict[str, Any]] = None,
    ):
        super().__init__()
        self.video_expert = video_expert
        self.action_expert = action_expert
        self.mot = mot
        # Keep trainer compatibility: optimizer and freeze logic use `model.dit`.
        self.dit = self.mot

        self.vae = vae
        self.text_encoder = text_encoder
        self.tokenizer = tokenizer
        if text_dim is None:
            if self.text_encoder is None:
                raise ValueError("`text_dim` is required when `text_encoder` is not loaded.")
            text_dim = int(self.text_encoder.dim)
        self.text_dim = int(text_dim)
        self.proprio_dim = None if proprio_dim is None else int(proprio_dim)
        if self.proprio_dim is not None:
            self.proprio_encoder = nn.Linear(self.proprio_dim, self.text_dim).to(torch_dtype)
        else:
            self.proprio_encoder = None

        self.train_video_scheduler = WanContinuousFlowMatchScheduler(
            num_train_timesteps=video_num_train_timesteps,
            shift=video_train_shift,
        )
        self.infer_video_scheduler = WanContinuousFlowMatchScheduler(
            num_train_timesteps=video_num_train_timesteps,
            shift=video_infer_shift,
        )
        self.train_action_scheduler = WanContinuousFlowMatchScheduler(
            num_train_timesteps=action_num_train_timesteps,
            shift=action_train_shift,
        )
        self.infer_action_scheduler = WanContinuousFlowMatchScheduler(
            num_train_timesteps=action_num_train_timesteps,
            shift=action_infer_shift,
        )
        # Optional aliases for consistency with Wan22Core naming.
        self.train_scheduler = self.train_video_scheduler
        self.infer_scheduler = self.infer_video_scheduler

        self.device = torch.device(device)
        self.torch_dtype = torch_dtype
        self.loss_lambda_video = float(loss_lambda_video)
        self.loss_lambda_action = float(loss_lambda_action)
        self._build_aux_head(aux_head=aux_head)
        self._build_routing_heads(routing_heads=routing_heads)

        self.to(self.device)

    def _build_aux_head(self, aux_head: Optional[dict[str, Any]]) -> None:
        aux_cfg = dict(aux_head or {})
        self.aux_head_enabled = bool(aux_cfg.get("enabled", False))
        self.aux_head_train_only = bool(aux_cfg.get("train_only", False))
        self.aux_loss_lambda_is_fine = float(aux_cfg.get("lambda_is_fine", 1.0))
        self.aux_loss_lambda_is_subtask_first_frame = float(
            aux_cfg.get("lambda_is_subtask_first_frame", 1.0)
        )
        self.aux_pos_weight_is_fine = (
            None
            if aux_cfg.get("pos_weight_is_fine", None) is None
            else float(aux_cfg.get("pos_weight_is_fine"))
        )
        self.aux_pos_weight_is_subtask_first_frame = (
            None
            if aux_cfg.get("pos_weight_is_subtask_first_frame", None) is None
            else float(aux_cfg.get("pos_weight_is_subtask_first_frame"))
        )
        self.aux_threshold_is_fine = float(aux_cfg.get("threshold_is_fine", 0.5))
        self.aux_threshold_is_subtask_first_frame = float(
            aux_cfg.get("threshold_is_subtask_first_frame", 0.5)
        )

        self.aux_cls_token = None
        self.aux_image_proj = None
        self.aux_proprio_proj = None
        self.aux_transformer = None
        self.aux_head_is_fine = None
        self.aux_head_is_subtask_first_frame = None
        self.aux_bce = None
        if not self.aux_head_enabled:
            return

        d_model = int(self.text_dim)
        num_heads = int(aux_cfg.get("num_heads", 8))
        num_layers = int(aux_cfg.get("num_layers", 2))
        ff_dim = int(aux_cfg.get("ffn_dim", d_model * 4))
        dropout = float(aux_cfg.get("dropout", 0.1))

        image_feature_dim = int(
            aux_cfg.get(
                "image_feature_dim",
                getattr(self.video_expert, "in_dim", 48),
            )
        )
        self.aux_cls_token = nn.Parameter(torch.zeros(1, 1, d_model))
        self.aux_image_proj = nn.Linear(image_feature_dim, d_model)
        if self.proprio_dim is not None:
            self.aux_proprio_proj = nn.Linear(int(self.proprio_dim), d_model)

        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=num_heads,
            dim_feedforward=ff_dim,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.aux_transformer = nn.TransformerEncoder(layer, num_layers=num_layers)
        self.aux_head_is_fine = nn.Linear(d_model, 1)
        self.aux_head_is_subtask_first_frame = nn.Linear(d_model, 1)
        self.aux_bce = nn.BCEWithLogitsLoss()

    def _build_routing_heads(self, routing_heads: Optional[dict[str, Any]]) -> None:
        route_cfg = dict(routing_heads or {})
        self.routing_heads_enabled = bool(route_cfg.get("enabled", False))
        self.routing_head_train_only = bool(route_cfg.get("train_only", False))
        self.routing_use_for_inference = bool(route_cfg.get("use_for_inference", False))
        self.routing_loss_lambda_text_reasoning_head = float(route_cfg.get("lambda_text_reasoning_head", 1.0))
        self.routing_loss_lambda_video_reasoning_head = float(route_cfg.get("lambda_video_reasoning_head", 1.0))
        self.routing_text_reasoning_head_label_key = str(
            route_cfg.get("text_reasoning_head_label_key", "routing.text_reasoning")
        )
        self.routing_video_reasoning_head_label_key = str(
            route_cfg.get("video_reasoning_head_label_key", "routing.video_reasoning")
        )
        self.routing_text_reasoning_head_threshold = float(
            route_cfg.get("text_reasoning_head_threshold", 0.5)
        )
        self.routing_video_reasoning_head_threshold = float(
            route_cfg.get("video_reasoning_head_threshold", 0.5)
        )
        self.routing_default_mode = str(route_cfg.get("default_mode", "action_only")).strip().lower()
        self.routing_mode_map = {
            str(key): str(value).strip().lower()
            for key, value in dict(route_cfg.get("mode_map", {})).items()
        }
        self.routing_return_logits = bool(route_cfg.get("return_logits", True))
        self.routing_heads = None
        if not self.routing_heads_enabled:
            return
        self.routing_heads = RoutingHeads.from_config(
            hidden_dim=int(getattr(self.video_expert, "hidden_dim")),
            cfg=route_cfg,
        ).to(dtype=self.torch_dtype)

    @staticmethod
    def _pos_weight_tensor(
        value: Optional[float],
        *,
        device: torch.device,
        dtype: torch.dtype,
    ) -> Optional[torch.Tensor]:
        if value is None:
            return None
        return torch.tensor(float(value), device=device, dtype=dtype)

    @classmethod
    def from_wan22_pretrained(
        cls,
        device: str = "cuda",
        torch_dtype: torch.dtype = torch.bfloat16,
        model_id: str = "Wan-AI/Wan2.2-TI2V-5B",
        tokenizer_model_id: str = "Wan-AI/Wan2.1-T2V-1.3B",
        tokenizer_max_len: int = 512,
        load_text_encoder: bool = True,
        proprio_dim: Optional[int] = None,
        redirect_common_files: bool = True,
        video_dit_config: dict[str, Any] | None = None,
        action_dit_config: dict[str, Any] | None = None,
        action_dit_pretrained_path: str | None = None,
        skip_dit_load_from_pretrain: bool = False,
        mot_checkpoint_mixed_attn: bool = True,
        video_train_shift: float = 5.0,
        video_infer_shift: float = 5.0,
        video_num_train_timesteps: int = 1000,
        action_train_shift: float = 5.0,
        action_infer_shift: float = 5.0,
        action_num_train_timesteps: int = 1000,
        loss_lambda_video: float = 1.0,
        loss_lambda_action: float = 1.0,
        aux_head: Optional[dict[str, Any]] = None,
        routing_heads: Optional[dict[str, Any]] = None,
    ):
        if video_dit_config is None:
            raise ValueError("`video_dit_config` is required for FastWAM.from_wan22_pretrained().")
        if "text_dim" not in video_dit_config:
            raise ValueError("`video_dit_config['text_dim']` is required for FastWAM.")

        components = load_wan22_ti2v_5b_components(
            device=device,
            torch_dtype=torch_dtype,
            model_id=model_id,
            tokenizer_model_id=tokenizer_model_id,
            tokenizer_max_len=tokenizer_max_len,
            redirect_common_files=redirect_common_files,
            dit_config=video_dit_config,
            skip_dit_load_from_pretrain=skip_dit_load_from_pretrain,
            load_text_encoder=load_text_encoder,
        )

        video_expert = components.dit
        action_expert = ActionDiT.from_pretrained(
            action_dit_config=action_dit_config,
            action_dit_pretrained_path=action_dit_pretrained_path,
            skip_dit_load_from_pretrain=skip_dit_load_from_pretrain,
            device=device,
            torch_dtype=torch_dtype,
        )
        if int(action_expert.num_heads) != int(video_expert.num_heads):
            raise ValueError("ActionDiT `num_heads` must match video expert for MoT mixed attention.")
        if int(action_expert.attn_head_dim) != int(video_expert.attn_head_dim):
            raise ValueError("ActionDiT `attn_head_dim` must match video expert for MoT mixed attention.")
        if int(len(action_expert.blocks)) != int(len(video_expert.blocks)):
            raise ValueError("ActionDiT `num_layers` must match video expert.")

        mot = MoT(
            mixtures={"video": video_expert, "action": action_expert},
            mot_checkpoint_mixed_attn=mot_checkpoint_mixed_attn,
        )

        model = cls(
            video_expert=video_expert,
            action_expert=action_expert,
            mot=mot,
            vae=components.vae,
            text_encoder=components.text_encoder,
            tokenizer=components.tokenizer,
            text_dim=int(video_dit_config["text_dim"]),
            proprio_dim=proprio_dim,
            device=device,
            torch_dtype=torch_dtype,
            video_train_shift=video_train_shift,
            video_infer_shift=video_infer_shift,
            video_num_train_timesteps=video_num_train_timesteps,
            action_train_shift=action_train_shift,
            action_infer_shift=action_infer_shift,
            action_num_train_timesteps=action_num_train_timesteps,
            loss_lambda_video=loss_lambda_video,
            loss_lambda_action=loss_lambda_action,
            aux_head=aux_head,
            routing_heads=routing_heads,
        )
        model.model_paths = {
            "video_dit": components.dit_path,
            "vae": components.vae_path,
            "text_encoder": components.text_encoder_path,
            "tokenizer": components.tokenizer_path,
            "action_dit_backbone": (
                "SKIPPED_PRETRAIN" if skip_dit_load_from_pretrain else action_dit_pretrained_path
            ),
        }
        return model

    def set_aux_head_train_mode(self) -> None:
        if not self.aux_head_enabled:
            raise ValueError("Aux head is disabled but aux-head-only training was requested.")
        self.eval()
        self.requires_grad_(False)
        trainable_modules = [
            self.aux_transformer,
            self.aux_image_proj,
            self.aux_head_is_fine,
            self.aux_head_is_subtask_first_frame,
        ]
        if self.aux_proprio_proj is not None:
            trainable_modules.append(self.aux_proprio_proj)
        for module in trainable_modules:
            if module is not None:
                module.train()
                module.requires_grad_(True)
        if self.aux_cls_token is not None:
            self.aux_cls_token.requires_grad_(True)

    def get_aux_head_parameters(self):
        if not self.aux_head_enabled:
            return []
        params = []
        modules = [
            self.aux_transformer,
            self.aux_image_proj,
            self.aux_head_is_fine,
            self.aux_head_is_subtask_first_frame,
            self.aux_proprio_proj,
        ]
        for module in modules:
            if module is not None:
                params.extend(list(module.parameters()))
        if self.aux_cls_token is not None:
            params.append(self.aux_cls_token)
        return params

    def set_routing_head_train_mode(self) -> None:
        if not self.routing_heads_enabled or self.routing_heads is None:
            raise ValueError("Routing heads are disabled but routing-head-only training was requested.")
        self.eval()
        self.requires_grad_(False)
        self.routing_heads.train()
        self.routing_heads.requires_grad_(True)

    def get_routing_head_parameters(self):
        if not self.routing_heads_enabled or self.routing_heads is None:
            return []
        return list(self.routing_heads.parameters())

    @staticmethod
    def _classification_pred_from_logits(logits: torch.Tensor, threshold: float) -> torch.Tensor:
        if logits.shape[-1] == 1:
            return (torch.sigmoid(logits.squeeze(-1)) >= float(threshold)).to(dtype=torch.long)
        return torch.argmax(logits, dim=-1).to(dtype=torch.long)

    @staticmethod
    def _routing_classification_loss(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        if logits.shape[-1] == 1:
            return F.binary_cross_entropy_with_logits(
                logits.squeeze(-1).float(),
                labels.to(device=logits.device, dtype=torch.float32).reshape(-1),
            )
        return F.cross_entropy(
            logits.float(),
            labels.to(device=logits.device, dtype=torch.long).reshape(-1),
        )

    @staticmethod
    def _find_aux_label(sample: dict[str, Any], candidates: Sequence[str]) -> Optional[torch.Tensor]:
        for key in candidates:
            if key in sample:
                value = sample[key]
                if isinstance(value, torch.Tensor):
                    return value
                return torch.as_tensor(value)
        return None

    def _find_routing_label(self, sample: dict[str, Any], key: str) -> Optional[torch.Tensor]:
        return self._find_aux_label(sample, candidates=(key, key.replace(".", "_")))

    def _routing_logits_to_payload(self, logits: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        text_reasoning_head_logits = logits["text_reasoning_head_logits"]
        video_reasoning_head_logits = logits["video_reasoning_head_logits"]
        text_reasoning_head_pred = self._classification_pred_from_logits(
            text_reasoning_head_logits,
            threshold=self.routing_text_reasoning_head_threshold,
        )
        video_reasoning_head_pred = self._classification_pred_from_logits(
            video_reasoning_head_logits,
            threshold=self.routing_video_reasoning_head_threshold,
        )
        payload = {
            "text_reasoning_head_pred": text_reasoning_head_pred,
            "video_reasoning_head_pred": video_reasoning_head_pred,
        }
        if self.routing_return_logits:
            if text_reasoning_head_logits.shape[-1] == 1:
                text_reasoning_head_prob = torch.sigmoid(text_reasoning_head_logits.squeeze(-1).float())
            else:
                text_reasoning_head_prob = torch.softmax(text_reasoning_head_logits.float(), dim=-1)[:, 1]
            if video_reasoning_head_logits.shape[-1] == 1:
                video_reasoning_head_prob = torch.sigmoid(video_reasoning_head_logits.squeeze(-1).float())
            else:
                video_reasoning_head_prob = torch.softmax(video_reasoning_head_logits.float(), dim=-1)[:, 1]
            payload.update(
                {
                    "text_reasoning_head_logits": text_reasoning_head_logits,
                    "video_reasoning_head_logits": video_reasoning_head_logits,
                    "text_reasoning_head_prob": text_reasoning_head_prob,
                    "video_reasoning_head_prob": video_reasoning_head_prob,
                }
            )
        return payload

    def _select_routed_inference_mode(self, route_payload: dict[str, torch.Tensor]) -> str:
        text_reasoning = int(route_payload["text_reasoning_head_pred"].reshape(-1)[0].detach().item())
        video_reasoning = int(route_payload["video_reasoning_head_pred"].reshape(-1)[0].detach().item())
        route_key = f"{text_reasoning}:{video_reasoning}"
        if route_key in self.routing_mode_map:
            return self.routing_mode_map[route_key]
        # Default routing semantics:
        #   video_reasoning=1 -> jointly infer future video and action
        #   video_reasoning=0 -> reuse the routing prefill KV cache for action-only inference
        if video_reasoning == 1:
            return "joint"
        return "action_only_cached"

    def _compute_routing_logits_from_first_frame(
        self,
        *,
        video: torch.Tensor,
        context: torch.Tensor,
        context_mask: torch.Tensor,
        proprio: Optional[torch.Tensor],
        tiled: bool,
    ) -> dict[str, torch.Tensor]:
        if not self.routing_heads_enabled or self.routing_heads is None:
            raise ValueError("Routing heads are disabled.")
        if video.ndim != 5:
            raise ValueError(f"`video` must be [B,3,T,H,W], got {tuple(video.shape)}")
        if context.ndim != 3 or context_mask.ndim != 2:
            raise ValueError(
                f"`context/context_mask` must be [B,L,D]/[B,L], got {tuple(context.shape)} and {tuple(context_mask.shape)}"
            )
        batch_size = video.shape[0]
        input_image = video[:, :, 0].to(device=self.device, dtype=self.torch_dtype, non_blocking=True)
        first_frame_latents = self._encode_video_latents(input_image.unsqueeze(2), tiled=tiled)
        context = context.to(device=self.device, dtype=self.torch_dtype, non_blocking=True)
        context_mask = context_mask.to(device=self.device, dtype=torch.bool, non_blocking=True)
        if self.proprio_encoder is not None:
            if proprio is None:
                raise ValueError("Routing heads require `sample['proprio']` when `proprio_dim` is enabled.")
            if proprio.ndim == 3:
                proprio = proprio[:, 0, :]
            if proprio.ndim != 2:
                raise ValueError(f"`proprio` must be [B,D] or [B,T,D], got {tuple(proprio.shape)}")
            if proprio.shape[0] != batch_size:
                raise ValueError(f"`proprio` batch mismatch: got {proprio.shape[0]}, expected {batch_size}")
            context, context_mask = self._append_proprio_to_context(
                context=context,
                context_mask=context_mask,
                proprio=proprio.to(device=self.device, dtype=self.torch_dtype, non_blocking=True),
            )
        timestep_video = torch.zeros((batch_size,), dtype=first_frame_latents.dtype, device=self.device)
        video_pre = self.video_expert.pre_dit(
            x=first_frame_latents,
            timestep=timestep_video,
            context=context,
            context_mask=context_mask,
            action=None,
            fuse_vae_embedding_in_latents=bool(getattr(self.video_expert, "fuse_vae_embedding_in_latents", False)),
        )
        video_attention_mask = self.video_expert.build_video_to_video_mask(
            video_seq_len=video_pre["tokens"].shape[1],
            video_tokens_per_frame=int(video_pre["meta"]["tokens_per_frame"]),
            device=video_pre["tokens"].device,
        )
        prefill_payload = self.mot.prefill_video_cache(
            video_tokens=video_pre["tokens"],
            video_freqs=video_pre["freqs"],
            video_t_mod=video_pre["t_mod"],
            video_context_payload={
                "context": video_pre["context"],
                "mask": video_pre["context_mask"],
            },
            video_attention_mask=video_attention_mask,
            return_tokens=True,
        )
        return self.routing_heads(
            prefill_payload["tokens"],
            video_tokens_per_frame=int(video_pre["meta"]["tokens_per_frame"]),
        )

    def _compute_routing_head_loss(
        self,
        sample: dict[str, Any],
        tiled: bool = False,
    ) -> Optional[tuple[torch.Tensor, dict[str, float]]]:
        if not self.routing_heads_enabled or self.routing_heads is None:
            return None
        label_text_reasoning_head = self._find_routing_label(sample, self.routing_text_reasoning_head_label_key)
        label_video_reasoning_head = self._find_routing_label(sample, self.routing_video_reasoning_head_label_key)
        if label_text_reasoning_head is None or label_video_reasoning_head is None:
            if self.routing_head_train_only:
                raise ValueError(
                    "Routing-head-only training requires labels "
                    f"`{self.routing_text_reasoning_head_label_key}` and "
                    f"`{self.routing_video_reasoning_head_label_key}`."
                )
            return None
        if "video" not in sample or "context" not in sample or "context_mask" not in sample:
            raise ValueError("Routing head training requires `video`, `context`, and `context_mask` in samples.")

        logits = self._compute_routing_logits_from_first_frame(
            video=sample["video"],
            context=sample["context"],
            context_mask=sample["context_mask"],
            proprio=sample.get("proprio", None),
            tiled=tiled,
        )
        loss_text_reasoning_head = self._routing_classification_loss(
            logits["text_reasoning_head_logits"],
            label_text_reasoning_head,
        )
        loss_video_reasoning_head = self._routing_classification_loss(
            logits["video_reasoning_head_logits"],
            label_video_reasoning_head,
        )
        total = (
            self.routing_loss_lambda_text_reasoning_head * loss_text_reasoning_head
            + self.routing_loss_lambda_video_reasoning_head * loss_video_reasoning_head
        )
        return total, {
            "loss_text_reasoning_head": float(loss_text_reasoning_head.detach().item()),
            "loss_video_reasoning_head": float(loss_video_reasoning_head.detach().item()),
        }

    def _predict_aux_logits(
        self,
        *,
        input_image: torch.Tensor,
        context: torch.Tensor,
        context_mask: torch.Tensor,
        proprio: Optional[torch.Tensor],
        tiled: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if not self.aux_head_enabled:
            raise ValueError("Aux head is disabled.")
        if self.aux_transformer is None or self.aux_image_proj is None:
            raise RuntimeError("Aux head modules are not initialized.")
        if input_image.ndim == 3:
            input_image = input_image.unsqueeze(0)
        if input_image.ndim != 4 or input_image.shape[1] != 3:
            raise ValueError(
                f"`input_image` for aux head must be [B,3,H,W] or [3,H,W], got {tuple(input_image.shape)}"
            )

        aux_dtype = self.aux_image_proj.weight.dtype
        image_5d = input_image.unsqueeze(2)
        with torch.no_grad():
            first_frame_latents = self._encode_video_latents(
                image_5d.to(device=self.device, dtype=self.torch_dtype),
                tiled=tiled,
            )
        image_feature = first_frame_latents.mean(dim=(2, 3, 4)).to(dtype=aux_dtype)
        expected_dim = int(self.aux_image_proj.in_features)
        if image_feature.shape[1] != expected_dim:
            raise ValueError(
                "Aux image feature dim mismatch: "
                f"got {image_feature.shape[1]}, expected {expected_dim}. "
                "Set `model.aux_head.image_feature_dim` to match encoded first-frame latent channels."
            )
        image_token = self.aux_image_proj(image_feature).unsqueeze(1)

        if context.ndim != 3 or context_mask.ndim != 2:
            raise ValueError(
                f"`context/context_mask` must be [B,L,D]/[B,L], got {tuple(context.shape)} and {tuple(context_mask.shape)}"
            )
        context = context.to(device=self.device, dtype=aux_dtype)
        context_mask = context_mask.to(device=self.device, dtype=torch.bool)

        batch_size = context.shape[0]
        cls_token = self.aux_cls_token.to(device=self.device, dtype=context.dtype).expand(batch_size, -1, -1)
        tokens = [cls_token, context, image_token]
        masks = [
            torch.ones((batch_size, 1), device=context_mask.device, dtype=torch.bool),
            context_mask,
            torch.ones((batch_size, 1), device=context_mask.device, dtype=torch.bool),
        ]

        if proprio is not None and self.aux_proprio_proj is not None:
            if proprio.ndim == 1:
                proprio = proprio.unsqueeze(0)
            if proprio.ndim == 3:
                proprio = proprio[:, 0, :]
            if proprio.ndim != 2:
                raise ValueError(f"`proprio` must be [B,D], [D], or [B,T,D], got {tuple(proprio.shape)}")
            proprio_token = self.aux_proprio_proj(
                proprio.to(device=self.device, dtype=aux_dtype)
            ).unsqueeze(1)
            tokens.append(proprio_token)
            masks.append(torch.ones((batch_size, 1), device=context_mask.device, dtype=torch.bool))

        token_seq = torch.cat(tokens, dim=1)
        token_mask = torch.cat(masks, dim=1)
        encoded = self.aux_transformer(token_seq, src_key_padding_mask=~token_mask)
        cls_out = encoded[:, 0]
        logits_is_fine = self.aux_head_is_fine(cls_out)
        logits_is_subtask_first_frame = self.aux_head_is_subtask_first_frame(cls_out)
        return logits_is_fine, logits_is_subtask_first_frame

    def predict_aux_heads(
        self,
        *,
        input_image: torch.Tensor,
        context: torch.Tensor,
        context_mask: torch.Tensor,
        proprio: Optional[torch.Tensor] = None,
        tiled: bool = False,
    ) -> Optional[dict[str, torch.Tensor]]:
        if not self.aux_head_enabled:
            return None
        logits_is_fine, logits_is_subtask_first_frame = self._predict_aux_logits(
            input_image=input_image,
            context=context,
            context_mask=context_mask,
            proprio=proprio,
            tiled=tiled,
        )
        prob_is_fine = torch.sigmoid(logits_is_fine)
        prob_is_subtask_first_frame = torch.sigmoid(logits_is_subtask_first_frame)
        pred_is_fine = (prob_is_fine >= self.aux_threshold_is_fine).to(dtype=torch.int64)
        pred_is_subtask_first_frame = (
            prob_is_subtask_first_frame >= self.aux_threshold_is_subtask_first_frame
        ).to(dtype=torch.int64)
        return {
            "logits_is_fine": logits_is_fine,
            "logits_is_subtask_first_frame": logits_is_subtask_first_frame,
            "is_fine_prob": prob_is_fine,
            "is_subtask_first_frame_prob": prob_is_subtask_first_frame,
            "is_fine_pred": pred_is_fine,
            "is_subtask_first_frame_pred": pred_is_subtask_first_frame,
        }

    def _compute_aux_head_loss(
        self,
        sample: dict[str, Any],
        tiled: bool = False,
    ) -> Optional[tuple[torch.Tensor, dict[str, float]]]:
        if not self.aux_head_enabled:
            return None

        label_is_fine = self._find_aux_label(
            sample,
            candidates=("annotation.is_fine", "is_fine"),
        )
        label_is_subtask_first_frame = self._find_aux_label(
            sample,
            candidates=("annotation.is_subtask_first_frame", "is_subtask_first_frame"),
        )
        if label_is_fine is None or label_is_subtask_first_frame is None:
            if self.aux_head_train_only:
                raise ValueError(
                    "Aux-head-only training requires labels `annotation.is_fine` and "
                    "`annotation.is_subtask_first_frame` in every sample."
                )
            return None

        if "video" not in sample or "context" not in sample or "context_mask" not in sample:
            raise ValueError("Aux head training requires `video`, `context`, and `context_mask` in samples.")
        video = sample["video"]
        if video.ndim != 5:
            raise ValueError(f"`sample['video']` must be [B,3,T,H,W], got {tuple(video.shape)}")
        input_image = video[:, :, 0]
        context = sample["context"]
        context_mask = sample["context_mask"]
        proprio = sample.get("proprio", None)

        aux_pred = self.predict_aux_heads(
            input_image=input_image,
            context=context,
            context_mask=context_mask,
            proprio=proprio,
            tiled=tiled,
        )
        logits_is_fine = aux_pred["logits_is_fine"]
        logits_is_subtask_first_frame = aux_pred["logits_is_subtask_first_frame"]

        target_is_fine = label_is_fine.to(device=logits_is_fine.device, dtype=logits_is_fine.dtype).reshape(-1, 1)
        target_is_subtask_first_frame = label_is_subtask_first_frame.to(
            device=logits_is_subtask_first_frame.device,
            dtype=logits_is_subtask_first_frame.dtype,
        ).reshape(-1, 1)
        pos_weight_is_fine = self._pos_weight_tensor(
            self.aux_pos_weight_is_fine,
            device=logits_is_fine.device,
            dtype=logits_is_fine.dtype,
        )
        pos_weight_is_subtask_first_frame = self._pos_weight_tensor(
            self.aux_pos_weight_is_subtask_first_frame,
            device=logits_is_subtask_first_frame.device,
            dtype=logits_is_subtask_first_frame.dtype,
        )
        loss_is_fine = F.binary_cross_entropy_with_logits(
            logits_is_fine,
            target_is_fine,
            pos_weight=pos_weight_is_fine,
        )
        loss_is_subtask_first_frame = F.binary_cross_entropy_with_logits(
            logits_is_subtask_first_frame,
            target_is_subtask_first_frame,
            pos_weight=pos_weight_is_subtask_first_frame,
        )
        total_aux_loss = (
            self.aux_loss_lambda_is_fine * loss_is_fine
            + self.aux_loss_lambda_is_subtask_first_frame * loss_is_subtask_first_frame
        )
        return total_aux_loss, {
            "loss_aux_is_fine": float(loss_is_fine.detach().item()),
            "loss_aux_is_subtask_first_frame": float(loss_is_subtask_first_frame.detach().item()),
        }

    def to(self, *args, **kwargs):
        super().to(*args, **kwargs)
        self.mot.to(*args, **kwargs)
        if self.text_encoder is not None:
            self.text_encoder.to(*args, **kwargs)
        self.vae.to(*args, **kwargs)
        return self

    @staticmethod
    def _check_resize_height_width(height, width, num_frames):
        if height % 16 != 0:
            height = (height + 15) // 16 * 16
        if width % 16 != 0:
            width = (width + 15) // 16 * 16
        if num_frames % 4 != 1:
            num_frames = (num_frames + 3) // 4 * 4 + 1
        return height, width, num_frames

    @torch.no_grad()
    def encode_prompt(self, prompt: Union[str, Sequence[str]]):
        if self.text_encoder is None or self.tokenizer is None:
            raise ValueError(
                "Prompt encoding requires loaded text encoder/tokenizer. "
                "Set `load_text_encoder=true` or provide precomputed `context/context_mask`."
            )
        ids, mask = self.tokenizer(prompt, return_mask=True, add_special_tokens=True)
        ids = ids.to(self.device)
        mask = mask.to(self.device, dtype=torch.bool)
        prompt_emb = self.text_encoder(ids, mask)
        # FIXME: original implementation's zero padding is visible in cross-attn.
        seq_lens = mask.gt(0).sum(dim=1).long()
        for i, v in enumerate(seq_lens):
            prompt_emb[i, v:] = 0
        mask = torch.ones_like(mask)
        return prompt_emb.to(device=self.device), mask

    def _append_proprio_to_context(
        self,
        context: torch.Tensor,
        context_mask: torch.Tensor,
        proprio: Optional[torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.proprio_encoder is None or proprio is None:
            return context, context_mask
        if proprio.ndim != 2:
            raise ValueError(f"`proprio` must be 2D [B, D], got shape {tuple(proprio.shape)}")
        if self.proprio_dim is None or proprio.shape[1] != self.proprio_dim:
            raise ValueError(
                f"`proprio` last dim must be {self.proprio_dim}, got {proprio.shape[1]}"
            )
        proprio_token = self.proprio_encoder(
            proprio.to(device=self.device, dtype=context.dtype).unsqueeze(1)
        ).to(dtype=context.dtype) # [B, 1, D]
        proprio_mask = torch.ones((context_mask.shape[0], 1), dtype=torch.bool, device=context_mask.device)
        return (
            torch.cat([context, proprio_token], dim=1),
            torch.cat([context_mask, proprio_mask], dim=1),
        )

    @torch.no_grad()
    def _encode_video_latents(self, video_tensor, tiled=False, tile_size=(30, 52), tile_stride=(15, 26)):
        z = self.vae.encode(
            video_tensor,
            device=self.device,
            tiled=tiled,
            tile_size=tile_size,
            tile_stride=tile_stride,
        )
        return z

    @torch.no_grad()
    def _encode_input_image_latents_tensor(self, input_image: torch.Tensor, tiled=False, tile_size=(30, 52), tile_stride=(15, 26)):
        if input_image.ndim == 3:
            input_image = input_image.unsqueeze(0)
        if input_image.ndim != 4 or input_image.shape[0] != 1 or input_image.shape[1] != 3:
            raise ValueError(
                f"`input_image` must have shape [1,3,H,W] or [3,H,W], got {tuple(input_image.shape)}"
            )
        image = input_image.to(device=self.device)[0].unsqueeze(1)
        z = self.vae.encode([image], device=self.device, tiled=tiled, tile_size=tile_size, tile_stride=tile_stride)
        if isinstance(z, list):
            z = z[0].unsqueeze(0)
        return z

    def _decode_latents(self, latents, tiled=False, tile_size=(30, 52), tile_stride=(15, 26)):
        video_tensor = self.vae.decode(latents, device=self.device, tiled=tiled, tile_size=tile_size, tile_stride=tile_stride)
        video_tensor = video_tensor.squeeze(0).detach().float().clamp(-1, 1)
        video_tensor = ((video_tensor + 1.0) * 127.5).to(torch.uint8).cpu()
        frames = []
        for t in range(video_tensor.shape[1]):
            frame = video_tensor[:, t].permute(1, 2, 0).numpy()
            frames.append(Image.fromarray(frame))
        return frames

    def build_inputs(self, sample, tiled: bool = False):
        video = sample["video"]
        if "context" not in sample or "context_mask" not in sample:
            raise ValueError(
                "FastWAM training requires `sample['context']` and `sample['context_mask']`."
            )
        context = sample["context"]
        context_mask = sample["context_mask"]
        proprio = sample.get("proprio", None)
        if video.ndim != 5:
            raise ValueError(f"`sample['video']` must be 5D [B, 3, T, H, W], got shape {tuple(video.shape)}")
        if video.shape[1] != 3:
            raise ValueError(f"`sample['video']` channel dimension must be 3, got shape {tuple(video.shape)}")

        batch_size, _, num_frames, height, width = video.shape
        if height % 16 != 0 or width % 16 != 0:
            raise ValueError(
                f"Video spatial dims must be multiples of 16, got H={height}, W={width}"
            )
        if num_frames % 4 != 1:
            raise ValueError(f"Video T must satisfy T % 4 == 1, got T={num_frames}")
        if num_frames <= 1:
            raise ValueError(f"Video T must be > 1 for action-conditioned training, got T={num_frames}")

        if "action" not in sample:
            raise ValueError("`sample['action']` is required for FastWAM training.")

        action = sample["action"]
        if action.ndim != 3:
            raise ValueError(f"`sample['action']` must be 3D [B, T, a_dim], got shape {tuple(action.shape)}")
        action_horizon = int(action.shape[1])
        if action_horizon % (num_frames - 1) != 0:
            raise ValueError(
                f"`sample['action']` temporal dimension must be divisible by video transitions ({num_frames - 1}), got {action_horizon}"
            )

        action_is_pad = sample.get("action_is_pad", None)
        if action_is_pad is not None:
            if action_is_pad.ndim != 2:
                raise ValueError(
                    f"`sample['action_is_pad']` must be 2D [B, T], got shape {tuple(action_is_pad.shape)}"
                )
            if action_is_pad.shape[0] != batch_size or action_is_pad.shape[1] != action_horizon:
                raise ValueError(
                    "`sample['action_is_pad']` shape mismatch: "
                    f"got {tuple(action_is_pad.shape)} vs expected ({batch_size}, {action_horizon})"
                )

        image_is_pad = sample.get("image_is_pad", None)
        if image_is_pad is not None:
            if image_is_pad.ndim != 2:
                raise ValueError(
                    f"`sample['image_is_pad']` must be 2D [B, T], got shape {tuple(image_is_pad.shape)}"
                )
            if image_is_pad.shape[0] != batch_size or image_is_pad.shape[1] != num_frames:
                raise ValueError(
                    "`sample['image_is_pad']` shape mismatch: "
                    f"got {tuple(image_is_pad.shape)} vs expected ({batch_size}, {num_frames})"
                )
        
        input_video = video.to(device=self.device, dtype=self.torch_dtype, non_blocking=True)
        input_latents = self._encode_video_latents(input_video, tiled=tiled)

        first_frame_latents = None
        fuse_flag = False
        if getattr(self.video_expert, "fuse_vae_embedding_in_latents", False):
            first_frame_latents = input_latents[:, :, 0:1]
            fuse_flag = True

        if context.ndim != 3 or context_mask.ndim != 2:
            raise ValueError(
                f"`context/context_mask` must be [B,L,D]/[B,L], got {tuple(context.shape)} and {tuple(context_mask.shape)}"
            )
        context = context.to(device=self.device, dtype=self.torch_dtype, non_blocking=True)
        context_mask = context_mask.to(device=self.device, dtype=torch.bool, non_blocking=True)
        if self.proprio_encoder is not None:
            if proprio is None:
                raise ValueError("`sample['proprio']` is required when `proprio_dim` is enabled.")
            if proprio.ndim != 3:
                raise ValueError(f"`sample['proprio']` must be 3D [B, T, d], got shape {tuple(proprio.shape)}")
            if proprio.shape[2] != self.proprio_dim:
                raise ValueError(
                    f"`sample['proprio']` last dim must be {self.proprio_dim}, got {proprio.shape[2]}"
                )
            proprio = proprio[:, 0, :] # [B, D]
            context, context_mask = self._append_proprio_to_context(
                context=context,
                context_mask=context_mask,
                proprio=proprio.to(device=self.device, dtype=self.torch_dtype),
            )
        action = action.to(device=self.device, dtype=self.torch_dtype, non_blocking=True)

        if action_is_pad is not None:
            action_is_pad = action_is_pad.to(device=self.device, dtype=torch.bool, non_blocking=True)
        if image_is_pad is not None:
            image_is_pad = image_is_pad.to(device=self.device, dtype=torch.bool, non_blocking=True)

        return {
            "context": context,
            "context_mask": context_mask,
            "input_latents": input_latents,
            "first_frame_latents": first_frame_latents,
            "fuse_vae_embedding_in_latents": fuse_flag,
            "action": action,
            "action_is_pad": action_is_pad,
            "image_is_pad": image_is_pad,
        }

    @torch.no_grad()
    def _build_mot_attention_mask(
        self,
        video_seq_len: int,
        action_seq_len: int,
        video_tokens_per_frame: int,
        device: torch.device,
    ) -> torch.Tensor:
        total_seq_len = video_seq_len + action_seq_len
        mask = torch.zeros((total_seq_len, total_seq_len), dtype=torch.bool, device=device)

        # video -> video
        mask[:video_seq_len, :video_seq_len] = self.video_expert.build_video_to_video_mask(
            video_seq_len=video_seq_len,
            video_tokens_per_frame=video_tokens_per_frame,
            device=device,
        )
        # action -> action
        mask[video_seq_len:, video_seq_len:] = True
        # action -> first-frame video only
        first_frame_tokens = min(video_tokens_per_frame, video_seq_len)
        mask[video_seq_len:, :first_frame_tokens] = True
        return mask

    def _compute_video_loss_per_sample(
        self,
        pred_video: torch.Tensor,
        target_video: torch.Tensor,
        image_is_pad: Optional[torch.Tensor],
        include_initial_video_step: bool,
    ) -> torch.Tensor:
        video_loss_token = F.mse_loss(pred_video.float(), target_video.float(), reduction="none").mean(dim=(1, 3, 4))
        if image_is_pad is None:
            return video_loss_token.mean(dim=1)

        temporal_factor = int(self.vae.temporal_downsample_factor)
        if temporal_factor <= 0:
            raise ValueError(f"`vae.temporal_downsample_factor` must be positive, got {temporal_factor}.")
        if image_is_pad.shape[1] < 1:
            raise ValueError("`image_is_pad` must contain at least one frame.")
        if (image_is_pad.shape[1] - 1) % temporal_factor != 0:
            raise ValueError(
                "Cannot align `image_is_pad` with video latent steps: "
                f"num_frames={image_is_pad.shape[1]}, temporal_downsample_factor={temporal_factor}."
            )

        tail_is_pad = image_is_pad[:, 1:]
        latent_tail_is_pad = tail_is_pad.view(image_is_pad.shape[0], -1, temporal_factor).all(dim=2)
        if include_initial_video_step:
            video_is_pad = torch.cat([image_is_pad[:, :1], latent_tail_is_pad], dim=1)
        else:
            video_is_pad = latent_tail_is_pad

        if video_is_pad.shape[1] != video_loss_token.shape[1]:
            raise ValueError(
                "Video-loss mask shape mismatch: "
                f"mask steps={video_is_pad.shape[1]}, loss steps={video_loss_token.shape[1]}."
            )

        valid = (~video_is_pad).to(device=video_loss_token.device, dtype=video_loss_token.dtype)
        valid_sum = valid.sum(dim=1).clamp(min=1.0)
        return (video_loss_token * valid).sum(dim=1) / valid_sum

    def training_loss(self, sample, tiled: bool = False):
        if self.routing_heads_enabled and self.routing_head_train_only:
            routing_loss_payload = self._compute_routing_head_loss(sample=sample, tiled=tiled)
            if routing_loss_payload is None:
                raise ValueError("Routing-head-only training requires valid routing labels in every sample.")
            routing_loss, routing_loss_dict = routing_loss_payload
            return routing_loss, routing_loss_dict

        if self.aux_head_enabled and self.aux_head_train_only:
            aux_loss_payload = self._compute_aux_head_loss(sample=sample, tiled=tiled)
            if aux_loss_payload is None:
                raise ValueError("Aux-head-only training requires valid aux labels in every sample.")
            aux_loss, aux_loss_dict = aux_loss_payload
            return aux_loss, aux_loss_dict

        inputs = self.build_inputs(sample, tiled=tiled)
        input_latents = inputs["input_latents"]
        batch_size = input_latents.shape[0]
        context = inputs["context"]
        context_mask = inputs["context_mask"]
        action = inputs["action"]
        action_is_pad = inputs["action_is_pad"]
        image_is_pad = inputs["image_is_pad"]

        noise_video = torch.randn_like(input_latents)
        timestep_video = self.train_video_scheduler.sample_training_t(
            batch_size=batch_size,
            device=self.device,
            dtype=input_latents.dtype,
        )
        latents = self.train_video_scheduler.add_noise(input_latents, noise_video, timestep_video)
        target_video = self.train_video_scheduler.training_target(input_latents, noise_video, timestep_video)

        if inputs["first_frame_latents"] is not None:
            latents[:, :, 0:1] = inputs["first_frame_latents"]

        noise_action = torch.randn_like(action)
        timestep_action = self.train_action_scheduler.sample_training_t(
            batch_size=batch_size,
            device=self.device,
            dtype=action.dtype,
        )
        noisy_action = self.train_action_scheduler.add_noise(action, noise_action, timestep_action)
        target_action = self.train_action_scheduler.training_target(action, noise_action, timestep_action)

        video_pre = self.video_expert.pre_dit(
            x=latents,
            timestep=timestep_video,
            context=context,
            context_mask=context_mask,
            action=action,
            fuse_vae_embedding_in_latents=inputs["fuse_vae_embedding_in_latents"],
        )

        action_pre = self.action_expert.pre_dit(
            action_tokens=noisy_action,
            timestep=timestep_action,
            context=context,
            context_mask=context_mask,
        )

        video_tokens = video_pre["tokens"]
        action_tokens = action_pre["tokens"]

        attention_mask = self._build_mot_attention_mask(
            video_seq_len=video_tokens.shape[1],
            action_seq_len=action_tokens.shape[1],
            video_tokens_per_frame=int(video_pre["meta"]["tokens_per_frame"]),
            device=video_tokens.device,
        )
        tokens_out = self.mot(
            embeds_all={
                "video": video_tokens,
                "action": action_tokens,
            },
            attention_mask=attention_mask,
            freqs_all={
                "video": video_pre["freqs"],
                "action": action_pre["freqs"],
            },
            context_all={
                "video": {
                    "context": video_pre["context"],
                    "mask": video_pre["context_mask"],
                },
                "action": {
                    "context": action_pre["context"],
                    "mask": action_pre["context_mask"],
                },
            },
            t_mod_all={
                "video": video_pre["t_mod"],
                "action": action_pre["t_mod"],
            },
        )

        pred_video = self.video_expert.post_dit(tokens_out["video"], video_pre)

        pred_action = self.action_expert.post_dit(tokens_out["action"], action_pre)

        include_initial_video_step = inputs["first_frame_latents"] is None
        if inputs["first_frame_latents"] is not None:
            pred_video = pred_video[:, :, 1:]
            target_video = target_video[:, :, 1:]

        loss_video_per_sample = self._compute_video_loss_per_sample(
            pred_video=pred_video,
            target_video=target_video,
            image_is_pad=image_is_pad,
            include_initial_video_step=include_initial_video_step,
        )
        video_weight = self.train_video_scheduler.training_weight(timestep_video).to(
            loss_video_per_sample.device, dtype=loss_video_per_sample.dtype
        )
        loss_video = (loss_video_per_sample * video_weight).mean()

        action_loss_token = F.mse_loss(pred_action.float(), target_action.float(), reduction="none").mean(dim=2) # [B, T]
        if action_is_pad is not None:
            valid = (~action_is_pad).to(device=action_loss_token.device, dtype=action_loss_token.dtype)
            valid_sum = valid.sum(dim=1).clamp(min=1.0)
            action_loss_per_sample = (action_loss_token * valid).sum(dim=1) / valid_sum
        else:
            action_loss_per_sample = action_loss_token.mean(dim=1)

        action_weight = self.train_action_scheduler.training_weight(timestep_action).to(
            action_loss_per_sample.device, dtype=action_loss_per_sample.dtype
        )
        loss_action = (action_loss_per_sample * action_weight).mean()

        loss_total = self.loss_lambda_video * loss_video + self.loss_lambda_action * loss_action
        loss_dict = {
            "loss_video": self.loss_lambda_video * float(loss_video.detach().item()),
            "loss_action": self.loss_lambda_action * float(loss_action.detach().item()),
        }
        aux_loss_payload = self._compute_aux_head_loss(sample=sample, tiled=tiled)
        if aux_loss_payload is not None:
            aux_loss, aux_loss_dict = aux_loss_payload
            loss_total = loss_total + aux_loss
            loss_dict.update(aux_loss_dict)
        routing_loss_payload = self._compute_routing_head_loss(sample=sample, tiled=tiled)
        if routing_loss_payload is not None:
            routing_loss, routing_loss_dict = routing_loss_payload
            loss_total = loss_total + routing_loss
            loss_dict.update(routing_loss_dict)
        return loss_total, loss_dict

    @torch.no_grad()
    def _predict_joint_noise(
        self,
        latents_video: torch.Tensor,
        latents_action: torch.Tensor,
        timestep_video: torch.Tensor,
        timestep_action: torch.Tensor,
        context: torch.Tensor,
        context_mask: torch.Tensor,
        fuse_vae_embedding_in_latents: bool,
        gt_action: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        video_pre = self.video_expert.pre_dit(
            x=latents_video,
            timestep=timestep_video,
            context=context,
            context_mask=context_mask,
            action=gt_action,
            fuse_vae_embedding_in_latents=fuse_vae_embedding_in_latents,
        )
        action_pre = self.action_expert.pre_dit(
            action_tokens=latents_action,
            timestep=timestep_action,
            context=context,
            context_mask=context_mask,
        )

        attention_mask = self._build_mot_attention_mask(
            video_seq_len=video_pre["tokens"].shape[1],
            action_seq_len=action_pre["tokens"].shape[1],
            video_tokens_per_frame=int(video_pre["meta"]["tokens_per_frame"]),
            device=video_pre["tokens"].device,
        )

        tokens_out = self.mot(
            embeds_all={
                "video": video_pre["tokens"],
                "action": action_pre["tokens"],
            },
            attention_mask=attention_mask,
            freqs_all={
                "video": video_pre["freqs"],
                "action": action_pre["freqs"],
            },
            context_all={
                "video": {
                    "context": video_pre["context"],
                    "mask": video_pre["context_mask"],
                },
                "action": {
                    "context": action_pre["context"],
                    "mask": action_pre["context_mask"],
                },
            },
            t_mod_all={
                "video": video_pre["t_mod"],
                "action": action_pre["t_mod"],
            },
        )

        pred_video = self.video_expert.post_dit(tokens_out["video"], video_pre)
        pred_action = self.action_expert.post_dit(tokens_out["action"], action_pre)
        return pred_video, pred_action

    @torch.no_grad()
    def _predict_action_noise(
        self,
        first_frame_latents: torch.Tensor,
        latents_action: torch.Tensor,
        timestep_action: torch.Tensor,
        context: torch.Tensor,
        context_mask: torch.Tensor,
        fuse_vae_embedding_in_latents: bool,
    ) -> torch.Tensor:
        timestep_video = torch.zeros_like(timestep_action, dtype=first_frame_latents.dtype, device=self.device)
        video_pre = self.video_expert.pre_dit(
            x=first_frame_latents,
            timestep=timestep_video,
            context=context,
            context_mask=context_mask,
            action=None,
            fuse_vae_embedding_in_latents=fuse_vae_embedding_in_latents,
        )
        action_pre = self.action_expert.pre_dit(
            action_tokens=latents_action,
            timestep=timestep_action,
            context=context,
            context_mask=context_mask,
        )

        attention_mask = self._build_mot_attention_mask(
            video_seq_len=video_pre["tokens"].shape[1],
            action_seq_len=action_pre["tokens"].shape[1],
            video_tokens_per_frame=int(video_pre["meta"]["tokens_per_frame"]),
            device=video_pre["tokens"].device,
        )
        tokens_out = self.mot(
            embeds_all={
                "video": video_pre["tokens"],
                "action": action_pre["tokens"],
            },
            attention_mask=attention_mask,
            freqs_all={
                "video": video_pre["freqs"],
                "action": action_pre["freqs"],
            },
            context_all={
                "video": {
                    "context": video_pre["context"],
                    "mask": video_pre["context_mask"],
                },
                "action": {
                    "context": action_pre["context"],
                    "mask": action_pre["context_mask"],
                },
            },
            t_mod_all={
                "video": video_pre["t_mod"],
                "action": action_pre["t_mod"],
            },
        )
        pred_action = self.action_expert.post_dit(tokens_out["action"], action_pre)
        return pred_action

    @torch.no_grad()
    def _predict_action_noise_with_cache(
        self,
        latents_action: torch.Tensor,
        timestep_action: torch.Tensor,
        context: torch.Tensor,
        context_mask: torch.Tensor,
        video_kv_cache: list[dict[str, torch.Tensor]],
        attention_mask: torch.Tensor,
        video_seq_len: int,
    ) -> torch.Tensor:
        action_pre = self.action_expert.pre_dit(
            action_tokens=latents_action,
            timestep=timestep_action,
            context=context,
            context_mask=context_mask,
        )
        action_tokens = self.mot.forward_action_with_video_cache(
            action_tokens=action_pre["tokens"],
            action_freqs=action_pre["freqs"],
            action_t_mod=action_pre["t_mod"],
            action_context_payload={
                "context": action_pre["context"],
                "mask": action_pre["context_mask"],
            },
            video_kv_cache=video_kv_cache,
            attention_mask=attention_mask,
            video_seq_len=video_seq_len,
        )
        return self.action_expert.post_dit(action_tokens, action_pre)

    @torch.no_grad()
    def infer_joint(
        self,
        prompt: Optional[str],
        input_image: torch.Tensor,
        num_video_frames: int,
        action_horizon: int,
        action: Optional[torch.Tensor] = None, # NOTE: this is gt action for conditioning videos, not for action expert
        proprio: Optional[torch.Tensor] = None,
        context: Optional[torch.Tensor] = None,
        context_mask: Optional[torch.Tensor] = None,
        negative_prompt: Optional[str] = None,
        text_cfg_scale: float = 1.0,
        num_inference_steps: int = 20,
        sigma_shift: Optional[float] = None,
        seed: Optional[int] = None,
        rand_device: str = "cpu",
        tiled: bool = False,
        test_action_with_infer_action: bool = True,
    ) -> dict[str, Any]:
        self.eval()
        if test_action_with_infer_action:
            if seed is None:
                raise ValueError("`test_action_with_infer_action=True` requires non-null `seed`.")
            action_only_out = self.infer_action(
                prompt=prompt,
                input_image=input_image.clone(),
                action_horizon=action_horizon,
                context=context.clone() if context is not None else None,
                context_mask=context_mask.clone() if context_mask is not None else None,
                num_inference_steps=num_inference_steps,
                sigma_shift=sigma_shift,
                seed=seed,
                rand_device=rand_device,
                tiled=tiled,
                proprio=proprio.clone() if proprio is not None else None,
                use_routing=False,
            )["action"]
        
        if input_image.ndim == 3:
            input_image = input_image.unsqueeze(0)
        if input_image.ndim != 4 or input_image.shape[0] != 1 or input_image.shape[1] != 3:
            raise ValueError(
                f"`input_image` must have shape [1,3,H,W] or [3,H,W], got {tuple(input_image.shape)}"
            )
        _, _, height, width = input_image.shape
        checked_h, checked_w, checked_t = self._check_resize_height_width(height, width, num_video_frames)
        if (checked_h, checked_w) != (height, width):
            raise ValueError(
                f"`input_image` must be resized before infer, expected multiples of 16 but got HxW=({height},{width})"
            )
        if checked_t != num_video_frames:
            raise ValueError(
                f"`num_video_frames` must satisfy T % 4 == 1, got {num_video_frames}"
            )
        if action is not None:
            if action.ndim == 2:
                action = action.unsqueeze(0)
            if action.ndim != 3 or action.shape[0] != 1 or action.shape[1] != action_horizon:
                # NOTE: This enforces action condition to have the same shape as action horizon to predict, which may be unnecessary
                raise ValueError(
                    f"`action` must have shape [1, T, a_dim] or [T, a_dim], got {tuple(action.shape)} with action_horizon={action_horizon}"
                )
            action = action.to(device=self.device, dtype=self.torch_dtype)
        if proprio is not None:
            if self.proprio_dim is None:
                raise ValueError("`proprio` was provided but `proprio_dim=None` so `proprio_encoder` is disabled.")
            if proprio.ndim == 1:
                proprio = proprio.unsqueeze(0)
            elif proprio.ndim == 2 and proprio.shape[0] == 1:
                pass
            else:
                raise ValueError(f"`proprio` must be [D] or [1,D], got shape {tuple(proprio.shape)}")
            if proprio.shape[1] != self.proprio_dim:
                raise ValueError(f"`proprio` last dim must be {self.proprio_dim}, got {proprio.shape[1]}")
            proprio = proprio.to(device=self.device, dtype=self.torch_dtype)

        latent_t = (num_video_frames - 1) // self.vae.temporal_downsample_factor + 1
        latent_h = height // self.vae.upsampling_factor
        latent_w = width // self.vae.upsampling_factor

        video_generator = None if seed is None else torch.Generator(device=rand_device).manual_seed(seed)
        action_generator = None if seed is None else torch.Generator(device=rand_device).manual_seed(seed)
        latents_video = torch.randn(
            (1, self.vae.model.z_dim, latent_t, latent_h, latent_w),
            generator=video_generator,
            device=rand_device,
            dtype=torch.float32,
        ).to(device=self.device, dtype=self.torch_dtype)
        latents_action = torch.randn(
            (1, action_horizon, self.action_expert.action_dim),
            generator=action_generator,
            device=rand_device,
            dtype=torch.float32,
        ).to(device=self.device, dtype=self.torch_dtype)

        input_image = input_image.to(device=self.device, dtype=self.torch_dtype)
        first_frame_latents = self._encode_input_image_latents_tensor(input_image=input_image, tiled=tiled)
        latents_video[:, :, 0:1] = first_frame_latents.clone()
        fuse_flag = bool(getattr(self.video_expert, "fuse_vae_embedding_in_latents", False))

        use_prompt = prompt is not None
        use_context = context is not None or context_mask is not None
        if use_prompt and use_context:
            raise ValueError("`prompt` and `context/context_mask` are mutually exclusive.")
        if not use_prompt and not use_context:
            raise ValueError("Either `prompt` or both `context/context_mask` must be provided.")

        if use_prompt:
            context, context_mask = self.encode_prompt(prompt)
        else:
            if context is None or context_mask is None:
                raise ValueError("`context` and `context_mask` must be both provided together.")
            if context.ndim == 2:
                context = context.unsqueeze(0)
            if context_mask.ndim == 1:
                context_mask = context_mask.unsqueeze(0)
            if context.ndim != 3 or context_mask.ndim != 2:
                raise ValueError(
                    f"`context/context_mask` must be [B,L,D]/[B,L], got {tuple(context.shape)} and {tuple(context_mask.shape)}"
                )
            context = context.to(device=self.device, dtype=self.torch_dtype, non_blocking=True)
            context_mask = context_mask.to(device=self.device, dtype=torch.bool, non_blocking=True)
        if proprio is not None:
            context, context_mask = self._append_proprio_to_context(
                context=context,
                context_mask=context_mask,
                proprio=proprio,
            )
        aux_pred = self.predict_aux_heads(
            input_image=input_image,
            context=context,
            context_mask=context_mask,
            proprio=proprio,
            tiled=tiled,
        )

        infer_timesteps_video, infer_deltas_video = self.infer_video_scheduler.build_inference_schedule(
            num_inference_steps=num_inference_steps,
            device=self.device,
            dtype=latents_video.dtype,
            shift_override=sigma_shift,
        )
        infer_timesteps_action, infer_deltas_action = self.infer_action_scheduler.build_inference_schedule(
            num_inference_steps=num_inference_steps,
            device=self.device,
            dtype=latents_action.dtype,
            shift_override=sigma_shift,
        )
        for step_t_video, step_delta_video, step_t_action, step_delta_action in zip(
            infer_timesteps_video,
            infer_deltas_video,
            infer_timesteps_action,
            infer_deltas_action,
        ):
            timestep_video = step_t_video.unsqueeze(0).to(dtype=latents_video.dtype, device=self.device)
            timestep_action = step_t_action.unsqueeze(0).to(dtype=latents_action.dtype, device=self.device)

            pred_video_posi, pred_action_posi = self._predict_joint_noise(
                latents_video=latents_video,
                latents_action=latents_action,
                timestep_video=timestep_video,
                timestep_action=timestep_action,
                context=context,
                context_mask=context_mask,
                fuse_vae_embedding_in_latents=fuse_flag,
                gt_action=action,
            )
            pred_video = pred_video_posi
            pred_action = pred_action_posi

            latents_video = self.infer_video_scheduler.step(pred_video, step_delta_video, latents_video)
            latents_action = self.infer_action_scheduler.step(pred_action, step_delta_action, latents_action)
            latents_video[:, :, 0:1] = first_frame_latents.clone()

        action_out = latents_action[0].detach().to(device="cpu", dtype=torch.float32)
        if test_action_with_infer_action:
            if not torch.allclose(action_out, action_only_out, atol=1e-2, rtol=1e-2):
                max_abs_diff = (action_out - action_only_out).abs().max().item()
                logger.warning(
                    f"Action from infer_joint and infer_action differ with max abs diff {max_abs_diff:.6f}. "
                )

        return {
            "video": self._decode_latents(latents_video, tiled=tiled),
            "action": action_out,
            "aux_pred": aux_pred,
        }

    @torch.no_grad()
    def infer_action(
        self,
        prompt: Optional[str],
        input_image: torch.Tensor,
        action_horizon: int,
        proprio: Optional[torch.Tensor] = None,
        context: Optional[torch.Tensor] = None,
        context_mask: Optional[torch.Tensor] = None,
        negative_prompt: Optional[str] = None,
        text_cfg_scale: float = 1.0,
        num_inference_steps: int = 20,
        sigma_shift: Optional[float] = None,
        seed: Optional[int] = None,
        rand_device: str = "cpu",
        tiled: bool = False,
        num_video_frames: Optional[int] = None,
        use_routing: Optional[bool] = None,
    ) -> dict[str, Any]:
        self.eval()
        if str(getattr(self.video_expert, "video_attention_mask_mode", "")) != "first_frame_causal":
            raise ValueError(
                "`infer_action` requires `video_attention_mask_mode='first_frame_causal'`."
            )

        if input_image.ndim == 3:
            input_image = input_image.unsqueeze(0)
        if input_image.ndim != 4 or input_image.shape[0] != 1 or input_image.shape[1] != 3:
            raise ValueError(
                f"`input_image` must have shape [1,3,H,W] or [3,H,W], got {tuple(input_image.shape)}"
            )
        _, _, height, width = input_image.shape
        if height % 16 != 0 or width % 16 != 0:
            raise ValueError(
                f"`input_image` must be resized before infer, expected multiples of 16 but got HxW=({height},{width})"
            )
        if proprio is not None:
            if self.proprio_dim is None:
                raise ValueError("`proprio` was provided but `proprio_dim=None` so `proprio_encoder` is disabled.")
            if proprio.ndim == 1:
                proprio = proprio.unsqueeze(0)
            elif proprio.ndim == 2 and proprio.shape[0] == 1:
                pass
            else:
                raise ValueError(f"`proprio` must be [D] or [1,D], got shape {tuple(proprio.shape)}")
            if proprio.shape[1] != self.proprio_dim:
                raise ValueError(f"`proprio` last dim must be {self.proprio_dim}, got {proprio.shape[1]}")
            proprio = proprio.to(device=self.device, dtype=self.torch_dtype)

        generator = None if seed is None else torch.Generator(device=rand_device).manual_seed(seed)
        latents_action = torch.randn(
            (1, action_horizon, self.action_expert.action_dim),
            generator=generator,
            device=rand_device,
            dtype=torch.float32,
        ).to(device=self.device, dtype=self.torch_dtype)

        input_image = input_image.to(device=self.device, dtype=self.torch_dtype)
        first_frame_latents = self._encode_input_image_latents_tensor(input_image=input_image, tiled=tiled)
        fuse_flag = bool(getattr(self.video_expert, "fuse_vae_embedding_in_latents", False))

        use_prompt = prompt is not None
        use_context = context is not None or context_mask is not None
        if use_prompt and use_context:
            raise ValueError("`prompt` and `context/context_mask` are mutually exclusive.")
        if not use_prompt and not use_context:
            raise ValueError("Either `prompt` or both `context/context_mask` must be provided.")

        if use_prompt:
            context, context_mask = self.encode_prompt(prompt)
        else:
            if context is None or context_mask is None:
                raise ValueError("`context` and `context_mask` must be both provided together.")
            if context.ndim == 2:
                context = context.unsqueeze(0)
            if context_mask.ndim == 1:
                context_mask = context_mask.unsqueeze(0)
            if context.ndim != 3 or context_mask.ndim != 2:
                raise ValueError(
                    f"`context/context_mask` must be [B,L,D]/[B,L], got {tuple(context.shape)} and {tuple(context_mask.shape)}"
                )
            context = context.to(device=self.device, dtype=self.torch_dtype, non_blocking=True)
            context_mask = context_mask.to(device=self.device, dtype=torch.bool, non_blocking=True)
        if proprio is not None:
            context, context_mask = self._append_proprio_to_context(
                context=context,
                context_mask=context_mask,
                proprio=proprio,
            )
        aux_pred = self.predict_aux_heads(
            input_image=input_image,
            context=context,
            context_mask=context_mask,
            proprio=proprio,
            tiled=tiled,
        )

        timestep_video = torch.zeros(
            (first_frame_latents.shape[0],),
            dtype=first_frame_latents.dtype,
            device=self.device,
        )
        video_pre = self.video_expert.pre_dit(
            x=first_frame_latents,
            timestep=timestep_video,
            context=context,
            context_mask=context_mask,
            action=None,
            fuse_vae_embedding_in_latents=fuse_flag,
        )
        video_seq_len = int(video_pre["tokens"].shape[1])
        attention_mask = self._build_mot_attention_mask(
            video_seq_len=video_seq_len,
            action_seq_len=latents_action.shape[1],
            video_tokens_per_frame=int(video_pre["meta"]["tokens_per_frame"]),
            device=video_pre["tokens"].device,
        )
        route_enabled = bool(
            self.routing_heads_enabled
            and (self.routing_use_for_inference if use_routing is None else use_routing)
            and self.routing_heads is not None
        )
        video_prefill = self.mot.prefill_video_cache(
            video_tokens=video_pre["tokens"],
            video_freqs=video_pre["freqs"],
            video_t_mod=video_pre["t_mod"],
            video_context_payload={
                "context": video_pre["context"],
                "mask": video_pre["context_mask"],
            },
            video_attention_mask=attention_mask[:video_seq_len, :video_seq_len],
            return_tokens=route_enabled,
        )
        route_payload = None
        routed_mode = "action_only"
        if route_enabled:
            video_kv_cache = video_prefill["kv_cache"]
            route_logits = self.routing_heads(
                video_prefill["tokens"],
                video_tokens_per_frame=int(video_pre["meta"]["tokens_per_frame"]),
            )
            route_payload = self._routing_logits_to_payload(route_logits)
            routed_mode = self._select_routed_inference_mode(route_payload)
            if routed_mode in {"joint", "infer_joint"}:
                if num_video_frames is None:
                    raise ValueError(
                        "Routing selected joint inference, but `num_video_frames` was not provided to `infer_action`."
                    )
                joint_out = self.infer_joint(
                    prompt=None,
                    input_image=input_image,
                    num_video_frames=int(num_video_frames),
                    action_horizon=action_horizon,
                    action=None,
                    proprio=None,
                    context=context,
                    context_mask=context_mask,
                    negative_prompt=negative_prompt,
                    text_cfg_scale=text_cfg_scale,
                    num_inference_steps=num_inference_steps,
                    sigma_shift=sigma_shift,
                    seed=seed,
                    rand_device=rand_device,
                    tiled=tiled,
                    test_action_with_infer_action=False,
                )
                joint_out["routing"] = route_payload
                joint_out["routed_mode"] = routed_mode
                if aux_pred is not None and "aux_pred" not in joint_out:
                    joint_out["aux_pred"] = aux_pred
                return joint_out
            if routed_mode not in {"action_only", "action_only_cached", "cached_action"}:
                raise ValueError(
                    f"Unsupported routed inference mode for base FastWAM.infer_action: {routed_mode!r}. "
                    "Supported modes are action_only/action_only_cached and joint."
                )
        else:
            video_kv_cache = video_prefill

        infer_timesteps_action, infer_deltas_action = self.infer_action_scheduler.build_inference_schedule(
            num_inference_steps=num_inference_steps,
            device=self.device,
            dtype=latents_action.dtype,
            shift_override=sigma_shift,
        )
        for step_t_action, step_delta_action in zip(infer_timesteps_action, infer_deltas_action):
            timestep_action = step_t_action.unsqueeze(0).to(dtype=latents_action.dtype, device=self.device)

            pred_action_posi = self._predict_action_noise_with_cache(
                latents_action=latents_action,
                timestep_action=timestep_action,
                context=context,
                context_mask=context_mask,
                video_kv_cache=video_kv_cache,
                attention_mask=attention_mask,
                video_seq_len=video_seq_len,
            )
            pred_action = pred_action_posi

            latents_action = self.infer_action_scheduler.step(pred_action, step_delta_action, latents_action)

        out = {
            "action": latents_action[0].detach().to(device="cpu", dtype=torch.float32),
            "aux_pred": aux_pred,
        }
        if route_payload is not None:
            out["routing"] = route_payload
            out["routed_mode"] = routed_mode
        return out

    def infer_action_for_training(
        self,
        prompt: Optional[str],
        input_image: torch.Tensor,
        action_horizon: int,
        proprio: Optional[torch.Tensor] = None,
        context: Optional[torch.Tensor] = None,
        context_mask: Optional[torch.Tensor] = None,
        negative_prompt: Optional[str] = None,
        text_cfg_scale: float = 1.0,
        num_inference_steps: int = 20,
        sigma_shift: Optional[float] = None,
        seed: Optional[int] = None,
        rand_device: str = "cpu",
        tiled: bool = False,
        num_video_frames: Optional[int] = None,
        use_routing: bool = False,
        routing_override: Optional[dict[str, torch.Tensor]] = None,
    ) -> dict[str, Any]:
        del negative_prompt, text_cfg_scale
        if str(getattr(self.video_expert, "video_attention_mask_mode", "")) != "first_frame_causal":
            raise ValueError(
                "`infer_action_for_training` requires "
                "`video_attention_mask_mode='first_frame_causal'`."
            )

        if input_image.ndim == 3:
            input_image = input_image.unsqueeze(0)
        if input_image.ndim != 4 or input_image.shape[0] != 1 or input_image.shape[1] != 3:
            raise ValueError(
                f"`input_image` must have shape [1,3,H,W] or [3,H,W], got {tuple(input_image.shape)}"
            )
        _, _, height, width = input_image.shape
        if height % 16 != 0 or width % 16 != 0:
            raise ValueError(
                "`input_image` must be resized before infer, expected multiples "
                f"of 16 but got HxW=({height},{width})"
            )

        if proprio is not None:
            if self.proprio_dim is None:
                raise ValueError("`proprio` was provided but `proprio_dim=None` so `proprio_encoder` is disabled.")
            if proprio.ndim == 1:
                proprio = proprio.unsqueeze(0)
            elif proprio.ndim == 2 and proprio.shape[0] == 1:
                pass
            else:
                raise ValueError(f"`proprio` must be [D] or [1,D], got shape {tuple(proprio.shape)}")
            if proprio.shape[1] != self.proprio_dim:
                raise ValueError(f"`proprio` last dim must be {self.proprio_dim}, got {proprio.shape[1]}")
            proprio = proprio.to(device=self.device, dtype=self.torch_dtype)

        generator = None if seed is None else torch.Generator(device=rand_device).manual_seed(seed)
        latents_action = torch.randn(
            (1, action_horizon, self.action_expert.action_dim),
            generator=generator,
            device=rand_device,
            dtype=torch.float32,
        ).to(device=self.device, dtype=self.torch_dtype)

        use_prompt = prompt is not None
        use_context = context is not None or context_mask is not None
        if use_prompt and use_context:
            raise ValueError("`prompt` and `context/context_mask` are mutually exclusive.")
        if not use_prompt and not use_context:
            raise ValueError("Either `prompt` or both `context/context_mask` must be provided.")

        if use_prompt:
            context, context_mask = self.encode_prompt(prompt)
        else:
            if context is None or context_mask is None:
                raise ValueError("`context` and `context_mask` must be both provided together.")
            if context.ndim == 2:
                context = context.unsqueeze(0)
            if context_mask.ndim == 1:
                context_mask = context_mask.unsqueeze(0)
            if context.ndim != 3 or context_mask.ndim != 2:
                raise ValueError(
                    f"`context/context_mask` must be [B,L,D]/[B,L], got "
                    f"{tuple(context.shape)} and {tuple(context_mask.shape)}"
                )
            context = context.to(device=self.device, dtype=self.torch_dtype, non_blocking=True)
            context_mask = context_mask.to(device=self.device, dtype=torch.bool, non_blocking=True)

        if proprio is not None:
            context, context_mask = self._append_proprio_to_context(
                context=context,
                context_mask=context_mask,
                proprio=proprio,
            )

        route_enabled = bool(use_routing and self.routing_heads_enabled and self.routing_heads is not None)

        # Keep the expensive frozen video prefill outside autograd while preserving
        # gradients through the action denoising loop below.
        with torch.no_grad():
            input_image = input_image.to(device=self.device, dtype=self.torch_dtype)
            first_frame_latents = self._encode_input_image_latents_tensor(
                input_image=input_image,
                tiled=tiled,
            )
            fuse_flag = bool(getattr(self.video_expert, "fuse_vae_embedding_in_latents", False))
            timestep_video = torch.zeros(
                (first_frame_latents.shape[0],),
                dtype=first_frame_latents.dtype,
                device=self.device,
            )
            video_pre = self.video_expert.pre_dit(
                x=first_frame_latents,
                timestep=timestep_video,
                context=context,
                context_mask=context_mask,
                action=None,
                fuse_vae_embedding_in_latents=fuse_flag,
            )
            video_seq_len = int(video_pre["tokens"].shape[1])
            attention_mask = self._build_mot_attention_mask(
                video_seq_len=video_seq_len,
                action_seq_len=latents_action.shape[1],
                video_tokens_per_frame=int(video_pre["meta"]["tokens_per_frame"]),
                device=video_pre["tokens"].device,
            )
            video_prefill = self.mot.prefill_video_cache(
                video_tokens=video_pre["tokens"],
                video_freqs=video_pre["freqs"],
                video_t_mod=video_pre["t_mod"],
                video_context_payload={
                    "context": video_pre["context"],
                    "mask": video_pre["context_mask"],
                },
                video_attention_mask=attention_mask[:video_seq_len, :video_seq_len],
                return_tokens=route_enabled,
            )

        route_payload = None
        routing_logprob = None
        if route_enabled:
            video_kv_cache = video_prefill["kv_cache"]
            route_logits = self.routing_heads(
                video_prefill["tokens"].detach(),
                video_tokens_per_frame=int(video_pre["meta"]["tokens_per_frame"]),
            )
            route_payload = self._routing_logits_to_payload(route_logits)
            if routing_override is not None:
                route_payload.update(
                    {
                        key: value.reshape(-1).to(device=self.device, dtype=torch.long)
                        for key, value in routing_override.items()
                    }
                )

            text_label = route_payload["text_reasoning_head_pred"].reshape(-1).to(dtype=torch.long)
            video_label = route_payload["video_reasoning_head_pred"].reshape(-1).to(dtype=torch.long)
            text_logits = route_logits["text_reasoning_head_logits"]
            video_logits = route_logits["video_reasoning_head_logits"]
            if text_logits.shape[-1] == 1:
                text_lp = torch.distributions.Bernoulli(logits=text_logits.squeeze(-1).float()).log_prob(
                    text_label.to(dtype=torch.float32)
                )
            else:
                text_lp = torch.distributions.Categorical(logits=text_logits.float()).log_prob(text_label)
            if video_logits.shape[-1] == 1:
                video_lp = torch.distributions.Bernoulli(logits=video_logits.squeeze(-1).float()).log_prob(
                    video_label.to(dtype=torch.float32)
                )
            else:
                video_lp = torch.distributions.Categorical(logits=video_logits.float()).log_prob(video_label)
            routing_logprob = text_lp + video_lp

            routed_mode = self._select_routed_inference_mode(route_payload)
            if routed_mode not in {"action_only", "action_only_cached", "cached_action"}:
                raise ValueError(
                    "`infer_action_for_training` only supports cached action-only routing, "
                    f"got routed mode {routed_mode!r}."
                )
        else:
            video_kv_cache = video_prefill

        infer_timesteps_action, infer_deltas_action = self.infer_action_scheduler.build_inference_schedule(
            num_inference_steps=num_inference_steps,
            device=self.device,
            dtype=latents_action.dtype,
            shift_override=sigma_shift,
        )
        for step_t_action, step_delta_action in zip(infer_timesteps_action, infer_deltas_action):
            timestep_action = step_t_action.unsqueeze(0).to(dtype=latents_action.dtype, device=self.device)
            action_pre = self.action_expert.pre_dit(
                action_tokens=latents_action,
                timestep=timestep_action,
                context=context,
                context_mask=context_mask,
            )
            action_tokens = self.mot.forward_action_with_video_cache(
                action_tokens=action_pre["tokens"],
                action_freqs=action_pre["freqs"],
                action_t_mod=action_pre["t_mod"],
                action_context_payload={
                    "context": action_pre["context"],
                    "mask": action_pre["context_mask"],
                },
                video_kv_cache=video_kv_cache,
                attention_mask=attention_mask,
                video_seq_len=video_seq_len,
            )
            pred_action = self.action_expert.post_dit(action_tokens, action_pre)
            latents_action = self.infer_action_scheduler.step(pred_action, step_delta_action, latents_action)

        out = {"action": latents_action[0]}
        if route_payload is not None:
            route_payload["routing_logprob"] = routing_logprob
            out["routing"] = route_payload
        return out

    @torch.no_grad()
    def infer(
        self,
        prompt: Optional[str],
        input_image: torch.Tensor,
        num_frames: int,
        action: Optional[torch.Tensor] = None,
        action_horizon: Optional[int] = None,
        proprio: Optional[torch.Tensor] = None,
        context: Optional[torch.Tensor] = None,
        context_mask: Optional[torch.Tensor] = None,
        negative_prompt: Optional[str] = None,
        text_cfg_scale: float = 5.0,
        action_cfg_scale: float = 1.0,
        num_inference_steps: int = 20,
        sigma_shift: Optional[float] = None,
        seed: Optional[int] = None,
        rand_device: str = "cpu",
        tiled: bool = False,
    ):
        return self.infer_joint(
            prompt=prompt,
            input_image=input_image,
            num_video_frames=num_frames,
            action_horizon=action_horizon,
            action=action,
            proprio=proprio,
            context=context,
            context_mask=context_mask,
            negative_prompt=negative_prompt,
            text_cfg_scale=text_cfg_scale,
            num_inference_steps=num_inference_steps,
            sigma_shift=sigma_shift,
            seed=seed,
            rand_device=rand_device,
            tiled=tiled,
        )

    def save_checkpoint(self, path, optimizer=None, step=None):
        payload = {
            "mot": self.mot.state_dict(),
            "step": step,
            "torch_dtype": str(self.torch_dtype),
        }
        if self.aux_head_enabled:
            payload["aux_head"] = {
                "transformer": self.aux_transformer.state_dict(),
                "image_proj": self.aux_image_proj.state_dict(),
                "head_is_fine": self.aux_head_is_fine.state_dict(),
                "head_is_subtask_first_frame": self.aux_head_is_subtask_first_frame.state_dict(),
                "cls_token": self.aux_cls_token.detach().cpu(),
            }
            if self.aux_proprio_proj is not None:
                payload["aux_head"]["proprio_proj"] = self.aux_proprio_proj.state_dict()
        if self.routing_heads_enabled and self.routing_heads is not None:
            payload["routing_heads"] = self.routing_heads.state_dict()
        if self.proprio_encoder is not None:
            payload["proprio_encoder"] = self.proprio_encoder.state_dict()
        if optimizer is not None:
            payload["optimizer"] = optimizer.state_dict()
        torch.save(payload, path)

    def load_checkpoint(self, path, optimizer=None):
        payload = torch.load(path, map_location="cpu")
        if "mot" in payload:
            self.mot.load_state_dict(payload["mot"], strict=False)
        elif "dit" in payload:
            logger.warning("Loading legacy `dit` checkpoint into video expert only.")
            self.video_expert.load_state_dict(payload["dit"], strict=False)
        else:
            raise ValueError(f"Checkpoint missing both `mot` and `dit` keys: {path}")
        if self.proprio_encoder is not None:
            if "proprio_encoder" in payload:
                self.proprio_encoder.load_state_dict(payload["proprio_encoder"], strict=True)
            else:
                logger.warning("Checkpoint has no `proprio_encoder` weights; keeping current `proprio_encoder` params.")
        elif "proprio_encoder" in payload:
            logger.warning("Checkpoint contains `proprio_encoder` weights but current model has `proprio_dim=None`; ignoring.")

        aux_payload = payload.get("aux_head")
        if self.aux_head_enabled:
            if aux_payload is None:
                logger.warning("Checkpoint has no `aux_head` weights; keeping current aux head params.")
            else:
                self.aux_transformer.load_state_dict(aux_payload.get("transformer", {}), strict=False)
                self.aux_image_proj.load_state_dict(aux_payload.get("image_proj", {}), strict=False)
                self.aux_head_is_fine.load_state_dict(aux_payload.get("head_is_fine", {}), strict=False)
                self.aux_head_is_subtask_first_frame.load_state_dict(
                    aux_payload.get("head_is_subtask_first_frame", {}),
                    strict=False,
                )
                cls_token = aux_payload.get("cls_token")
                if isinstance(cls_token, torch.Tensor):
                    with torch.no_grad():
                        self.aux_cls_token.copy_(
                            cls_token.to(device=self.aux_cls_token.device, dtype=self.aux_cls_token.dtype)
                        )
                if self.aux_proprio_proj is not None and "proprio_proj" in aux_payload:
                    self.aux_proprio_proj.load_state_dict(aux_payload["proprio_proj"], strict=False)
        elif aux_payload is not None:
            logger.warning(
                "Checkpoint contains `aux_head` weights but current model has aux head disabled; ignoring."
            )

        routing_payload = payload.get("routing_heads")
        if self.routing_heads_enabled and self.routing_heads is not None:
            if routing_payload is None:
                logger.warning("Checkpoint has no `routing_heads` weights; keeping current routing head params.")
            else:
                self.routing_heads.load_state_dict(routing_payload, strict=False)
        elif routing_payload is not None:
            logger.warning(
                "Checkpoint contains `routing_heads` weights but current model has routing heads disabled; ignoring."
            )

        if optimizer is not None and "optimizer" in payload:
            optimizer.load_state_dict(payload["optimizer"])
        return payload

    def forward(self, *args, **kwargs):
        return self.training_loss(*args, **kwargs)
