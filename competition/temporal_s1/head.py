"""Clef/RSI-Jev-inspired System One Temporal Decision Head for multimodal backbones (Qwen4-35B-A3B).

Architecture overview:
- Video frames come BEFORE the query in the VLM prompt (enabling multi-query KV amortization).
- Because the VLM backbone is causal, frame hidden states V [B, T, D] have not attended to the
  trailing query states Q [B, L_q, D]. The decision head resolves this in a single forward pass:
  1. Projects V, Q, and global decision state q [B, D] into head_dim (fp32 for calibration stability).
  2. Injects sinusoidal temporal encodings of both absolute time t_i and relative time t_i / duration.
  3. Applies FiLM conditioning from global decision state q (which already attended to video + query).
  4. Runs L Transformer blocks: Cross-Attention (frames -> query) + Bidirectional Temporal Self-Attention
     (frames <-> frames across past & future) + SwiGLU/GELU FFN.
  5. Emits in parallel (zero autoregressive decoding):
     - present_logit [B]: global calibrated event occurrence / abstention logit
     - active_logits [B, T]: per-bin event active logits
     - start_logits  [B, T]: per-bin interval onset logits
     - end_logits    [B, T]: per-bin interval offset logits
     - boundary_offsets [B, T, 2]: tanh-bounded sub-bin start/end offsets in [-0.5, 0.5] bin widths
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import asdict, dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file as safetensors_load_file
from safetensors.torch import save_file as safetensors_save_file

HEAD_WEIGHTS_NAME = "temporal_decision_head.safetensors"
HEAD_CONFIG_NAME = "temporal_decision_config.json"


@dataclass
class TemporalDecisionConfig:
    """Serializable configuration (including calibrated temperatures and decode thresholds)."""

    backbone_dim: int = 2048
    head_dim: int = 512
    num_heads: int = 8
    num_layers: int = 2
    mlp_ratio: float = 4.0
    dropout: float = 0.1
    predict_offsets: bool = True
    # Multi-layer hidden state fusion + local temporal boundary conv (defaults preserve Arm 3 backwards compat)
    feature_layers: tuple[int, ...] = (-1,)
    use_local_conv: bool = False
    prompt_layout: str = "video_first"
    # Post-hoc temperature scaling fitted on validation set
    temperature_present: float = 1.0
    temperature_active: float = 1.0
    temperature_boundary: float = 1.0
    # Deterministic interval decode thresholds (tuned on validation set)
    present_threshold: float = 0.5
    active_high_threshold: float = 0.5
    active_low_threshold: float = 0.3
    split_boundary_threshold: float = 0.55
    min_gap_s: float = 0.5
    min_duration_s: float = 0.5
    backbone_model_id: str = "Qwen/Qwen4-35B-A3B"

    def __post_init__(self) -> None:
        self.feature_layers = tuple(int(x) for x in self.feature_layers)
        if not self.feature_layers:
            self.feature_layers = (-1,)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["feature_layers"] = list(self.feature_layers)
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TemporalDecisionConfig":
        valid = {k: v for k, v in data.items() if k in cls.__dataclass_fields__}
        if "feature_layers" in valid and valid["feature_layers"] is not None:
            valid["feature_layers"] = tuple(int(x) for x in valid["feature_layers"])
        return cls(**valid)


class SinusoidalTemporalEncoding(nn.Module):
    """Encodes both absolute seconds t_i and relative position t_i / duration."""

    def __init__(self, dim: int, max_timescale: float = 1000.0) -> None:
        super().__init__()
        if dim % 4 != 0:
            raise ValueError(f"head_dim ({dim}) must be divisible by 4 for dual sinusoidal temporal encoding")
        self.half_dim = dim // 2
        quarter = dim // 4
        freqs = torch.exp(torch.arange(quarter, dtype=torch.float32) * (-math.log(max_timescale) / max(quarter - 1, 1)))
        self.register_buffer("abs_freqs", freqs, persistent=False)
        rel_freqs = torch.exp(torch.arange(quarter, dtype=torch.float32) * (-math.log(100.0) / max(quarter - 1, 1)))
        self.register_buffer("rel_freqs", rel_freqs, persistent=False)
        self.proj = nn.Linear(dim, dim)

    def forward(self, timestamps: torch.Tensor, durations: torch.Tensor) -> torch.Tensor:
        """timestamps: [B, T] seconds, durations: [B] seconds -> [B, T, dim]."""
        t_abs = timestamps.float().unsqueeze(-1)  # [B, T, 1]
        dur = durations.float().clamp(min=1e-3).view(-1, 1, 1)
        t_rel = (t_abs / dur).clamp(0.0, 1.5) * 100.0

        abs_angles = t_abs * self.abs_freqs.view(1, 1, -1)
        rel_angles = t_rel * self.rel_freqs.view(1, 1, -1)
        emb = torch.cat(
            [torch.sin(abs_angles), torch.cos(abs_angles), torch.sin(rel_angles), torch.cos(rel_angles)], dim=-1
        )
        return self.proj(emb)


class TemporalDecisionBlock(nn.Module):
    """Cross-attention (frames -> query) + bidirectional temporal self-attention + optional local boundary conv + FFN."""

    def __init__(
        self,
        dim: int,
        num_heads: int,
        mlp_ratio: float = 4.0,
        dropout: float = 0.1,
        use_local_conv: bool = False,
    ) -> None:
        super().__init__()
        self.use_local_conv = use_local_conv
        self.norm_cross_q = nn.LayerNorm(dim)
        self.norm_cross_kv = nn.LayerNorm(dim)
        self.cross_attn = nn.MultiheadAttention(dim, num_heads, dropout=dropout, batch_first=True)

        self.norm_self = nn.LayerNorm(dim)
        self.self_attn = nn.MultiheadAttention(dim, num_heads, dropout=dropout, batch_first=True)

        if use_local_conv:
            # Local temporal derivative / onset-offset detector (zero-init output proj for stable residuals).
            self.norm_local = nn.LayerNorm(dim)
            self.local_dwconv = nn.Conv1d(dim, dim, kernel_size=3, padding=1, groups=dim)
            self.local_pw = nn.Linear(dim, dim)
            nn.init.zeros_(self.local_pw.weight)
            nn.init.zeros_(self.local_pw.bias)

        self.norm_ffn = nn.LayerNorm(dim)
        hidden = int(dim * mlp_ratio)
        self.ffn = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, dim),
            nn.Dropout(dropout),
        )
        self.drop = nn.Dropout(dropout)

    def forward(
        self,
        frame_x: torch.Tensor,
        query_x: torch.Tensor,
        *,
        frame_mask: torch.Tensor,
        query_mask: torch.Tensor,
    ) -> torch.Tensor:
        # MultiheadAttention key_padding_mask uses True = IGNORE (padded).
        q_kpm = ~query_mask.bool()
        f_kpm = ~frame_mask.bool()
        mask_f = frame_mask.unsqueeze(-1).to(frame_x.dtype)

        # 1. Cross-attention: every frame queries the event description.
        cross_out, _ = self.cross_attn(
            query=self.norm_cross_q(frame_x),
            key=self.norm_cross_kv(query_x),
            value=self.norm_cross_kv(query_x),
            key_padding_mask=q_kpm,
            need_weights=False,
        )
        frame_x = frame_x + self.drop(cross_out)

        # 2. Bidirectional self-attention across all frames in the video.
        self_in = self.norm_self(frame_x)
        self_out, _ = self.self_attn(
            query=self_in,
            key=self_in,
            value=self_in,
            key_padding_mask=f_kpm,
            need_weights=False,
        )
        frame_x = frame_x + self.drop(self_out)

        # 2b. Optional local temporal conv (captures sharp t-1 -> t -> t+1 boundary contrast).
        if self.use_local_conv:
            loc_in = (self.norm_local(frame_x) * mask_f).transpose(1, 2)  # [B, D, T]
            loc_out = F.gelu(self.local_dwconv(loc_in)).transpose(1, 2)  # [B, T, D]
            frame_x = frame_x + self.drop(self.local_pw(loc_out)) * mask_f

        # 3. Feed-forward network.
        frame_x = frame_x + self.ffn(self.norm_ffn(frame_x))
        # Zero padded positions so downstream pooling never reads garbage.
        return frame_x * mask_f


class TemporalDecisionHead(nn.Module):
    """Single-forward-pass calibrated temporal decision head over VLM hidden states."""

    def __init__(self, config: TemporalDecisionConfig) -> None:
        super().__init__()
        self.config = config
        d_in = config.backbone_dim
        d = config.head_dim
        self.num_feature_layers = len(config.feature_layers)

        self.frame_norm_in = nn.LayerNorm(d_in)
        self.query_norm_in = nn.LayerNorm(d_in)
        self.decision_norm_in = nn.LayerNorm(d_in)

        if self.num_feature_layers > 1:
            init_logits = torch.linspace(-0.5, 0.5, self.num_feature_layers)
            self.frame_layer_logits = nn.Parameter(init_logits.clone())
            self.query_layer_logits = nn.Parameter(init_logits.clone())
            self.decision_layer_logits = nn.Parameter(init_logits.clone())

        self.frame_proj = nn.Linear(d_in, d)
        self.query_proj = nn.Linear(d_in, d)
        self.decision_proj = nn.Linear(d_in, d)

        self.time_enc = SinusoidalTemporalEncoding(d)

        # FiLM conditioning from global decision token (initialized to identity: scale=0, shift=0).
        self.film = nn.Linear(d, 2 * d)
        nn.init.zeros_(self.film.weight)
        nn.init.zeros_(self.film.bias)

        self.blocks = nn.ModuleList(
            [
                TemporalDecisionBlock(
                    d,
                    config.num_heads,
                    config.mlp_ratio,
                    config.dropout,
                    use_local_conv=config.use_local_conv,
                )
                for _ in range(config.num_layers)
            ]
        )
        self.final_norm = nn.LayerNorm(d)

        # Global presence aggregator: decision token cross-attends to refined frames + max-pool summary.
        self.presence_attn = nn.MultiheadAttention(d, config.num_heads, dropout=config.dropout, batch_first=True)
        self.presence_mlp = nn.Sequential(
            nn.LayerNorm(3 * d),
            nn.Linear(3 * d, d),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(d, 1),
        )

        # Parallel per-bin heads.
        self.active_head = nn.Linear(d, 1)
        self.start_head = nn.Linear(d, 1)
        self.end_head = nn.Linear(d, 1)
        self.offset_head = nn.Linear(d, 2) if config.predict_offsets else None

    def _fuse_layers(
        self,
        x: torch.Tensor,
        norm: nn.LayerNorm,
        logits: nn.Parameter | None,
        expected_single_dim: int,
    ) -> torch.Tensor:
        """Normalize input and fuse K tapped layers via learned softmax weights when x has a layer axis."""
        x_f = norm(x.float())
        if x_f.ndim == expected_single_dim + 1:
            if logits is None or x_f.shape[1] != logits.numel():
                raise ValueError(
                    f"Received {x_f.shape[1]} feature layers, expected {0 if logits is None else logits.numel()}"
                )
            weights = torch.softmax(logits, dim=0)
            view_shape = [1, weights.numel()] + [1] * (expected_single_dim - 1)
            return (x_f * weights.view(*view_shape)).sum(dim=1)
        return x_f

    def forward(
        self,
        frame_states: torch.Tensor,
        frame_timestamps: torch.Tensor,
        durations: torch.Tensor,
        query_states: torch.Tensor,
        decision_state: torch.Tensor,
        *,
        frame_mask: torch.Tensor | None = None,
        query_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Run one parallel decision pass in fp32 for stable calibration and boundary scoring.

        Accepts either single-layer inputs ([B, T, D], [B, L_q, D], [B, D]) or
        multi-layer stacked inputs ([B, K, T, D], [B, K, L_q, D], [B, K, D]).
        """
        bsz = frame_states.shape[0]
        n_frames = frame_states.shape[-2]
        n_q = query_states.shape[-2]
        device = frame_states.device

        if frame_mask is None:
            frame_mask = torch.ones((bsz, n_frames), dtype=torch.bool, device=device)
        if query_mask is None:
            query_mask = torch.ones((bsz, n_q), dtype=torch.bool, device=device)

        f_logits = getattr(self, "frame_layer_logits", None)
        q_logits = getattr(self, "query_layer_logits", None)
        d_logits = getattr(self, "decision_layer_logits", None)

        # Compute head in fp32 even if backbone is bf16 (keeps calibration logits crisp and lossless).
        f_in = self._fuse_layers(frame_states, self.frame_norm_in, f_logits, expected_single_dim=3)
        q_in = self._fuse_layers(query_states, self.query_norm_in, q_logits, expected_single_dim=3)
        d_in = self._fuse_layers(decision_state, self.decision_norm_in, d_logits, expected_single_dim=2)

        f_x = self.frame_proj(f_in)
        q_x = self.query_proj(q_in)
        d_x = self.decision_proj(d_in)

        # Inject temporal position + FiLM global conditioning.
        f_x = f_x + self.time_enc(frame_timestamps, durations)
        gamma, beta = self.film(d_x).chunk(2, dim=-1)
        f_x = f_x * (1.0 + gamma.unsqueeze(1)) + beta.unsqueeze(1)
        f_x = f_x * frame_mask.unsqueeze(-1).float()

        for block in self.blocks:
            f_x = block(f_x, q_x, frame_mask=frame_mask, query_mask=query_mask)

        f_x = self.final_norm(f_x)

        # Global presence logit combining decision state + attention-pooled frames + max-pooled frames.
        f_kpm = ~frame_mask.bool()
        attn_pool, _ = self.presence_attn(
            query=d_x.unsqueeze(1),
            key=f_x,
            value=f_x,
            key_padding_mask=f_kpm,
            need_weights=False,
        )
        attn_pool = attn_pool.squeeze(1)

        masked_for_max = f_x.masked_fill(~frame_mask.unsqueeze(-1), -1e4)
        max_pool = masked_for_max.max(dim=1).values
        # Guard against all-masked degenerate row.
        has_any_frame = frame_mask.any(dim=1, keepdim=True)
        max_pool = torch.where(has_any_frame, max_pool, torch.zeros_like(max_pool))

        present_logit = self.presence_mlp(torch.cat([d_x, attn_pool, max_pool], dim=-1)).squeeze(-1)

        active_logits = self.active_head(f_x).squeeze(-1)
        start_logits = self.start_head(f_x).squeeze(-1)
        end_logits = self.end_head(f_x).squeeze(-1)

        out: dict[str, torch.Tensor] = {
            "present_logit": present_logit,
            "active_logits": active_logits,
            "start_logits": start_logits,
            "end_logits": end_logits,
        }
        if self.offset_head is not None:
            # Bounded in [-0.5, 0.5] bin widths
            out["boundary_offsets"] = 0.5 * torch.tanh(self.offset_head(f_x))
        return out

    def calibrated_probabilities(self, outputs: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """Apply persisted post-hoc temperature scaling to logits."""
        t_pres = max(float(self.config.temperature_present), 1e-3)
        t_act = max(float(self.config.temperature_active), 1e-3)
        t_bnd = max(float(self.config.temperature_boundary), 1e-3)
        probs = {
            "p_present": torch.sigmoid(outputs["present_logit"] / t_pres),
            "p_active": torch.sigmoid(outputs["active_logits"] / t_act),
            "p_start": torch.sigmoid(outputs["start_logits"] / t_bnd),
            "p_end": torch.sigmoid(outputs["end_logits"] / t_bnd),
        }
        if "boundary_offsets" in outputs:
            probs["boundary_offsets"] = outputs["boundary_offsets"]
        return probs

    def save_pretrained(self, save_directory: str) -> None:
        os.makedirs(save_directory, exist_ok=True)
        config_path = os.path.join(save_directory, HEAD_CONFIG_NAME)
        weights_path = os.path.join(save_directory, HEAD_WEIGHTS_NAME)
        with open(config_path, "w", encoding="utf-8") as f:
            json.dump(self.config.to_dict(), f, indent=2, sort_keys=True)
        state = {k: v.detach().cpu().contiguous() for k, v in self.state_dict().items()}
        safetensors_save_file(state, weights_path)

    @classmethod
    def from_pretrained(cls, load_directory: str, map_location: str | torch.device = "cpu") -> "TemporalDecisionHead":
        config_path = os.path.join(load_directory, HEAD_CONFIG_NAME)
        weights_path = os.path.join(load_directory, HEAD_WEIGHTS_NAME)
        with open(config_path, encoding="utf-8") as f:
            cfg = TemporalDecisionConfig.from_dict(json.load(f))
        model = cls(cfg).to(map_location)
        state = safetensors_load_file(weights_path, device=str(map_location))
        model.load_state_dict(state, strict=True)
        return model


def build_bin_targets(
    frame_timestamps: torch.Tensor,
    gold_spans_batch: list[list[tuple[float, float]]],
    *,
    frame_mask: torch.Tensor | None = None,
    boundary_sigma_bins: float = 0.65,
) -> dict[str, torch.Tensor]:
    """Build dense per-bin supervision targets from exact [start, end) intervals.

    Returns dict of float32 tensors on frame_timestamps.device:
      - y_present: [B] in {0.0, 1.0}
      - y_active:  [B, T] fraction of bin [t_i - dt/2, t_i + dt/2] covered by gold spans, in [0, 1]
      - y_start:   [B, T] soft Gaussian onset target around each gold start
      - y_end:     [B, T] soft Gaussian offset target around each gold end
      - y_offsets: [B, T, 2] normalized (start_delta/dt, end_delta/dt) clamped to [-0.5, 0.5]
      - offset_mask: [B, T, 2] bool mask for bins owning each gold start/end
    """
    bsz, n_frames = frame_timestamps.shape
    device = frame_timestamps.device
    ts_cpu = frame_timestamps.detach().cpu().float()
    mask_cpu = (
        torch.ones((bsz, n_frames), dtype=torch.bool)
        if frame_mask is None
        else frame_mask.detach().cpu().bool()
    )

    y_present = torch.zeros(bsz, dtype=torch.float32)
    y_active = torch.zeros((bsz, n_frames), dtype=torch.float32)
    y_start = torch.zeros((bsz, n_frames), dtype=torch.float32)
    y_end = torch.zeros((bsz, n_frames), dtype=torch.float32)
    y_offsets = torch.zeros((bsz, n_frames, 2), dtype=torch.float32)
    offset_mask = torch.zeros((bsz, n_frames, 2), dtype=torch.bool)

    for b, spans in enumerate(gold_spans_batch):
        valid_len = int(mask_cpu[b].sum().item())
        if valid_len == 0 or not spans:
            continue
        y_present[b] = 1.0
        t = ts_cpu[b, :valid_len]
        if valid_len > 1:
            diffs = (t[1:] - t[:-1]).clamp(min=1e-3)
            dt = float(torch.median(diffs).item())
        else:
            dt = 1.0
        half = 0.5 * dt
        bin_lo = t - half
        bin_hi = t + half
        sigma = max(boundary_sigma_bins * dt, 1e-3)

        for start_s, end_s in spans:
            if end_s <= start_s:
                continue
            overlap = (torch.minimum(bin_hi, torch.tensor(end_s)) - torch.maximum(bin_lo, torch.tensor(start_s))).clamp(
                min=0.0
            )
            frac = (overlap / dt).clamp(0.0, 1.0)
            y_active[b, :valid_len] = torch.maximum(y_active[b, :valid_len], frac)

            # Soft boundary targets (peaks at closest bin to start/end)
            start_gauss = torch.exp(-0.5 * ((t - start_s) / sigma) ** 2)
            end_gauss = torch.exp(-0.5 * ((t - end_s) / sigma) ** 2)
            y_start[b, :valid_len] = torch.maximum(y_start[b, :valid_len], start_gauss)
            y_end[b, :valid_len] = torch.maximum(y_end[b, :valid_len], end_gauss)

            # Exact sub-bin offsets at nearest bin
            s_idx = int(torch.argmin(torch.abs(t - start_s)).item())
            e_idx = int(torch.argmin(torch.abs(t - end_s)).item())
            y_offsets[b, s_idx, 0] = max(-0.5, min(0.5, (start_s - float(t[s_idx])) / dt))
            offset_mask[b, s_idx, 0] = True
            y_offsets[b, e_idx, 1] = max(-0.5, min(0.5, (end_s - float(t[e_idx])) / dt))
            offset_mask[b, e_idx, 1] = True

    return {
        "y_present": y_present.to(device),
        "y_active": y_active.to(device),
        "y_start": y_start.to(device),
        "y_end": y_end.to(device),
        "y_offsets": y_offsets.to(device),
        "offset_mask": offset_mask.to(device),
    }


class TemporalDecisionLoss(nn.Module):
    """Multi-objective differentiable loss for System One temporal event detection + abstention."""

    def __init__(
        self,
        *,
        w_present: float = 1.5,
        w_active_bce: float = 1.0,
        w_active_dice: float = 1.0,
        w_boundary: float = 0.5,
        w_offset: float = 0.5,
        focal_gamma: float = 1.5,
        active_pos_weight: float = 2.0,
    ) -> None:
        super().__init__()
        self.w_present = w_present
        self.w_active_bce = w_active_bce
        self.w_active_dice = w_active_dice
        self.w_boundary = w_boundary
        self.w_offset = w_offset
        self.focal_gamma = focal_gamma
        self.active_pos_weight = active_pos_weight

    def _focal_bce(self, logits: torch.Tensor, targets: torch.Tensor, mask: torch.Tensor, pos_weight: float) -> torch.Tensor:
        bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        probs = torch.sigmoid(logits)
        pt = probs * targets + (1.0 - probs) * (1.0 - targets)
        focal = (1.0 - pt).clamp(min=0.0) ** self.focal_gamma
        weight = 1.0 + (pos_weight - 1.0) * targets
        m = mask.float()
        return (bce * focal * weight * m).sum() / m.sum().clamp(min=1.0)

    def _soft_dice_positive_only(
        self, logits: torch.Tensor, targets: torch.Tensor, mask: torch.Tensor, y_present: torch.Tensor
    ) -> torch.Tensor:
        pos_rows = y_present > 0.5
        if not pos_rows.any():
            return logits.new_zeros(())
        probs = torch.sigmoid(logits[pos_rows]) * mask[pos_rows].float()
        targ = targets[pos_rows] * mask[pos_rows].float()
        inter = (probs * targ).sum(dim=-1)
        denom = probs.sum(dim=-1) + targ.sum(dim=-1)
        dice = (2.0 * inter + 1.0) / (denom + 1.0)
        return (1.0 - dice).mean()

    def forward(
        self,
        outputs: dict[str, torch.Tensor],
        targets: dict[str, torch.Tensor],
        *,
        frame_mask: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        y_present = targets["y_present"]
        loss_present = F.binary_cross_entropy_with_logits(outputs["present_logit"], y_present)
        loss_active = self._focal_bce(outputs["active_logits"], targets["y_active"], frame_mask, self.active_pos_weight)
        loss_dice = self._soft_dice_positive_only(outputs["active_logits"], targets["y_active"], frame_mask, y_present)

        loss_start = self._focal_bce(outputs["start_logits"], targets["y_start"], frame_mask, pos_weight=3.0)
        loss_end = self._focal_bce(outputs["end_logits"], targets["y_end"], frame_mask, pos_weight=3.0)
        loss_boundary = 0.5 * (loss_start + loss_end)

        if "boundary_offsets" in outputs and targets["offset_mask"].any():
            om = targets["offset_mask"]
            loss_offset = F.smooth_l1_loss(outputs["boundary_offsets"][om], targets["y_offsets"][om], beta=0.1)
        else:
            loss_offset = loss_present.new_zeros(())

        total = (
            self.w_present * loss_present
            + self.w_active_bce * loss_active
            + self.w_active_dice * loss_dice
            + self.w_boundary * loss_boundary
            + self.w_offset * loss_offset
        )
        return {
            "loss": total,
            "loss_present": loss_present.detach(),
            "loss_active": loss_active.detach(),
            "loss_dice": loss_dice.detach(),
            "loss_boundary": loss_boundary.detach(),
            "loss_offset": loss_offset.detach(),
        }
