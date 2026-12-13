"""Model-agnostic multimodal prompt builder and frame/query hidden-state extractor.

Designed for Qwen4-35B-A3B (Qwen4MoeForConditionalGeneration + Qwen4VLProcessor),
and also compatible with Qwen3-VL / Qwen3.5-VL fallback checkpoints because all of
them wrap each visual frame block in <|vision_start|> ... <|vision_end|> tokens.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch

SYSTEM_PROMPT_DECISION = (
    "You are a precise visual temporal event detector. Inspect the timestamped video frames carefully."
)

SYSTEM_PROMPT_JSON = (
    "You are a precise visual temporal event detector. Inspect the timestamped video frames carefully.\n"
    "Output ONLY a JSON array of [start_seconds, end_seconds] numeric pairs (in source seconds) for EVERY time "
    "interval when the queried event occurs, e.g. [[3.5, 6.0]] or [[2.0, 5.0], [14.0, 18.5]].\n"
    "If the event does NOT occur in the video, output [].\n"
    "Rules: Do NOT output bbox_2d, bounding boxes, object labels, markdown code fences, or any prose."
)


def build_timestamped_frame_messages(
    frame_timestamps: list[float],
    query: str,
    *,
    frames: list[Any] | None = None,
    system_prompt: str = SYSTEM_PROMPT_DECISION,
    prompt_layout: str = "video_first",
) -> list[dict[str, Any]]:
    """Build conversation interleaving Qwen4's native '<t.x seconds>' anchors with images.

    prompt_layout:
      - 'video_first': frames precede the query (enables multi-query KV amortization; Arm 3).
      - 'query_first': query precedes frames AND repeats as a short confirmation anchor at the end,
        allowing all 40 causal backbone layers to attend to the query on every video frame (Arm 4).
    When `frames` is None, emits bare {'type': 'image'} placeholders (suitable for separate images= list).
    """
    if prompt_layout not in ("video_first", "query_first"):
        raise ValueError(f"Unsupported prompt_layout: {prompt_layout!r}")

    content: list[dict[str, Any]] = []
    if prompt_layout == "query_first":
        content.append(
            {
                "type": "text",
                "text": (
                    f"Event query: {query}\n"
                    "Inspect each timestamped video frame carefully to detect every occurrence "
                    "(start, active span, end) of this event.\n"
                ),
            }
        )

    for idx, t in enumerate(frame_timestamps):
        content.append({"type": "text", "text": f"<{t:.1f} seconds>"})
        if frames is not None:
            content.append({"type": "image", "image": frames[idx]})
        else:
            content.append({"type": "image"})

    if prompt_layout == "query_first":
        trailing_text = (
            f"\nConfirm all intervals [start, end] in seconds when this event occurs, or [] if absent.\n"
            f"Event query: {query}"
        )
    else:
        trailing_text = (
            f"\nEvent query: {query}\n"
            "Identify every time interval [start, end] in seconds when this event occurs, or [] if absent."
        )

    content.append({"type": "text", "text": trailing_text})
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": content},
    ]


def build_native_video_messages(
    query: str,
    video_ref: Any = None,
    *,
    system_prompt: str = SYSTEM_PROMPT_DECISION,
) -> list[dict[str, Any]]:
    """Build native Qwen4 <video> conversation."""
    video_part: dict[str, Any] = {"type": "video"}
    if video_ref is not None:
        video_part["video"] = video_ref
    return [
        {"role": "system", "content": system_prompt},
        {
            "role": "user",
            "content": [
                video_part,
                {
                    "type": "text",
                    "text": (
                        f"Event query: {query}\n"
                        "Identify every time interval [start, end] in seconds when this event occurs, or [] if absent."
                    ),
                },
            ],
        },
    ]


def prepare_qwen4_inputs(
    processor: Any,
    messages: list[dict[str, Any]],
    *,
    images: list[Any] | None = None,
    videos: list[Any] | None = None,
    enable_thinking: bool = False,
    **processor_kwargs: Any,
) -> dict[str, torch.Tensor]:
    """Safely tokenize and expand media for Qwen4VLProcessor (Python encoder, no Jinja) OR Qwen3-VL processors.

    Prefers pre-tokenized `input_ids` via apply_chat_template(tokenize=True) when supported by Qwen4VLProcessor
    to keep its anti-injection segment tokenization and avoid Jinja errors.
    """
    proc_cls_name = type(processor).__name__
    template_kwargs: dict[str, Any] = {"add_generation_prompt": True}
    if "Qwen4" in proc_cls_name:
        template_kwargs["enable_thinking"] = enable_thinking
        token_ids = processor.tokenizer.apply_chat_template(messages, tokenize=True, **template_kwargs)
        if hasattr(token_ids, "get") and "input_ids" in token_ids:
            token_ids = token_ids["input_ids"]
        call_kwargs: dict[str, Any] = {
            "input_ids": token_ids,
            "return_tensors": "pt",
            **processor_kwargs,
        }
        if images is not None:
            call_kwargs["images"] = images
        if videos is not None:
            call_kwargs["videos"] = videos
        return dict(processor(**call_kwargs))

    # Generic fallback for Qwen3-VL / Qwen3.5-VL / Halo 1.3.1 Qwen4 compat Jinja-based processors
    try:
        text = processor.apply_chat_template(
            messages, tokenize=False, enable_thinking=enable_thinking, **template_kwargs
        )
    except TypeError:
        text = processor.apply_chat_template(messages, tokenize=False, **template_kwargs)
    call_kwargs = {
        "text": [text],
        "return_tensors": "pt",
        "add_special_tokens": False,
        **processor_kwargs,
    }
    if images is not None:
        call_kwargs["images"] = [images]
    if videos is not None:
        call_kwargs["videos"] = [videos]
    return dict(processor(**call_kwargs))


@dataclass
class ExtractedTemporalFeatures:
    """Packed batch of frame states V, query states Q, and global decision state q."""

    frame_states: torch.Tensor  # [B, T_max, D]
    frame_mask: torch.Tensor  # [B, T_max] bool
    query_states: torch.Tensor  # [B, L_q_max, D]
    query_mask: torch.Tensor  # [B, L_q_max] bool
    decision_state: torch.Tensor  # [B, D]
    frame_counts: list[int]


def find_vision_blocks(
    token_ids: list[int],
    vision_start_token_id: int,
    vision_end_token_id: int,
) -> list[tuple[int, int]]:
    """Return ordered list of (start_idx, end_idx) inclusive indices for every visual block in token_ids."""
    blocks: list[tuple[int, int]] = []
    open_idx: int | None = None
    for idx, tid in enumerate(token_ids):
        if tid == vision_start_token_id:
            open_idx = idx
        elif tid == vision_end_token_id and open_idx is not None:
            blocks.append((open_idx, idx))
            open_idx = None
    return blocks


def extract_temporal_features(
    hidden_states: torch.Tensor,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor | None,
    *,
    vision_start_token_id: int,
    vision_end_token_id: int,
) -> ExtractedTemporalFeatures:
    """Extract per-frame V [B, T, D], query Q [B, L_q, D], and decision q [B, D] from backbone last hidden states.

    For each visual block (start_i, end_i):
      v_i = 0.5 * mean(H[start_i + 1 : end_i]) + 0.5 * H[end_i]
    Query tokens Q are all real (non-padding) tokens strictly after the last <|vision_end|>.
    Decision state q is the final real token (the assistant turn prefix after the entire video + query).
    """
    bsz, seq_len, dim = hidden_states.shape
    device = hidden_states.device
    dtype = hidden_states.dtype

    per_row_frames: list[torch.Tensor] = []
    per_row_queries: list[torch.Tensor] = []
    per_row_decisions: list[torch.Tensor] = []
    frame_counts: list[int] = []

    for b in range(bsz):
        if attention_mask is not None:
            real_positions = attention_mask[b].nonzero(as_tuple=False).flatten()
            if real_positions.numel() == 0:
                raise ValueError(f"Row {b} has all-zero attention_mask")
            lo = int(real_positions[0].item())
            hi = int(real_positions[-1].item()) + 1
        else:
            lo, hi = 0, seq_len

        ids_b = input_ids[b, lo:hi].detach().cpu().tolist()
        h_b = hidden_states[b, lo:hi]  # [L_real, D]
        blocks = find_vision_blocks(ids_b, vision_start_token_id, vision_end_token_id)
        if not blocks:
            raise ValueError(
                f"Row {b} contains no ({vision_start_token_id}, {vision_end_token_id}) vision blocks; "
                "cannot extract per-frame temporal features."
            )

        frame_vecs = []
        for s_idx, e_idx in blocks:
            if e_idx > s_idx + 1:
                spatial_mean = h_b[s_idx + 1 : e_idx].mean(dim=0)
                v_i = 0.5 * spatial_mean + 0.5 * h_b[e_idx]
            else:
                v_i = h_b[e_idx]
            frame_vecs.append(v_i)

        f_tensor = torch.stack(frame_vecs, dim=0)  # [T_b, D]
        last_vis_end = blocks[-1][1]
        q_start = min(last_vis_end + 1, len(ids_b) - 1)
        q_tensor = h_b[q_start:]  # [L_q_b, D]
        d_vec = h_b[-1]  # [D]

        per_row_frames.append(f_tensor)
        per_row_queries.append(q_tensor)
        per_row_decisions.append(d_vec)
        frame_counts.append(f_tensor.shape[0])

    max_t = max(f.shape[0] for f in per_row_frames)
    max_q = max(q.shape[0] for q in per_row_queries)

    frame_states = torch.zeros((bsz, max_t, dim), dtype=dtype, device=device)
    frame_mask = torch.zeros((bsz, max_t), dtype=torch.bool, device=device)
    query_states = torch.zeros((bsz, max_q, dim), dtype=dtype, device=device)
    query_mask = torch.zeros((bsz, max_q), dtype=torch.bool, device=device)

    for b in range(bsz):
        t_b = per_row_frames[b].shape[0]
        q_b = per_row_queries[b].shape[0]
        frame_states[b, :t_b] = per_row_frames[b]
        frame_mask[b, :t_b] = True
        query_states[b, :q_b] = per_row_queries[b]
        query_mask[b, :q_b] = True

    decision_state = torch.stack(per_row_decisions, dim=0)
    return ExtractedTemporalFeatures(
        frame_states=frame_states,
        frame_mask=frame_mask,
        query_states=query_states,
        query_mask=query_mask,
        decision_state=decision_state,
        frame_counts=frame_counts,
    )


def resolve_language_layers(model: Any) -> Any:
    """Resolve the decoder `layers` ModuleList across Qwen4 VLM, PEFT-wrapped VLM, and CausalLM models."""
    candidates = [
        ("base_model", "model", "model", "language_model", "layers"),
        ("base_model", "model", "language_model", "layers"),
        ("base_model", "model", "model", "layers"),
        ("model", "language_model", "layers"),
        ("language_model", "layers"),
        ("model", "layers"),
        ("layers",),
    ]
    for path in candidates:
        cur = model
        ok = True
        for attr in path:
            cur = getattr(cur, attr, None)
            if cur is None:
                ok = False
                break
        if ok and hasattr(cur, "__len__") and len(cur) > 0:
            return cur
    raise AttributeError(f"Could not locate decoder layers on {type(model).__name__}")


def resolve_backbone_module(model: Any) -> Any:
    """Return the multimodal backbone module whose forward produces `last_hidden_state` without `lm_head`."""
    candidates = [
        ("base_model", "model", "model"),
        ("model",),
    ]
    for path in candidates:
        cur = model
        ok = True
        for attr in path:
            cur = getattr(cur, attr, None)
            if cur is None:
                ok = False
                break
        if ok and hasattr(cur, "forward"):
            return cur
    return model


class HiddenStateTap:
    """Lightweight forward-hook tap capturing specific decoder layer outputs without `output_hidden_states=True`.

    Safe under gradient checkpointing: hooks attach to outer decoder layer modules (after `GradientCheckpointingLayer`
    wraps `forward`) and overwrite `captured[slot]` on each call so recomputation never leaks references.
    Handles Qwen4 Hyper-Connections (`hc_count=4`, where intermediate decoder layers output `[B, L, 4*D]`) by
    differentiably mean-collapsing across the `hc_count` parallel streams back to `expected_dim` (`D`), and uses
    `fallback_last` (`out.last_hidden_state`) for the final layer slot `-1` when provided.
    """

    def __init__(
        self,
        layers: Any,
        layer_indices: tuple[int, ...] | list[int],
        *,
        expected_dim: int | None = None,
    ) -> None:
        n_layers = len(layers)
        self.layers = layers
        self.n_layers = n_layers
        self.expected_dim = expected_dim
        self.resolved_indices: list[int] = []
        for idx in layer_indices:
            r = idx if idx >= 0 else n_layers + idx
            if r < 0 or r >= n_layers:
                raise IndexError(f"feature_layer index {idx} out of range for {n_layers} layers")
            self.resolved_indices.append(r)
        self._handles: list[Any] = []
        self.captured: dict[int, torch.Tensor] = {}

    def clear(self) -> None:
        self.captured.clear()

    def _collapse_hyper_connections(self, tensor: torch.Tensor) -> torch.Tensor:
        if self.expected_dim is not None and tensor.shape[-1] != self.expected_dim:
            if tensor.shape[-1] % self.expected_dim == 0:
                hc = tensor.shape[-1] // self.expected_dim
                return tensor.reshape(*tensor.shape[:-1], hc, self.expected_dim).mean(dim=-2)
        return tensor

    def _make_hook(self, slot: int):
        def _hook(_module: Any, _inputs: Any, output: Any) -> None:
            tensor = output[0] if isinstance(output, (tuple, list)) else output
            self.captured[slot] = tensor

        return _hook

    def __enter__(self) -> "HiddenStateTap":
        self.clear()
        self._handles = [
            self.layers[layer_idx].register_forward_hook(self._make_hook(slot))
            for slot, layer_idx in enumerate(self.resolved_indices)
        ]
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()

    def get_states(self, fallback_last: torch.Tensor | None = None) -> list[torch.Tensor]:
        states: list[torch.Tensor] = []
        for slot, layer_idx in enumerate(self.resolved_indices):
            # Prefer `last_hidden_state` for the final decoder layer so we inherit Qwen4's exact
            # trained Hyper-Connection collapse + final RMSNorm.
            if layer_idx == self.n_layers - 1 and fallback_last is not None:
                states.append(self._collapse_hyper_connections(fallback_last))
            elif slot in self.captured:
                states.append(self._collapse_hyper_connections(self.captured[slot]))
            else:
                raise RuntimeError(f"HiddenStateTap missed layer index {layer_idx}")
        return states


def extract_multilayer_temporal_features(
    hidden_states_list: list[torch.Tensor] | tuple[torch.Tensor, ...],
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor | None,
    *,
    vision_start_token_id: int,
    vision_end_token_id: int,
) -> ExtractedTemporalFeatures:
    """Extract temporal features across K tapped backbone layers.

    If K == 1, returns standard [B, T, D] / [B, L_q, D] / [B, D] tensors (backwards-compatible with Arm 3).
    If K > 1, returns stacked [B, K, T, D] / [B, K, L_q, D] / [B, K, D] tensors.
    """
    if not hidden_states_list:
        raise ValueError("hidden_states_list must be non-empty")
    extracted = [
        extract_temporal_features(
            h,
            input_ids,
            attention_mask,
            vision_start_token_id=vision_start_token_id,
            vision_end_token_id=vision_end_token_id,
        )
        for h in hidden_states_list
    ]
    if len(extracted) == 1:
        return extracted[0]
    return ExtractedTemporalFeatures(
        frame_states=torch.stack([e.frame_states for e in extracted], dim=1),
        frame_mask=extracted[0].frame_mask,
        query_states=torch.stack([e.query_states for e in extracted], dim=1),
        query_mask=extracted[0].query_mask,
        decision_state=torch.stack([e.decision_state for e in extracted], dim=1),
        frame_counts=extracted[0].frame_counts,
    )
