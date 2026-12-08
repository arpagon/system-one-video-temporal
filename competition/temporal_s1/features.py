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
) -> list[dict[str, Any]]:
    """Build video-first conversation interleaving Qwen4's native '<t.x seconds>' anchors with images.

    When `frames` is None, emits bare {'type': 'image'} placeholders (suitable for separate images= list).
    """
    content: list[dict[str, Any]] = []
    for idx, t in enumerate(frame_timestamps):
        content.append({"type": "text", "text": f"<{t:.1f} seconds>"})
        if frames is not None:
            content.append({"type": "image", "image": frames[idx]})
        else:
            content.append({"type": "image"})

    content.append(
        {
            "type": "text",
            "text": (
                f"\nEvent query: {query}\n"
                "Identify every time interval [start, end] in seconds when this event occurs, or [] if absent."
            ),
        }
    )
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

    # Generic fallback for Qwen3-VL / Qwen3.5-VL Jinja-based processors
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
