"""Halo native System One Temporal Decision Trainer for multimodal MoE models (Qwen4-35B-A3B).

Trains:
  1. Optional frozen-backbone warm-start for `TemporalDecisionHead` (producing clean Arm 3b ablation +
     well-scaled initial gradients before unfreezing LoRA adapters).
  2. End-to-end surgical Language-Only PEFT LoRA (QSA + GatedDeltaNet on `model.language_model.layers.*`;
     vision tower, router, experts, and PLE n-gram table stay frozen) jointly with `TemporalDecisionHead`
     using multi-layer hidden-state tapping (`HiddenStateTap`) without running `lm_head` on video steps.
  3. Interleaved general-text causal-LM SFT anchor steps (instruction following, math, knowledge, tool use)
     so Halo's General Check experiences near-zero regression.
  4. Strict validation-split post-hoc temperature calibration & hysteresis threshold tuning.
"""

from __future__ import annotations

import json
import logging
import math
import os
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from PIL import Image

from competition.temporal_s1.dataset_builder import extract_uniform_frames, load_examples_jsonl
from competition.temporal_s1.decoder import decode_from_config, fit_temperature_calibration
from competition.temporal_s1.features import (
    HiddenStateTap,
    build_timestamped_frame_messages,
    extract_multilayer_temporal_features,
    prepare_qwen4_inputs,
    resolve_backbone_module,
    resolve_language_layers,
)
from competition.temporal_s1.head import (
    TemporalDecisionConfig,
    TemporalDecisionHead,
    TemporalDecisionLoss,
    build_bin_targets,
)
from competition.temporal_s1.metrics import evaluate_predictions
from competition.temporal_s1.schema import TemporalExample
from halo.configs.temporal_decision import TemporalDecisionTrainingConfig

logger = logging.getLogger(__name__)

# Built-in compact general-capability anchor conversations (math, instruction-following, knowledge, tool-use)
# blended with public UltraChat rows when available, ensuring zero external dependency fragility.
BUILTIN_GENERAL_ANCHOR_CONVERSATIONS: list[list[dict[str, str]]] = [
    [
        {"role": "user", "content": "Solve step by step and give the final integer: What is 17 * 24 - 18?"},
        {"role": "assistant", "content": "17 * 24 = 408. Subtracting 18 gives 408 - 18 = 390.\nFinal answer: 390"},
    ],
    [
        {
            "role": "user",
            "content": "Return a valid JSON object with keys 'status' (string 'ok') and 'items' (list of 3 integers). No markdown.",
        },
        {"role": "assistant", "content": '{"status": "ok", "items": [1, 2, 3]}'},
    ],
    [
        {
            "role": "user",
            "content": "You have a tool `get_weather(city: str, unit: str)`. Output a JSON tool call for Tokyo in celsius.",
        },
        {"role": "assistant", "content": '{"name": "get_weather", "arguments": {"city": "Tokyo", "unit": "celsius"}}'},
    ],
    [
        {"role": "user", "content": "Answer with exactly two words: What is the chemical symbol and name for gold?"},
        {"role": "assistant", "content": "Au Gold"},
    ],
    [
        {"role": "user", "content": "A train travels 180 km in 2.5 hours. What is its average speed in km/h?"},
        {"role": "assistant", "content": "Average speed = 180 / 2.5 = 72 km/h."},
    ],
    [
        {
            "role": "user",
            "content": "List three primary colors of additive RGB light separated by commas, nothing else.",
        },
        {"role": "assistant", "content": "Red, Green, Blue"},
    ],
    [
        {
            "role": "user",
            "content": "Call tool `search_docs(query: str, top_k: int)` to find 'temporal grounding' with top_k=5 as JSON.",
        },
        {"role": "assistant", "content": '{"name": "search_docs", "arguments": {"query": "temporal grounding", "top_k": 5}}'},
    ],
    [
        {
            "role": "user",
            "content": "If a rectangle has perimeter 42 cm and width 8 cm, what is its area in square cm?",
        },
        {
            "role": "assistant",
            "content": "Half-perimeter = 21 cm, so length = 21 - 8 = 13 cm. Area = 13 * 8 = 104 square cm.",
        },
    ],
]


def discover_qwen4_language_lora_targets(model: nn.Module, leaf_names: list[str]) -> list[str]:
    """Return exact dotted module names for language-only QSA + GatedDeltaNet projections.

    Explicitly excludes vision tower (`visual`, `vision`, `merger`), `indexer`, `lm_head`, and `embed_tokens`.
    """
    leaf_set = set(leaf_names)
    has_lang_prefix = any("language_model.layers." in name for name, _ in model.named_modules())
    layer_marker = "language_model.layers." if has_lang_prefix else ".layers."
    matched: list[str] = []
    for name, module in model.named_modules():
        if not isinstance(module, nn.Linear):
            continue
        if layer_marker not in name:
            continue
        if any(bad in name for bad in ("visual", "vision", "indexer", "merger", "lm_head", "embed_tokens")):
            continue
        leaf = name.rsplit(".", 1)[-1]
        if leaf in leaf_set:
            matched.append(name)
    return matched


def attach_language_only_lora(
    model: nn.Module,
    *,
    lora_r: int,
    lora_alpha: int,
    lora_dropout: float,
    target_leaf_names: list[str],
) -> tuple[nn.Module, list[str]]:
    """Attach PEFT LoRA strictly to Qwen4 language layers while keeping vision, experts, and PLE frozen."""
    from peft import LoraConfig, TaskType, get_peft_model

    for p in model.parameters():
        p.requires_grad_(False)

    exact_targets = discover_qwen4_language_lora_targets(model, target_leaf_names)
    if not exact_targets:
        raise RuntimeError(
            f"No language_model.layers.* Linear modules matched {target_leaf_names}; "
            "check model architecture before attaching LoRA."
        )

    lora_cfg = LoraConfig(
        r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        bias="none",
        target_modules=exact_targets,
        exclude_modules=r".*(visual|vision|indexer|merger).*",
        task_type=TaskType.CAUSAL_LM,
    )
    peft_model = get_peft_model(model, lora_cfg)
    if hasattr(peft_model, "enable_input_require_grads"):
        peft_model.enable_input_require_grads()
    elif hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
    return peft_model, exact_targets


def resolve_vision_token_ids(processor: Any, model: Any) -> tuple[int, int]:
    """Resolve (<|vision_start|>, <|vision_end|>) token IDs cleanly across Qwen4 / Qwen3-VL checkpoints."""
    base_cfg = getattr(getattr(model, "base_model", model), "config", getattr(model, "config", None))
    vs = getattr(base_cfg, "vision_start_token_id", None)
    ve = getattr(base_cfg, "vision_end_token_id", None)
    tok = processor.tokenizer
    if vs is None:
        vs = tok.convert_tokens_to_ids("<|vision_start|>")
    if ve is None:
        ve = tok.convert_tokens_to_ids("<|vision_end|>")
    return int(vs), int(ve)


def resolve_backbone_hidden_size(model: Any) -> int:
    cfg = getattr(getattr(model, "base_model", model), "config", getattr(model, "config", None))
    text_cfg = getattr(cfg, "text_config", cfg)
    return int(getattr(text_cfg, "hidden_size", 2048))


def load_or_extract_frames(
    ex: TemporalExample,
    frames_root: Path,
    *,
    fps: float,
    max_frames: int,
    max_side: int,
) -> tuple[list[Image.Image], list[float], float]:
    """Load cached uniform frames for `ex.video_id` or extract them deterministically via ffmpeg."""
    fdir = frames_root / ex.video_id
    meta_path = fdir / "meta.json"
    if meta_path.is_file():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        # Resolve relative to `fdir` so frames copied to local NVMe (/tmp/frames) never fall back to slow network FS
        paths = [fdir / Path(p).name for p in meta["paths"]]
        if paths and paths[0].is_file():
            imgs = [Image.open(p).convert("RGB") for p in paths]
            return imgs, [float(t) for t in meta["timestamps"]], float(meta["duration"])

    if not ex.video_path or not Path(ex.video_path).is_file():
        raise FileNotFoundError(f"Missing video file for {ex.example_id}: {ex.video_path}")
    paths, ts, dur = extract_uniform_frames(
        ex.video_path,
        fdir,
        fps=fps,
        max_frames=max_frames,
        max_side=max_side,
        duration=ex.duration if ex.duration > 0 else None,
    )
    meta_path.write_text(json.dumps({"paths": paths, "timestamps": ts, "duration": dur}), encoding="utf-8")
    imgs = [Image.open(p).convert("RGB") for p in paths]
    return imgs, ts, dur


def build_general_anchor_batches(
    processor: Any,
    *,
    dataset_id: str,
    split: str,
    max_rows: int,
    max_length: int,
    seed: int,
) -> list[dict[str, torch.Tensor]]:
    """Pre-tokenize compact general-text SFT anchor examples (UltraChat + built-in math/tool/IF)."""
    conversations: list[list[dict[str, str]]] = list(BUILTIN_GENERAL_ANCHOR_CONVERSATIONS)
    if dataset_id and max_rows > 0:
        try:
            from datasets import load_dataset

            ds = load_dataset(dataset_id, split=split, streaming=True)
            rng = random.Random(seed)
            collected: list[list[dict[str, str]]] = []
            for idx, row in enumerate(ds):
                if idx >= max_rows * 4:
                    break
                msgs = row.get("messages")
                if not isinstance(msgs, list) or len(msgs) < 2:
                    continue
                # Keep compact single-turn user->assistant rows to preserve VRAM & speed
                first_two = [m for m in msgs[:2] if isinstance(m, dict) and m.get("role") in ("user", "assistant")]
                if len(first_two) == 2 and first_two[0]["role"] == "user" and first_two[1]["role"] == "assistant":
                    if 16 <= len(str(first_two[1].get("content", ""))) <= 1200:
                        collected.append(
                            [
                                {"role": "user", "content": str(first_two[0]["content"])},
                                {"role": "assistant", "content": str(first_two[1]["content"])},
                            ]
                        )
                        if len(collected) >= max_rows:
                            break
            rng.shuffle(collected)
            conversations.extend(collected)
            logger.info("Loaded %d general-text anchor rows (%d UltraChat + %d built-in)", len(conversations), len(collected), len(BUILTIN_GENERAL_ANCHOR_CONVERSATIONS))
        except Exception as exc:
            logger.warning("Could not stream %s (%s); using %d built-in anchor rows", dataset_id, exc, len(conversations))

    tok = processor.tokenizer
    tokenized_rows: list[dict[str, torch.Tensor]] = []
    for conv in conversations:
        try:
            # Prompt-only length so we mask user tokens with -100 and only supervise assistant tokens
            prompt_ids = tok.apply_chat_template(
                [conv[0]],
                tokenize=True,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            full_ids = tok.apply_chat_template(
                conv,
                tokenize=True,
                add_generation_prompt=False,
                enable_thinking=False,
            )
            if hasattr(prompt_ids, "get") and "input_ids" in prompt_ids:
                prompt_ids = prompt_ids["input_ids"]
            if hasattr(full_ids, "get") and "input_ids" in full_ids:
                full_ids = full_ids["input_ids"]
            if prompt_ids and isinstance(prompt_ids[0], list):
                prompt_ids = prompt_ids[0]
            if full_ids and isinstance(full_ids[0], list):
                full_ids = full_ids[0]
            if len(full_ids) <= len(prompt_ids) + 2 or len(full_ids) > max_length:
                continue
            ids_t = torch.tensor([full_ids], dtype=torch.long)
            labels_t = ids_t.clone()
            labels_t[:, : len(prompt_ids)] = -100
            tokenized_rows.append(
                {
                    "input_ids": ids_t,
                    "attention_mask": torch.ones_like(ids_t),
                    "labels": labels_t,
                }
            )
        except Exception:
            continue

    if not tokenized_rows:
        raise RuntimeError("Failed to tokenize any general-text anchor rows")
    return tokenized_rows


class HaloTemporalDecisionTrainer:
    """End-to-end Halo trainer coupling Qwen4-35B-A3B Language LoRA + System One TemporalDecisionHead."""

    def __init__(
        self,
        config: TemporalDecisionTrainingConfig,
        *,
        model: nn.Module | None = None,
        processor: Any | None = None,
    ) -> None:
        self.cfg = config
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = model
        self.processor = processor
        self.head: TemporalDecisionHead | None = None
        self.loss_fn = TemporalDecisionLoss(
            w_present=config.w_present,
            w_active_bce=config.w_active_bce,
            w_active_dice=config.w_active_dice,
            w_boundary=config.w_boundary,
            w_offset=config.w_offset,
            focal_gamma=config.focal_gamma,
            active_pos_weight=config.active_pos_weight,
        )
        self.lora_targets: list[str] = []
        self.vision_start_id: int = 0
        self.vision_end_id: int = 0

    def setup_model_and_head(self) -> None:
        try:
            # Register Halo 1.3.1's native Qwen4VLProcessor (uses tokenizer-compat; no tiktoken/xgrammar needed)
            import halo.models.upstream.qwen4_processor  # noqa: F401
        except ImportError:
            pass

        from transformers import AutoModelForImageTextToText, AutoProcessor

        if self.processor is None:
            try:
                self.processor = AutoProcessor.from_pretrained(
                    self.cfg.model_name_or_path,
                    revision=self.cfg.model_revision,
                )
            except ValueError:
                self.processor = AutoProcessor.from_pretrained(
                    self.cfg.model_name_or_path,
                    revision=self.cfg.model_revision,
                    trust_remote_code=True,
                )
        if self.model is None:
            logger.info("Loading %s @ %s on %s", self.cfg.model_name_or_path, self.cfg.model_revision, self.device)
            try:
                self.model = AutoModelForImageTextToText.from_pretrained(
                    self.cfg.model_name_or_path,
                    revision=self.cfg.model_revision,
                    dtype=torch.bfloat16,
                    attn_implementation=self.cfg.attn_implementation,
                    device_map={"": self.device.index or 0} if self.device.type == "cuda" else None,
                )
            except ValueError:
                self.model = AutoModelForImageTextToText.from_pretrained(
                    self.cfg.model_name_or_path,
                    revision=self.cfg.model_revision,
                    dtype=torch.bfloat16,
                    attn_implementation=self.cfg.attn_implementation,
                    device_map={"": self.device.index or 0} if self.device.type == "cuda" else None,
                    trust_remote_code=True,
                )

        self.vision_start_id, self.vision_end_id = resolve_vision_token_ids(self.processor, self.model)
        hidden_dim = resolve_backbone_hidden_size(self.model)

        if self.cfg.warm_start_head_dir and Path(self.cfg.warm_start_head_dir).is_dir():
            logger.info("Loading warm-start TemporalDecisionHead from %s", self.cfg.warm_start_head_dir)
            self.head = TemporalDecisionHead.from_pretrained(self.cfg.warm_start_head_dir, map_location=self.device)
        else:
            head_cfg = TemporalDecisionConfig(
                backbone_dim=hidden_dim,
                head_dim=self.cfg.head_dim,
                num_heads=self.cfg.head_num_heads,
                num_layers=self.cfg.head_num_layers,
                mlp_ratio=self.cfg.head_mlp_ratio,
                dropout=self.cfg.head_dropout,
                feature_layers=tuple(self.cfg.feature_layers),
                use_local_conv=self.cfg.use_local_conv,
                prompt_layout=self.cfg.prompt_layout,
                backbone_model_id=self.cfg.model_name_or_path,
            )
            self.head = TemporalDecisionHead(head_cfg).to(self.device)

    def _prepare_video_batch(
        self,
        ex: TemporalExample,
        frames_root: Path,
    ) -> tuple[dict[str, torch.Tensor], list[float], float]:
        imgs, ts, dur = load_or_extract_frames(
            ex,
            frames_root,
            fps=self.cfg.fps,
            max_frames=self.cfg.max_frames,
            max_side=self.cfg.max_side,
        )
        msgs = build_timestamped_frame_messages(
            ts,
            ex.query,
            prompt_layout=self.head.config.prompt_layout,
        )
        raw_inputs = prepare_qwen4_inputs(
            self.processor,
            msgs,
            images=imgs,
            enable_thinking=False,
        )
        inputs = {
            k: (v.to(self.device) if isinstance(v, torch.Tensor) else v)
            for k, v in raw_inputs.items()
        }
        return inputs, ts, dur

    def _forward_video_features(
        self,
        inputs: dict[str, torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run 1 backbone forward pass with HiddenStateTap (skipping lm_head) and extract multi-layer features."""
        assert self.model is not None and self.head is not None
        layers = resolve_language_layers(self.model)
        backbone = resolve_backbone_module(self.model)
        with HiddenStateTap(layers, self.head.config.feature_layers, expected_dim=self.head.config.backbone_dim) as tap:
            out = backbone(**inputs, use_cache=False)
            tapped = tap.get_states(fallback_last=out.last_hidden_state)

        feats = extract_multilayer_temporal_features(
            tapped,
            inputs["input_ids"],
            inputs.get("attention_mask"),
            vision_start_token_id=self.vision_start_id,
            vision_end_token_id=self.vision_end_id,
        )
        return (
            feats.frame_states,
            feats.frame_mask,
            feats.query_states,
            feats.query_mask,
            feats.decision_state,
        )

    @torch.no_grad()
    def extract_and_cache_frozen_features(
        self,
        examples: list[TemporalExample],
        frames_root: Path,
        cache_dir: Path,
    ) -> dict[str, dict[str, Any]]:
        """Extract frozen multi-layer features once per example (used for Stage 1 warm-start & Arm 3b eval).

        If `cache_dir` ends with '.pt', stores/loads a single atomic bundle file (avoids network-FS small-file overhead).
        """
        assert self.model is not None and self.head is not None
        self.model.eval()
        bundle_mode = str(cache_dir).endswith(".pt")
        loaded: dict[str, dict[str, Any]] = {}
        if bundle_mode:
            cache_dir.parent.mkdir(parents=True, exist_ok=True)
            if cache_dir.is_file():
                loaded = torch.load(cache_dir, map_location="cpu", weights_only=True)
                if all(ex.example_id in loaded for ex in examples):
                    msg = f"Frozen feature bundle cache hit: {len(examples)} examples from {cache_dir}"
                    logger.info(msg)
                    print(msg, flush=True)
                    return loaded
        else:
            cache_dir.mkdir(parents=True, exist_ok=True)

        n_computed = 0
        t0 = time.perf_counter()

        for idx, ex in enumerate(examples):
            if ex.example_id in loaded:
                continue
            cpath = None if bundle_mode else (cache_dir / f"{ex.example_id}.pt")
            if cpath is not None and cpath.is_file():
                loaded[ex.example_id] = torch.load(cpath, map_location="cpu", weights_only=True)
                continue
            inputs, ts, dur = self._prepare_video_batch(ex, frames_root)
            t_s = time.perf_counter()
            if self.device.type == "cuda":
                torch.cuda.synchronize()
            f_st, _, q_st, _, d_st = self._forward_video_features(inputs)
            if f_st.shape[-1] != self.head.config.backbone_dim:
                raise RuntimeError(
                    f"Feature dim mismatch on {ex.example_id}: got {f_st.shape[-1]}, "
                    f"expected head.config.backbone_dim={self.head.config.backbone_dim}"
                )
            if self.device.type == "cuda":
                torch.cuda.synchronize()
            prefill_ms = (time.perf_counter() - t_s) * 1000.0

            rec = {
                "frame_states": f_st.squeeze(0).to(torch.float16).cpu(),
                "query_states": q_st.squeeze(0).to(torch.float16).cpu(),
                "decision_state": d_st.squeeze(0).to(torch.float16).cpu(),
                "timestamps": torch.tensor(ts, dtype=torch.float32),
                "duration": float(dur),
                "prefill_ms": float(prefill_ms),
            }
            if cpath is not None:
                torch.save(rec, cpath)
            loaded[ex.example_id] = rec
            n_computed += 1
            if n_computed in (1, 3, 10, 50) or (idx + 1) % 250 == 0 or idx + 1 == len(examples):
                elapsed = time.perf_counter() - t0
                avg_s = elapsed / max(n_computed, 1)
                msg = (
                    f"Frozen feature cache: {idx + 1}/{len(examples)} "
                    f"(new={n_computed}, last_prefill={prefill_ms:.0f}ms, avg={avg_s:.2f}s/ex, elapsed={elapsed:.1f}s)"
                )
                logger.info(msg)
                print(msg, flush=True)

        if bundle_mode and n_computed > 0:
            tmp_bundle = cache_dir.with_suffix(".pt.tmp")
            torch.save(loaded, tmp_bundle)
            tmp_bundle.replace(cache_dir)
            print(f"Saved atomic feature bundle ({len(loaded)} items) to {cache_dir}", flush=True)
        return loaded

    def _collate_cached_batch(
        self,
        batch_examples: list[TemporalExample],
        feats_map: dict[str, dict[str, Any]],
    ) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
        bsz = len(batch_examples)
        recs = [feats_map[ex.example_id] for ex in batch_examples]
        sample_f = recs[0]["frame_states"]
        is_multilayer = sample_f.ndim == 3  # [K, T, D] vs [T, D]

        max_t = max(r["frame_states"].shape[-2] for r in recs)
        max_q = max(r["query_states"].shape[-2] for r in recs)
        dim = sample_f.shape[-1]

        if is_multilayer:
            k_layers = sample_f.shape[0]
            f_pad = torch.zeros((bsz, k_layers, max_t, dim), dtype=torch.float32)
            q_pad = torch.zeros((bsz, k_layers, max_q, dim), dtype=torch.float32)
            d_pad = torch.stack([r["decision_state"].float() for r in recs], dim=0)
        else:
            f_pad = torch.zeros((bsz, max_t, dim), dtype=torch.float32)
            q_pad = torch.zeros((bsz, max_q, dim), dtype=torch.float32)
            d_pad = torch.stack([r["decision_state"].float() for r in recs], dim=0)

        f_mask = torch.zeros((bsz, max_t), dtype=torch.bool)
        q_mask = torch.zeros((bsz, max_q), dtype=torch.bool)
        ts_pad = torch.zeros((bsz, max_t), dtype=torch.float32)
        durs = torch.tensor([float(r["duration"]) for r in recs], dtype=torch.float32)
        gold_batch: list[list[tuple[float, float]]] = []

        for b, (ex, r) in enumerate(zip(batch_examples, recs)):
            t_len = r["frame_states"].shape[-2]
            q_len = r["query_states"].shape[-2]
            if is_multilayer:
                f_pad[b, :, :t_len] = r["frame_states"].float()
                q_pad[b, :, :q_len] = r["query_states"].float()
            else:
                f_pad[b, :t_len] = r["frame_states"].float()
                q_pad[b, :q_len] = r["query_states"].float()
            f_mask[b, :t_len] = True
            q_mask[b, :q_len] = True
            ts_pad[b, :t_len] = r["timestamps"][:t_len].float()
            gold_batch.append([(s.start, s.end) for s in ex.gold_spans])

        batch = {
            "frame_states": f_pad.to(self.device),
            "frame_mask": f_mask.to(self.device),
            "query_states": q_pad.to(self.device),
            "query_mask": q_mask.to(self.device),
            "decision_state": d_pad.to(self.device),
            "timestamps": ts_pad.to(self.device),
            "durations": durs.to(self.device),
        }
        targets = build_bin_targets(batch["timestamps"], gold_batch, frame_mask=batch["frame_mask"])
        return batch, targets

    def warm_start_head(
        self,
        train_examples: list[TemporalExample],
        val_examples: list[TemporalExample],
        feats_map: dict[str, dict[str, Any]],
    ) -> dict[str, Any]:
        """Stage 1: Fast frozen-backbone warm-start of TemporalDecisionHead before enabling LoRA."""
        assert self.head is not None
        epochs = int(self.cfg.warm_start_head_epochs)
        if epochs <= 0:
            return {"skipped": True}

        opt = torch.optim.AdamW(self.head.parameters(), lr=self.cfg.warm_start_head_lr, weight_decay=self.cfg.weight_decay)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1))
        rng = random.Random(self.cfg.seed)
        bsz = int(self.cfg.warm_start_head_batch_size)

        best_score = -1.0
        best_state: dict[str, torch.Tensor] | None = None
        history: list[dict[str, Any]] = []

        for ep in range(1, epochs + 1):
            self.head.train()
            order = list(train_examples)
            rng.shuffle(order)
            losses: list[float] = []
            for start in range(0, len(order), bsz):
                chunk = order[start : start + bsz]
                batch, targets = self._collate_cached_batch(chunk, feats_map)
                out = self.head(
                    batch["frame_states"],
                    batch["timestamps"],
                    batch["durations"],
                    batch["query_states"],
                    batch["decision_state"],
                    frame_mask=batch["frame_mask"],
                    query_mask=batch["query_mask"],
                )
                ld = self.loss_fn(out, targets, frame_mask=batch["frame_mask"])
                opt.zero_grad(set_to_none=True)
                ld["loss"].backward()
                torch.nn.utils.clip_grad_norm_(self.head.parameters(), self.cfg.max_grad_norm)
                opt.step()
                losses.append(float(ld["loss"].detach().item()))
            sched.step()

            if ep % 2 == 0 or ep == epochs:
                val_rep = self.evaluate_on_cached(val_examples, feats_map)
                f1_05 = val_rep["event_micro"]["iou_0.5"]["f1"]
                abs_acc = val_rep["abstention"]["absent_accuracy"]
                score = f1_05 + 0.1 * abs_acc
                row = {
                    "epoch": ep,
                    "train_loss": round(float(np.mean(losses)), 4),
                    "val_f1_0.3": val_rep["event_micro"]["iou_0.3"]["f1"],
                    "val_f1_0.5": f1_05,
                    "val_single_0.5": val_rep["by_kind"]["single"]["iou_0.5"]["f1"],
                    "val_multi_0.5": val_rep["by_kind"]["multi"]["iou_0.5"]["f1"],
                    "val_absent_acc": abs_acc,
                    "val_brier": val_rep["calibration"]["presence_brier"],
                }
                history.append(row)
                logger.info("Warm-start ep %d/%d: %s", ep, epochs, row)
                if score > best_score:
                    best_score = score
                    best_state = {k: v.detach().cpu().clone() for k, v in self.head.state_dict().items()}

        if best_state is not None:
            self.head.load_state_dict(best_state)
        return {"best_val_score": round(best_score, 4), "history": history}

    @torch.no_grad()
    def evaluate_on_cached(
        self,
        examples: list[TemporalExample],
        feats_map: dict[str, dict[str, Any]],
    ) -> dict[str, Any]:
        assert self.head is not None
        self.head.eval()
        preds = []
        for ex in examples:
            batch, _ = self._collate_cached_batch([ex], feats_map)
            t0 = time.perf_counter()
            out = self.head(
                batch["frame_states"],
                batch["timestamps"],
                batch["durations"],
                batch["query_states"],
                batch["decision_state"],
                frame_mask=batch["frame_mask"],
                query_mask=batch["query_mask"],
            )
            head_ms = (time.perf_counter() - t0) * 1000.0
            probs = self.head.calibrated_probabilities(out)
            rec = feats_map[ex.example_id]
            ts = rec["timestamps"].tolist()
            pred = decode_from_config(
                probs,
                ts,
                float(rec["duration"]),
                self.head.config,
                batch_index=0,
                valid_frames=len(ts),
                latency_ms=float(rec.get("prefill_ms", 0.0)) + head_ms,
            )
            preds.append(pred)
        return evaluate_predictions(examples, preds)

    @torch.no_grad()
    def collect_live_logits(
        self,
        examples: list[TemporalExample],
        frames_root: Path,
    ) -> list[dict[str, Any]]:
        """Run live 1-pass inference (backbone + head) and return raw logits + timing for calibration/eval."""
        assert self.model is not None and self.head is not None
        self.model.eval()
        self.head.eval()
        rows: list[dict[str, Any]] = []
        for idx, ex in enumerate(examples):
            inputs, ts, dur = self._prepare_video_batch(ex, frames_root)
            if self.device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            f_st, f_m, q_st, q_m, d_st = self._forward_video_features(inputs)
            ts_t = torch.tensor([ts], dtype=torch.float32, device=self.device)
            dur_t = torch.tensor([dur], dtype=torch.float32, device=self.device)
            out = self.head(f_st, ts_t, dur_t, q_st, d_st, frame_mask=f_m, query_mask=q_m)
            if self.device.type == "cuda":
                torch.cuda.synchronize()
            total_ms = (time.perf_counter() - t0) * 1000.0

            rows.append(
                {
                    "example": ex,
                    "timestamps": ts,
                    "duration": dur,
                    "total_ms": total_ms,
                    "present_logit": float(out["present_logit"][0].detach().cpu().item()),
                    "active_logits": out["active_logits"][0, : len(ts)].detach().cpu().numpy(),
                    "start_logits": out["start_logits"][0, : len(ts)].detach().cpu().numpy(),
                    "end_logits": out["end_logits"][0, : len(ts)].detach().cpu().numpy(),
                    "boundary_offsets": (
                        out["boundary_offsets"][0, : len(ts)].detach().cpu().numpy()
                        if "boundary_offsets" in out
                        else None
                    ),
                }
            )
            if (idx + 1) % 100 == 0 or idx + 1 == len(examples):
                logger.info("Live 1-pass inference: %d/%d", idx + 1, len(examples))
        return rows

    def calibrate_and_tune_thresholds(self, val_rows: list[dict[str, Any]]) -> dict[str, Any]:
        """Fit post-hoc temperatures + decode thresholds strictly on held-out validation rows."""
        assert self.head is not None
        pres_logits, pres_y = [], []
        act_logits, act_y = [], []
        bnd_logits, bnd_y = [], []

        for r in val_rows:
            ex: TemporalExample = r["example"]
            ts_t = torch.tensor([r["timestamps"]], dtype=torch.float32)
            targs = build_bin_targets(ts_t, [[(s.start, s.end) for s in ex.gold_spans]])
            pres_logits.append(r["present_logit"])
            pres_y.append(float(targs["y_present"][0].item()))
            act_logits.append(r["active_logits"])
            act_y.append(targs["y_active"][0].numpy())
            bnd_logits.append(np.concatenate([r["start_logits"], r["end_logits"]]))
            bnd_y.append(np.concatenate([targs["y_start"][0].numpy(), targs["y_end"][0].numpy()]))

        cal = fit_temperature_calibration(
            np.asarray(pres_logits),
            np.asarray(pres_y),
            np.concatenate(act_logits),
            np.concatenate(act_y),
            np.concatenate(bnd_logits),
            np.concatenate(bnd_y),
        )
        self.head.config.temperature_present = round(cal.temperature_present, 4)
        self.head.config.temperature_active = round(cal.temperature_active, 4)
        self.head.config.temperature_boundary = round(cal.temperature_boundary, 4)

        # Grid-search thresholds strictly on validation split
        val_examples = [r["example"] for r in val_rows]
        best_obj = -1.0
        best_th = (0.5, 0.5, 0.3)
        for p_th in (0.40, 0.45, 0.50, 0.55, 0.60, 0.65):
            for hi_th in (0.40, 0.45, 0.50, 0.55, 0.60, 0.65):
                for lo_th in (0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50):
                    if lo_th > hi_th:
                        continue
                    self.head.config.present_threshold = p_th
                    self.head.config.active_high_threshold = hi_th
                    self.head.config.active_low_threshold = lo_th
                    preds = self.decode_logit_rows(val_rows)
                    rep = evaluate_predictions(val_examples, preds)
                    f1_05 = rep["event_micro"]["iou_0.5"]["f1"]
                    f1_03 = rep["event_micro"]["iou_0.3"]["f1"]
                    abs_acc = rep["abstention"]["absent_accuracy"]
                    # Jointly reward IoU@0.5 precision/recall + abstention reliability without over-suppressing recall
                    obj = f1_05 + 0.15 * f1_03 + 0.15 * abs_acc
                    if obj > best_obj:
                        best_obj = obj
                        best_th = (p_th, hi_th, lo_th)

        self.head.config.present_threshold = best_th[0]
        self.head.config.active_high_threshold = best_th[1]
        self.head.config.active_low_threshold = best_th[2]
        return {
            "temperature_present": self.head.config.temperature_present,
            "temperature_active": self.head.config.temperature_active,
            "temperature_boundary": self.head.config.temperature_boundary,
            "nll_present_before": round(cal.nll_present_before, 4),
            "nll_present_after": round(cal.nll_present_after, 4),
            "nll_active_before": round(cal.nll_active_before, 4),
            "nll_active_after": round(cal.nll_active_after, 4),
            "thresholds": {
                "present": best_th[0],
                "active_high": best_th[1],
                "active_low": best_th[2],
            },
            "val_objective": round(best_obj, 4),
        }

    def decode_logit_rows(self, rows: list[dict[str, Any]]) -> list[Any]:
        assert self.head is not None
        preds = []
        for r in rows:
            out_t = {
                "present_logit": torch.tensor([r["present_logit"]], dtype=torch.float32),
                "active_logits": torch.tensor(r["active_logits"], dtype=torch.float32).unsqueeze(0),
                "start_logits": torch.tensor(r["start_logits"], dtype=torch.float32).unsqueeze(0),
                "end_logits": torch.tensor(r["end_logits"], dtype=torch.float32).unsqueeze(0),
            }
            if r.get("boundary_offsets") is not None:
                out_t["boundary_offsets"] = torch.tensor(r["boundary_offsets"], dtype=torch.float32).unsqueeze(0)
            probs = self.head.calibrated_probabilities(out_t)
            preds.append(
                decode_from_config(
                    probs,
                    r["timestamps"],
                    float(r["duration"]),
                    self.head.config,
                    batch_index=0,
                    valid_frames=len(r["timestamps"]),
                    latency_ms=float(r["total_ms"]),
                )
            )
        return preds

    def train(self) -> dict[str, Any]:
        """Execute full Halo Arm 4 pipeline: load -> Stage 1 warm-start -> Stage 2 LoRA+head -> Stage 3 calibrate -> save."""
        t_start = time.perf_counter()
        torch.manual_seed(self.cfg.seed)
        np.random.seed(self.cfg.seed)
        random.seed(self.cfg.seed)

        self.setup_model_and_head()
        assert self.model is not None and self.head is not None and self.processor is not None

        train_examples = load_examples_jsonl(self.cfg.train_manifest)
        val_examples = load_examples_jsonl(self.cfg.val_manifest)
        if self.cfg.max_train_examples is not None:
            train_examples = train_examples[: self.cfg.max_train_examples]
        frames_root = Path(self.cfg.frames_root)
        output_dir = Path(self.cfg.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        summary: dict[str, Any] = {
            "config": self.cfg.to_dict(),
            "train_count": len(train_examples),
            "val_count": len(val_examples),
        }

        # --- Stage 1: Warm-start head on frozen multi-layer features ---
        if self.cfg.warm_start_head_epochs > 0 and not self.cfg.warm_start_head_dir:
            cache_dir = (
                Path(self.cfg.feature_cache_dir)
                if self.cfg.feature_cache_dir
                else output_dir / "warm_start_feature_cache"
            )
            logger.info("[Stage 1/3] Extracting frozen multi-layer features for %d train + %d val", len(train_examples), len(val_examples))
            feats_map = self.extract_and_cache_frozen_features(train_examples + val_examples, frames_root, cache_dir)
            ws_info = self.warm_start_head(train_examples, val_examples, feats_map)
            ws_dir = output_dir / "warm_start_head"
            self.head.save_pretrained(str(ws_dir))
            summary["stage1_warm_start"] = ws_info
            # Free CPU cache before LoRA training
            del feats_map

        # --- Stage 2: Attach Surgical Language-Only LoRA & Train Jointly Inside Halo ---
        if self.cfg.use_peft:
            self.model, self.lora_targets = attach_language_only_lora(
                self.model,
                lora_r=self.cfg.lora_r,
                lora_alpha=self.cfg.lora_alpha,
                lora_dropout=self.cfg.lora_dropout,
                target_leaf_names=self.cfg.lora_target_modules,
            )
        if self.cfg.gradient_checkpointing and hasattr(self.model, "gradient_checkpointing_enable"):
            self.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

        lora_params = [p for p in self.model.parameters() if p.requires_grad]
        head_params = [p for p in self.head.parameters() if p.requires_grad]
        n_lora_params = sum(p.numel() for p in lora_params)
        n_head_params = sum(p.numel() for p in head_params)
        logger.info(
            "[Stage 2/3] Joint Halo Training | LoRA targets=%d (%s params) | Head=%s params | anchor_every=%d (w=%.2f)",
            len(self.lora_targets),
            f"{n_lora_params:,}",
            f"{n_head_params:,}",
            self.cfg.general_anchor_every,
            self.cfg.general_anchor_weight,
        )
        summary["trainable_params"] = {
            "lora_module_count": len(self.lora_targets),
            "lora_params": n_lora_params,
            "head_params": n_head_params,
        }

        anchor_rows: list[dict[str, torch.Tensor]] = []
        if self.cfg.general_anchor_weight > 0.0 and self.cfg.general_anchor_every > 0:
            raw_anchors = build_general_anchor_batches(
                self.processor,
                dataset_id=self.cfg.general_anchor_dataset,
                split=self.cfg.general_anchor_split,
                max_rows=min(self.cfg.general_anchor_max_rows, 160),
                max_length=min(self.cfg.general_anchor_max_length, 384),
                seed=self.cfg.seed,
            )
            # Precompute frozen base-model hidden states for exact representation self-anchoring
            # (preserves base Qwen4 math/IF/knowledge/tool behavior without lm_head bf16 CE instability).
            backbone = resolve_backbone_module(self.model)
            self.model.eval()
            from contextlib import nullcontext

            disable_ctx = self.model.disable_adapter() if hasattr(self.model, "disable_adapter") else nullcontext()
            with torch.no_grad(), disable_ctx:
                for arow in raw_anchors:
                    ids_d = arow["input_ids"].to(self.device)
                    am_d = arow["attention_mask"].to(self.device)
                    h_base = backbone(input_ids=ids_d, attention_mask=am_d, use_cache=False).last_hidden_state
                    anchor_rows.append(
                        {
                            "input_ids": arow["input_ids"],
                            "attention_mask": arow["attention_mask"],
                            "base_hidden": h_base.detach().to(torch.float16).cpu(),
                        }
                    )
            logger.info("Cached %d base-model self-anchor representations for General Check preservation", len(anchor_rows))
            print(
                f"[Stage 2/3] Cached {len(anchor_rows)} base-model self-anchor representations (LoRA={len(self.lora_targets)} modules)",
                flush=True,
            )

        param_groups = [
            {"params": head_params, "lr": self.cfg.head_learning_rate, "weight_decay": self.cfg.weight_decay},
        ]
        if lora_params:
            param_groups.insert(
                0, {"params": lora_params, "lr": self.cfg.learning_rate, "weight_decay": self.cfg.weight_decay}
            )
        optimizer = torch.optim.AdamW(param_groups, betas=(0.9, 0.95), eps=1e-8)

        total_micro = max(1, int(round(len(train_examples) * self.cfg.num_train_epochs)))
        grad_accum = max(1, int(self.cfg.gradient_accumulation_steps))
        total_opt_steps = max(1, math.ceil(total_micro / grad_accum))
        warmup_steps = max(1, int(round(total_opt_steps * self.cfg.warmup_ratio)))

        def lr_lambda(step: int) -> float:
            if step < warmup_steps:
                return float(step + 1) / float(warmup_steps)
            progress = float(step - warmup_steps) / float(max(1, total_opt_steps - warmup_steps))
            return max(0.05, 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress))))

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)

        rng = random.Random(self.cfg.seed + 101)
        schedule_order: list[TemporalExample] = []
        while len(schedule_order) < total_micro:
            ep_list = list(train_examples)
            rng.shuffle(ep_list)
            schedule_order.extend(ep_list)
        schedule_order = schedule_order[:total_micro]

        self.model.train()
        self.head.train()
        optimizer.zero_grad(set_to_none=True)

        train_logs: list[dict[str, Any]] = []
        win_video_loss: list[float] = []
        win_anchor_loss: list[float] = []
        opt_step = 0
        t_stage2 = time.perf_counter()

        for micro_idx, ex in enumerate(schedule_order, start=1):
            inputs, ts, dur = self._prepare_video_batch(ex, frames_root)
            f_st, f_m, q_st, q_m, d_st = self._forward_video_features(inputs)
            ts_t = torch.tensor([ts], dtype=torch.float32, device=self.device)
            dur_t = torch.tensor([dur], dtype=torch.float32, device=self.device)
            out = self.head(f_st, ts_t, dur_t, q_st, d_st, frame_mask=f_m, query_mask=q_m)
            targets = build_bin_targets(ts_t, [[(s.start, s.end) for s in ex.gold_spans]], frame_mask=f_m)
            loss_dict = self.loss_fn(out, targets, frame_mask=f_m)
            (loss_dict["loss"] / grad_accum).backward()
            win_video_loss.append(float(loss_dict["loss"].detach().item()))

            # Interleaved Base-Model Representation Self-Anchor (protects Halo General Check with zero lm_head NaN)
            if anchor_rows and (micro_idx % self.cfg.general_anchor_every == 0):
                arow = anchor_rows[(micro_idx // self.cfg.general_anchor_every - 1) % len(anchor_rows)]
                backbone = resolve_backbone_module(self.model)
                h_tuned = backbone(
                    input_ids=arow["input_ids"].to(self.device),
                    attention_mask=arow["attention_mask"].to(self.device),
                    use_cache=False,
                ).last_hidden_state.float()
                h_base = arow["base_hidden"].to(device=self.device, dtype=torch.float32)
                mse_anchor = torch.nn.functional.smooth_l1_loss(h_tuned, h_base, beta=0.5)
                cos_anchor = (1.0 - torch.nn.functional.cosine_similarity(h_tuned, h_base, dim=-1)).mean()
                raw_anchor = mse_anchor + cos_anchor
                anchors_per_opt = max(1.0, grad_accum / float(self.cfg.general_anchor_every))
                anchor_loss = self.cfg.general_anchor_weight * raw_anchor / anchors_per_opt
                anchor_loss.backward()
                win_anchor_loss.append(float(raw_anchor.detach().item()))

            if micro_idx % grad_accum == 0 or micro_idx == total_micro:
                lora_gn = (
                    float(
                        torch.sqrt(
                            sum(p.grad.detach().float().pow(2).sum() for p in lora_params if p.grad is not None)
                            + 1e-12
                        ).item()
                    )
                    if lora_params
                    else 0.0
                )
                head_gn = float(
                    torch.sqrt(
                        sum(p.grad.detach().float().pow(2).sum() for p in head_params if p.grad is not None) + 1e-12
                    ).item()
                )
                if not (math.isfinite(lora_gn) and math.isfinite(head_gn)):
                    logger.warning(
                        "Skipping non-finite optimizer step at micro_step=%d (lora_gn=%s, head_gn=%s)",
                        micro_idx,
                        lora_gn,
                        head_gn,
                    )
                    optimizer.zero_grad(set_to_none=True)
                    win_video_loss.clear()
                    win_anchor_loss.clear()
                    continue
                if opt_step == 0:
                    if lora_params and lora_gn <= 1e-9:
                        raise RuntimeError("Zero gradient on LoRA parameters at opt_step 1! Check gradient checkpointing.")
                    if head_gn <= 1e-9:
                        raise RuntimeError("Zero gradient on TemporalDecisionHead at opt_step 1!")

                all_trainable = lora_params + head_params
                grad_norm = float(torch.nn.utils.clip_grad_norm_(all_trainable, self.cfg.max_grad_norm).item())
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                opt_step += 1

                if opt_step == 1 or opt_step % self.cfg.logging_steps == 0 or opt_step == total_opt_steps:
                    layer_w = None
                    if hasattr(self.head, "frame_layer_logits"):
                        layer_w = [
                            round(float(x), 3)
                            for x in torch.softmax(self.head.frame_layer_logits.detach().cpu(), dim=0).tolist()
                        ]
                    vram_gb = (
                        round(torch.cuda.max_memory_allocated() / 1e9, 2) if self.device.type == "cuda" else 0.0
                    )
                    log_row = {
                        "opt_step": opt_step,
                        "total_opt_steps": total_opt_steps,
                        "micro_step": micro_idx,
                        "video_loss": round(float(np.mean(win_video_loss)), 4),
                        "anchor_ce": round(float(np.mean(win_anchor_loss)), 4) if win_anchor_loss else None,
                        "grad_norm": round(grad_norm, 3),
                        "lora_grad_norm": round(lora_gn, 3),
                        "head_grad_norm": round(head_gn, 3),
                        "lora_lr": round(optimizer.param_groups[0]["lr"], 7),
                        "layer_weights": layer_w,
                        "peak_vram_gb": vram_gb,
                        "elapsed_s": round(time.perf_counter() - t_stage2, 1),
                    }
                    train_logs.append(log_row)
                    logger.info("[Halo Arm4] %s", log_row)
                    print(f"[Halo Arm4] {log_row}", flush=True)
                    win_video_loss.clear()
                    win_anchor_loss.clear()

        summary["stage2_train_logs"] = train_logs
        summary["stage2_elapsed_s"] = round(time.perf_counter() - t_stage2, 1)

        # --- Stage 3: Strict Validation Calibration & Threshold Tuning ---
        logger.info("[Stage 3/3] Calibrating temperatures & decode thresholds on %d val examples", len(val_examples))
        val_rows = self.collect_live_logits(val_examples, frames_root)
        cal_summary = self.calibrate_and_tune_thresholds(val_rows)
        val_preds = self.decode_logit_rows(val_rows)
        val_metrics = evaluate_predictions(val_examples, val_preds)
        summary["calibration"] = cal_summary
        summary["val_metrics"] = val_metrics

        # --- Save Checkpoint (PEFT LoRA adapter + TemporalDecisionHead safetensors + processor + summary) ---
        self.save_checkpoint(output_dir, summary)
        summary["total_elapsed_s"] = round(time.perf_counter() - t_start, 1)
        (output_dir / "training_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        logger.info(
            "Saved Halo Arm 4 checkpoint to %s | val F1@0.5=%.4f (single=%.4f, multi=%.4f) | absent_acc=%.4f",
            output_dir,
            val_metrics["event_micro"]["iou_0.5"]["f1"],
            val_metrics["by_kind"]["single"]["iou_0.5"]["f1"],
            val_metrics["by_kind"]["multi"]["iou_0.5"]["f1"],
            val_metrics["abstention"]["absent_accuracy"],
        )
        return summary

    def save_checkpoint(self, output_dir: Path, summary: dict[str, Any] | None = None) -> None:
        assert self.model is not None and self.head is not None and self.processor is not None
        output_dir.mkdir(parents=True, exist_ok=True)
        # Standard HF PEFT adapter save (~140 MB)
        self.model.save_pretrained(str(output_dir))
        self.processor.save_pretrained(str(output_dir))
        # System One TemporalDecisionHead save (~56 MB)
        self.head.save_pretrained(str(output_dir))
        if summary is not None:
            (output_dir / "training_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
