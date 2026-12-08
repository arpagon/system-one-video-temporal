"""Configuration dataclass and YAML+CLI loader for Halo System One Temporal Decision training."""

from __future__ import annotations

import json
import sys
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any


@dataclass
class TemporalDecisionTrainingConfig:
    """Reproducible Halo recipe for Qwen4-35B-A3B Language LoRA + System One TemporalDecisionHead."""

    # --- Model ---
    model_name_or_path: str = "Qwen/Qwen4-35B-A3B"
    model_revision: str = "849378c8db0d4537b7c6731738147378729d8920"
    attn_implementation: str = "sdpa"
    gradient_checkpointing: bool = True

    # --- Surgical Language-Only LoRA (matches Halo PR #435 Qwen4 QSA + GatedDeltaNet targets) ---
    use_peft: bool = True
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    lora_target_modules: list[str] = field(
        default_factory=lambda: [
            # Sparse attention (10/40 layers); indexer.index_qk_proj intentionally excluded (zero gradient)
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            # GatedDeltaNet (30/40 layers)
            "in_proj_qkv",
            "in_proj_z",
            "in_proj_a",
            "in_proj_b",
            "out_proj",
        ]
    )

    # --- System One TemporalDecisionHead ---
    head_dim: int = 512
    head_num_heads: int = 8
    head_num_layers: int = 2
    head_mlp_ratio: float = 4.0
    head_dropout: float = 0.15
    feature_layers: list[int] = field(default_factory=lambda: [-17, -9, -1])
    use_local_conv: bool = True
    prompt_layout: str = "query_first"
    warm_start_head_dir: str | None = None
    warm_start_head_epochs: int = 12
    warm_start_head_batch_size: int = 16
    warm_start_head_lr: float = 3.0e-4

    # --- Loss & General-Check Anchor ---
    w_present: float = 1.5
    w_active_bce: float = 1.0
    w_active_dice: float = 1.2
    w_boundary: float = 0.7
    w_offset: float = 0.5
    focal_gamma: float = 1.5
    active_pos_weight: float = 1.35
    general_anchor_weight: float = 0.25
    general_anchor_every: int = 4
    general_anchor_dataset: str = "HuggingFaceH4/ultrachat_200k"
    general_anchor_split: str = "train_sft"
    general_anchor_max_rows: int = 400
    general_anchor_max_length: int = 640

    # --- Dataset & Frame Sampling ---
    train_manifest: str = ""
    val_manifest: str = ""
    frames_root: str = ""
    feature_cache_dir: str = ""
    fps: float = 1.0
    max_frames: int = 32
    max_side: int = 280
    max_train_examples: int | None = None

    # --- Optimization ---
    num_train_epochs: float = 1.0
    gradient_accumulation_steps: int = 8
    learning_rate: float = 3.0e-5
    head_learning_rate: float = 1.5e-4
    weight_decay: float = 0.01
    warmup_ratio: float = 0.08
    max_grad_norm: float = 1.0
    seed: int = 42
    logging_steps: int = 10
    eval_every_steps: int = 0
    output_dir: str = "checkpoints/qwen4-35b-a3b-temporal-s1"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_yaml_and_cli(cls, argv: list[str] | None = None) -> "TemporalDecisionTrainingConfig":
        """Parse optional positional YAML config followed by --key=value or --key value overrides."""
        args = list(sys.argv[1:] if argv is None else argv)
        data: dict[str, Any] = {}
        if args and not args[0].startswith("-"):
            cfg_path = Path(args.pop(0))
            data.update(_load_yaml_file(cfg_path))

        field_map = {f.name: f for f in fields(cls)}
        i = 0
        while i < len(args):
            tok = args[i]
            if not tok.startswith("--"):
                raise ValueError(f"Unexpected positional argument: {tok}")
            tok = tok[2:]
            if "=" in tok:
                key, raw_val = tok.split("=", 1)
                i += 1
            else:
                key = tok
                if i + 1 >= len(args):
                    raise ValueError(f"Flag --{key} requires a value")
                raw_val = args[i + 1]
                i += 2
            key = key.replace("-", "_")
            if key not in field_map:
                raise ValueError(f"Unknown config key: --{key}")
            data[key] = _coerce_cli_value(raw_val, field_map[key].default, field_map[key].type)

        valid = {k: v for k, v in data.items() if k in field_map}
        return cls(**valid)


def _load_yaml_file(path: Path) -> dict[str, Any]:
    text = path.read_text(encoding="utf-8")
    try:
        from ruamel.yaml import YAML

        loaded = YAML(typ="safe").load(text)
    except ImportError:
        import yaml  # type: ignore

        loaded = yaml.safe_load(text)
    if loaded is None:
        return {}
    if not isinstance(loaded, dict):
        raise ValueError(f"Expected YAML mapping in {path}, got {type(loaded).__name__}")
    return dict(loaded)


def _coerce_cli_value(raw: str, default: Any, type_hint: Any) -> Any:
    low = raw.strip().lower()
    if low in ("none", "null"):
        return None
    if isinstance(default, bool) or type_hint is bool or str(type_hint) == "bool":
        return low in ("true", "1", "yes")
    if isinstance(default, int) or str(type_hint) in ("int", "int | None"):
        return int(raw)
    if isinstance(default, float) or str(type_hint) in ("float", "float | None"):
        return float(raw)
    if isinstance(default, list) or "list" in str(type_hint):
        if raw.strip().startswith("["):
            return json.loads(raw)
        items = [x.strip() for x in raw.split(",") if x.strip()]
        if "int" in str(type_hint):
            return [int(x) for x in items]
        return items
    return raw
