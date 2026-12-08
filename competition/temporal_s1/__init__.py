"""System One video temporal event decision models for Halo Competition (Qwen4-35B-A3B)."""

from .decoder import CalibrationResult, decode_from_config, decode_intervals, fit_temperature_calibration
from .features import (
    HiddenStateTap,
    extract_multilayer_temporal_features,
    extract_temporal_features,
    resolve_backbone_module,
    resolve_language_layers,
)
from .head import (
    HEAD_CONFIG_NAME,
    HEAD_WEIGHTS_NAME,
    TemporalDecisionConfig,
    TemporalDecisionHead,
    TemporalDecisionLoss,
    build_bin_targets,
)
from .schema import TemporalDecisionOutput, TemporalExample, TemporalSpan, normalize_spans

__all__ = [
    "HEAD_CONFIG_NAME",
    "HEAD_WEIGHTS_NAME",
    "CalibrationResult",
    "HiddenStateTap",
    "TemporalDecisionConfig",
    "TemporalDecisionHead",
    "TemporalDecisionLoss",
    "TemporalDecisionOutput",
    "TemporalExample",
    "TemporalSpan",
    "build_bin_targets",
    "decode_from_config",
    "decode_intervals",
    "extract_multilayer_temporal_features",
    "extract_temporal_features",
    "fit_temperature_calibration",
    "normalize_spans",
    "resolve_backbone_module",
    "resolve_language_layers",
]
