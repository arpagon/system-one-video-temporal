"""System One video temporal event decision models for Halo Competition (Qwen4-35B-A3B)."""

from .decoder import CalibrationResult, decode_from_config, decode_intervals, fit_temperature_calibration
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
    "TemporalDecisionConfig",
    "TemporalDecisionHead",
    "TemporalDecisionLoss",
    "TemporalDecisionOutput",
    "TemporalExample",
    "TemporalSpan",
    "build_bin_targets",
    "decode_from_config",
    "decode_intervals",
    "fit_temperature_calibration",
    "normalize_spans",
]
