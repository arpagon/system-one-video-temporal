"""Deterministic hysteresis/boundary interval decoder and post-hoc temperature calibration."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from scipy.optimize import minimize

from .head import TemporalDecisionConfig
from .schema import TemporalDecisionOutput, TemporalSpan, normalize_spans


def _estimate_dt(timestamps: np.ndarray) -> float:
    if len(timestamps) <= 1:
        return 1.0
    diffs = np.diff(timestamps)
    diffs = diffs[diffs > 1e-4]
    return float(np.median(diffs)) if len(diffs) > 0 else 1.0


def decode_intervals(
    p_present: float,
    p_active: np.ndarray | list[float],
    timestamps: np.ndarray | list[float],
    duration: float,
    *,
    p_start: np.ndarray | list[float] | None = None,
    p_end: np.ndarray | list[float] | None = None,
    boundary_offsets: np.ndarray | None = None,
    present_threshold: float = 0.5,
    high_threshold: float = 0.5,
    low_threshold: float = 0.3,
    split_boundary_threshold: float = 0.55,
    min_gap_s: float = 0.5,
    min_duration_s: float = 0.5,
    latency_ms: float | None = None,
) -> TemporalDecisionOutput:
    """Convert calibrated per-bin probabilities into ordered, non-overlapping TemporalSpans.

    Steps:
      1. Global abstention gate: if p_present < present_threshold -> return [].
      2. Hysteresis segmentation on p_active: a segment stays active while >= low_threshold
         and is kept only if its peak >= high_threshold.
      3. Back-to-back split: inside a long active run, if bin k has strong p_end AND bin k+1
         has strong p_start (both >= split_boundary_threshold) with a local dip in p_active,
         split into separate occurrences.
      4. Refine start/end with bin half-width + optional sub-bin boundary offsets.
      5. Compute per-span calibrated confidence = p_present * mean(p_active[span]).
    """
    p_pres = float(np.clip(p_present, 0.0, 1.0))
    act = np.asarray(p_active, dtype=np.float64)
    ts = np.asarray(timestamps, dtype=np.float64)
    if len(act) == 0 or len(ts) == 0 or p_pres < present_threshold:
        return TemporalDecisionOutput(
            p_present=p_pres,
            spans=[],
            latency_ms=latency_ms,
            raw_valid=True,
            frame_probs=act.tolist(),
        )

    dt = _estimate_dt(ts)
    half = 0.5 * dt
    ps = None if p_start is None else np.asarray(p_start, dtype=np.float64)
    pe = None if p_end is None else np.asarray(p_end, dtype=np.float64)
    offs = None if boundary_offsets is None else np.asarray(boundary_offsets, dtype=np.float64)

    # Step 2: Hysteresis contiguous regions where p_active >= low_threshold
    raw_runs: list[tuple[int, int]] = []
    i = 0
    n = len(act)
    while i < n:
        if act[i] >= low_threshold:
            j = i
            while j + 1 < n and act[j + 1] >= low_threshold:
                j += 1
            if float(np.max(act[i : j + 1])) >= high_threshold:
                raw_runs.append((i, j))
            i = j + 1
        else:
            i += 1

    # Step 3: Split adjacent repeated events when boundary heads signal an end->start seam
    split_runs: list[tuple[int, int]] = []
    for lo, hi in raw_runs:
        if ps is None or pe is None or hi - lo < 2:
            split_runs.append((lo, hi))
            continue
        cur_lo = lo
        for k in range(lo, hi):
            # Split between k and k+1 if end peak at k & start peak at k+1
            if pe[k] >= split_boundary_threshold and ps[k + 1] >= split_boundary_threshold:
                if float(np.max(act[cur_lo : k + 1])) >= high_threshold:
                    split_runs.append((cur_lo, k))
                cur_lo = k + 1
        if cur_lo <= hi and float(np.max(act[cur_lo : hi + 1])) >= high_threshold:
            split_runs.append((cur_lo, hi))

    # Step 4 & 5: Convert index runs into seconds + calibrated span confidence
    spans: list[TemporalSpan] = []
    for lo, hi in split_runs:
        if offs is not None and offs.shape[0] == n:
            start_s = float(ts[lo] + offs[lo, 0] * dt)
            end_s = float(ts[hi] + offs[hi, 1] * dt)
            # Ensure offset refinement never collapses a valid single-bin detection below half-bin
            if end_s <= start_s:
                start_s = float(ts[lo] - half)
                end_s = float(ts[hi] + half)
        else:
            start_s = float(ts[lo] - half)
            end_s = float(ts[hi] + half)

        start_s = max(0.0, min(duration, start_s))
        end_s = max(0.0, min(duration, end_s))
        if end_s - start_s < min_duration_s:
            # Expand symmetrically around bin center if a true single-frame event is narrower than min_duration_s
            center = 0.5 * (start_s + end_s)
            start_s = max(0.0, center - 0.5 * min_duration_s)
            end_s = min(duration, center + 0.5 * min_duration_s)
        if end_s <= start_s:
            continue

        mean_act = float(np.mean(act[lo : hi + 1]))
        conf = float(np.clip(p_pres * mean_act, 0.0, 1.0))
        spans.append(TemporalSpan(start=start_s, end=end_s, confidence=conf))

    spans = normalize_spans(spans, duration=duration, merge_gap=min_gap_s, min_duration=min_duration_s)
    return TemporalDecisionOutput(
        p_present=p_pres,
        spans=spans,
        latency_ms=latency_ms,
        raw_valid=True,
        frame_probs=act.tolist(),
    )


def decode_from_config(
    probs: dict[str, torch.Tensor],
    timestamps: np.ndarray | list[float],
    duration: float,
    config: TemporalDecisionConfig,
    *,
    batch_index: int = 0,
    valid_frames: int | None = None,
    latency_ms: float | None = None,
) -> TemporalDecisionOutput:
    """Convenience wrapper decoding one batch item directly from TemporalDecisionHead probabilities."""
    p_pres = float(probs["p_present"][batch_index].detach().cpu().item())
    n = len(timestamps) if valid_frames is None else valid_frames
    p_act = probs["p_active"][batch_index, :n].detach().cpu().numpy()
    p_st = probs["p_start"][batch_index, :n].detach().cpu().numpy()
    p_en = probs["p_end"][batch_index, :n].detach().cpu().numpy()
    offs = (
        probs["boundary_offsets"][batch_index, :n].detach().cpu().numpy()
        if "boundary_offsets" in probs
        else None
    )
    return decode_intervals(
        p_present=p_pres,
        p_active=p_act,
        timestamps=np.asarray(timestamps[:n], dtype=np.float64),
        duration=duration,
        p_start=p_st,
        p_end=p_en,
        boundary_offsets=offs,
        present_threshold=config.present_threshold,
        high_threshold=config.active_high_threshold,
        low_threshold=config.active_low_threshold,
        split_boundary_threshold=config.split_boundary_threshold,
        min_gap_s=config.min_gap_s,
        min_duration_s=config.min_duration_s,
        latency_ms=latency_ms,
    )


@dataclass
class CalibrationResult:
    temperature_present: float
    temperature_active: float
    temperature_boundary: float
    nll_present_before: float
    nll_present_after: float
    nll_active_before: float
    nll_active_after: float


def _fit_scalar_temperature(logits: np.ndarray, targets: np.ndarray) -> tuple[float, float, float]:
    """Minimize binary cross-entropy NLL with respect to scalar temperature T > 0."""
    z = np.asarray(logits, dtype=np.float64).reshape(-1)
    y = np.asarray(targets, dtype=np.float64).reshape(-1)
    if z.size == 0:
        return 1.0, 0.0, 0.0

    def nll_of(log_t: float) -> float:
        t = float(np.exp(np.clip(log_t, -4.0, 4.0)))
        scaled = z / t
        # Numerically stable BCE: max(s, 0) - s*y + log(1 + exp(-|s|))
        loss = np.maximum(scaled, 0.0) - scaled * y + np.log1p(np.exp(-np.abs(scaled)))
        return float(np.mean(loss))

    before = nll_of(0.0)
    res = minimize(lambda x: nll_of(float(x[0])), x0=np.array([0.0]), method="BFGS")
    opt_t = float(np.exp(np.clip(float(res.x[0]), -4.0, 4.0)))
    after = nll_of(float(res.x[0]))
    return opt_t, before, after


def fit_temperature_calibration(
    present_logits: np.ndarray,
    present_targets: np.ndarray,
    active_logits: np.ndarray,
    active_targets: np.ndarray,
    boundary_logits: np.ndarray | None = None,
    boundary_targets: np.ndarray | None = None,
) -> CalibrationResult:
    """Fit post-hoc temperatures on validation split (Decisio / JevBench style)."""
    t_pres, nll_p0, nll_p1 = _fit_scalar_temperature(present_logits, present_targets)
    t_act, nll_a0, nll_a1 = _fit_scalar_temperature(active_logits, active_targets)
    if boundary_logits is not None and boundary_targets is not None and len(boundary_logits) > 0:
        t_bnd, _, _ = _fit_scalar_temperature(boundary_logits, boundary_targets)
    else:
        t_bnd = 1.0
    return CalibrationResult(
        temperature_present=t_pres,
        temperature_active=t_act,
        temperature_boundary=t_bnd,
        nll_present_before=nll_p0,
        nll_present_after=nll_p1,
        nll_active_before=nll_a0,
        nll_active_after=nll_a1,
    )
