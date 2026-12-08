"""Evaluation metrics for System One video temporal event decisions.

Measures accuracy, multi-occurrence recall, calibrated abstention, boundary error,
JevBench-style calibration (Brier / ECE), schema validity, and latency in one unified suite.
"""

from __future__ import annotations

import json
import re
from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment

from .schema import TemporalDecisionOutput, TemporalExample, TemporalSpan, normalize_spans


def temporal_iou(a: TemporalSpan, b: TemporalSpan) -> float:
    inter = max(0.0, min(a.end, b.end) - max(a.start, b.start))
    union = (a.end - a.start) + (b.end - b.start) - inter
    if union <= 0.0:
        return 0.0
    return inter / union


def match_spans(
    preds: list[TemporalSpan],
    golds: list[TemporalSpan],
    iou_threshold: float,
) -> list[tuple[int, int, float]]:
    """Exact maximum one-to-one bipartite matching maximizing matched count then total tIoU."""
    if not preds or not golds:
        return []
    n_p, n_g = len(preds), len(golds)
    iou_mat = np.zeros((n_p, n_g), dtype=np.float64)
    for i, p in enumerate(preds):
        for j, g in enumerate(golds):
            iou_mat[i, j] = temporal_iou(p, g)

    # Reward every valid match (>= threshold) with 10.0 + iou so cardinality dominates tie-breaks.
    score_mat = np.where(iou_mat >= iou_threshold, 10.0 + iou_mat, 0.0)
    row_ind, col_ind = linear_sum_assignment(-score_mat)
    matches: list[tuple[int, int, float]] = []
    for i, j in zip(row_ind.tolist(), col_ind.tolist()):
        if iou_mat[i, j] >= iou_threshold:
            matches.append((i, j, float(iou_mat[i, j])))
    return matches


def compute_brier(probs: np.ndarray, labels: np.ndarray) -> float:
    if len(probs) == 0:
        return 0.0
    p = np.clip(np.asarray(probs, dtype=np.float64), 0.0, 1.0)
    y = np.asarray(labels, dtype=np.float64)
    return float(np.mean((p - y) ** 2))


def compute_ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 10) -> float:
    """Expected Calibration Error with equal-width bins in [0, 1]."""
    if len(probs) == 0:
        return 0.0
    p = np.clip(np.asarray(probs, dtype=np.float64), 0.0, 1.0)
    y = np.asarray(labels, dtype=np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(p)
    for b in range(n_bins):
        lo, hi = edges[b], edges[b + 1]
        if b == n_bins - 1:
            mask = (p >= lo) & (p <= hi)
        else:
            mask = (p >= lo) & (p < hi)
        cnt = int(np.sum(mask))
        if cnt > 0:
            avg_conf = float(np.mean(p[mask]))
            avg_acc = float(np.mean(y[mask]))
            ece += (cnt / n) * abs(avg_acc - avg_conf)
    return float(ece)


def _prf(tp: int, fp: int, fn: int) -> dict[str, float]:
    prec = tp / (tp + fp) if (tp + fp) > 0 else (1.0 if fn == 0 else 0.0)
    rec = tp / (tp + fn) if (tp + fn) > 0 else (1.0 if fp == 0 else 0.0)
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return {"precision": round(prec, 4), "recall": round(rec, 4), "f1": round(f1, 4), "tp": tp, "fp": fp, "fn": fn}


def evaluate_predictions(
    examples: list[TemporalExample],
    predictions: list[TemporalDecisionOutput],
    *,
    iou_thresholds: tuple[float, ...] = (0.3, 0.5, 0.7),
) -> dict[str, Any]:
    """Compute complete temporal grounding + abstention + calibration + latency report."""
    if len(examples) != len(predictions):
        raise ValueError(f"Mismatched counts: {len(examples)} examples vs {len(predictions)} predictions")
    if not examples:
        return {"count": 0}

    counts = {thr: {"tp": 0, "fp": 0, "fn": 0} for thr in iou_thresholds}
    slice_counts = {
        kind: {thr: {"tp": 0, "fp": 0, "fn": 0} for thr in iou_thresholds} for kind in ("single", "multi", "absent")
    }
    domain_counts: dict[str, dict[float, dict[str, int]]] = {}
    domain_example_counts: dict[str, int] = {}

    r1_hits = {thr: 0 for thr in iou_thresholds}
    n_pos_examples = 0
    n_absent_examples = 0
    absent_fp_examples = 0
    absent_fp_intervals = 0
    absent_video_seconds = 0.0

    matched_ious_05: list[float] = []
    boundary_errors_05: list[float] = []

    pres_probs: list[float] = []
    pres_labels: list[float] = []
    span_probs_05: list[float] = []
    span_matched_05: list[float] = []

    raw_valid_count = 0
    latencies: list[float] = []

    for ex, pred in zip(examples, predictions):
        golds = normalize_spans(ex.gold_spans, duration=ex.duration)
        preds = normalize_spans(pred.spans, duration=ex.duration)

        if pred.raw_valid:
            raw_valid_count += 1
        if pred.latency_ms is not None:
            latencies.append(float(pred.latency_ms))

        is_pos = len(golds) > 0
        pres_probs.append(float(np.clip(pred.p_present, 0.0, 1.0)))
        pres_labels.append(1.0 if is_pos else 0.0)

        kind = "absent" if not is_pos else ("single" if len(golds) == 1 else "multi")
        if is_pos:
            n_pos_examples += 1
        else:
            n_absent_examples += 1
            absent_video_seconds += max(ex.duration, 0.0)
            if len(preds) > 0:
                absent_fp_examples += 1
                absent_fp_intervals += len(preds)

        domain = (ex.category or ex.source or "unknown").strip() or "unknown"
        if domain not in domain_counts:
            domain_counts[domain] = {thr: {"tp": 0, "fp": 0, "fn": 0} for thr in iou_thresholds}
            domain_example_counts[domain] = 0
        domain_example_counts[domain] += 1

        for thr in iou_thresholds:
            matches = match_spans(preds, golds, thr)
            tp = len(matches)
            fp = len(preds) - tp
            fn = len(golds) - tp
            counts[thr]["tp"] += tp
            counts[thr]["fp"] += fp
            counts[thr]["fn"] += fn
            slice_counts[kind][thr]["tp"] += tp
            slice_counts[kind][thr]["fp"] += fp
            slice_counts[kind][thr]["fn"] += fn
            domain_counts[domain][thr]["tp"] += tp
            domain_counts[domain][thr]["fp"] += fp
            domain_counts[domain][thr]["fn"] += fn

            if is_pos and preds:
                # Top-1 prediction ranked by confidence (or first interval if unranked)
                top1 = max(preds, key=lambda s: -1.0 if s.confidence is None else s.confidence)
                if max(temporal_iou(top1, g) for g in golds) >= thr:
                    r1_hits[thr] += 1

            if abs(thr - 0.5) < 1e-9:
                matched_pred_indices = {pi for pi, _, _ in matches}
                for pi, gi, iou_val in matches:
                    matched_ious_05.append(iou_val)
                    boundary_errors_05.append(abs(preds[pi].start - golds[gi].start))
                    boundary_errors_05.append(abs(preds[pi].end - golds[gi].end))
                for pi, pspan in enumerate(preds):
                    if pspan.confidence is not None:
                        span_probs_05.append(float(np.clip(pspan.confidence, 0.0, 1.0)))
                        span_matched_05.append(1.0 if pi in matched_pred_indices else 0.0)

    event_metrics = {f"iou_{thr:.1f}": _prf(**counts[thr]) for thr in iou_thresholds}
    by_kind = {
        kind: {f"iou_{thr:.1f}": _prf(**slice_counts[kind][thr]) for thr in iou_thresholds}
        for kind in ("single", "multi", "absent")
    }
    by_domain = {
        dom: {
            "count": domain_example_counts[dom],
            **{f"iou_{thr:.1f}": _prf(**domain_counts[dom][thr]) for thr in iou_thresholds},
        }
        for dom in sorted(domain_counts)
    }
    r1_metrics = {
        f"r1_at_{thr:.1f}": round(r1_hits[thr] / max(n_pos_examples, 1), 4) for thr in iou_thresholds
    }

    absent_fpr = absent_fp_examples / n_absent_examples if n_absent_examples > 0 else 0.0
    absent_fp_per_hour = (
        absent_fp_intervals / (absent_video_seconds / 3600.0) if absent_video_seconds > 0.0 else 0.0
    )

    pres_preds_bin = [1.0 if p >= 0.5 else 0.0 for p in pres_probs]
    pres_acc = float(np.mean([a == b for a, b in zip(pres_preds_bin, pres_labels)])) if pres_labels else 0.0

    report: dict[str, Any] = {
        "count": len(examples),
        "counts_by_kind": {
            "positive": n_pos_examples,
            "absent": n_absent_examples,
            "single": sum(1 for ex in examples if len(ex.gold_spans) == 1),
            "multi": sum(1 for ex in examples if len(ex.gold_spans) > 1),
        },
        "event_micro": event_metrics,
        "by_kind": by_kind,
        "by_domain": by_domain,
        "positive_r1": r1_metrics,
        "abstention": {
            "absent_fp_rate": round(absent_fpr, 4),
            "absent_accuracy": round(1.0 - absent_fpr, 4),
            "fp_intervals_per_video_hour": round(absent_fp_per_hour, 2),
        },
        "boundary_at_0.5": {
            "mean_matched_iou": round(float(np.mean(matched_ious_05)), 4) if matched_ious_05 else 0.0,
            "median_abs_err_s": round(float(np.median(boundary_errors_05)), 3) if boundary_errors_05 else None,
            "p90_abs_err_s": round(float(np.percentile(boundary_errors_05, 90)), 3) if boundary_errors_05 else None,
        },
        "calibration": {
            "presence_accuracy": round(pres_acc, 4),
            "presence_brier": round(compute_brier(np.asarray(pres_probs), np.asarray(pres_labels)), 4),
            "presence_ece": round(compute_ece(np.asarray(pres_probs), np.asarray(pres_labels)), 4),
            "span_0.5_brier": round(compute_brier(np.asarray(span_probs_05), np.asarray(span_matched_05)), 4)
            if span_probs_05
            else None,
            "span_0.5_ece": round(compute_ece(np.asarray(span_probs_05), np.asarray(span_matched_05)), 4)
            if span_probs_05
            else None,
        },
        "operational": {
            "raw_valid_rate": round(raw_valid_count / len(examples), 4),
            "latency_mean_ms": round(float(np.mean(latencies)), 2) if latencies else None,
            "latency_p50_ms": round(float(np.percentile(latencies, 50)), 2) if latencies else None,
            "latency_p95_ms": round(float(np.percentile(latencies, 95)), 2) if latencies else None,
        },
    }
    return report


_JSON_ARRAY_RE = re.compile(r"\[[\s\S]*\]")


def parse_generative_ranges(
    raw_text: str,
    duration: float,
    *,
    latency_ms: float | None = None,
    p_present: float | None = None,
) -> TemporalDecisionOutput:
    """Parse strict JSON interval arrays (e.g. [[3.5, 6.0], [12.0, 15.5]] or []) from generative baselines."""
    text = raw_text.strip()
    # Strip optional YES/NO prefix if present (Opción 2 compatibility)
    if text.upper().startswith("NO"):
        return TemporalDecisionOutput(
            p_present=0.0 if p_present is None else p_present,
            spans=[],
            latency_ms=latency_ms,
            raw_valid=True,
        )
    if text.upper().startswith("YES"):
        text = text[3:].lstrip(": \n\t")

    # Strip markdown fences if model emitted them (marks raw_valid=False unless exact JSON)
    exact_raw = True
    candidate = text
    if candidate.startswith("```"):
        exact_raw = False
        candidate = re.sub(r"^```[a-zA-Z]*\s*|\s*```$", "", candidate).strip()

    parsed: Any = None
    try:
        parsed = json.loads(candidate)
    except json.JSONDecodeError:
        exact_raw = False
        m = _JSON_ARRAY_RE.search(candidate)
        if m:
            try:
                parsed = json.loads(m.group(0))
            except json.JSONDecodeError:
                parsed = None

    if isinstance(parsed, dict) and "ranges" in parsed:
        parsed = parsed["ranges"]

    if not isinstance(parsed, list):
        return TemporalDecisionOutput(
            p_present=0.0 if p_present is None else p_present,
            spans=[],
            latency_ms=latency_ms,
            raw_valid=False,
        )

    spans: list[TemporalSpan] = []
    valid_items = True
    # Also accept a bare 2-number interval [start, end] fairly (mark exact_raw unchanged if clean JSON).
    if len(parsed) == 2 and all(isinstance(x, (int, float)) for x in parsed):
        parsed = [parsed]
    for item in parsed:
        if isinstance(item, (list, tuple)) and len(item) == 2:
            try:
                s, e = float(item[0]), float(item[1])
                if np.isfinite(s) and np.isfinite(e) and e > s:
                    spans.append(TemporalSpan(s, e, confidence=1.0 if p_present is None else p_present))
                else:
                    valid_items = False
            except (TypeError, ValueError):
                valid_items = False
        elif isinstance(item, dict) and "start" in item and "end" in item:
            try:
                s, e = float(item["start"]), float(item["end"])
                c = float(item["p"]) if "p" in item else (1.0 if p_present is None else p_present)
                if np.isfinite(s) and np.isfinite(e) and e > s:
                    spans.append(TemporalSpan(s, e, confidence=c))
                else:
                    valid_items = False
            except (TypeError, ValueError):
                valid_items = False
        else:
            valid_items = False

    norm_spans = normalize_spans(spans, duration=duration)
    inferred_p = (1.0 if norm_spans else 0.0) if p_present is None else p_present
    return TemporalDecisionOutput(
        p_present=float(inferred_p),
        spans=norm_spans,
        latency_ms=latency_ms,
        raw_valid=exact_raw and valid_items,
    )
