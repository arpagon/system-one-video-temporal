"""Canonical data contracts for System One video temporal event decisions."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True)
class TemporalSpan:
    """Half-open temporal interval [start, end) in source video seconds."""

    start: float
    end: float
    confidence: float | None = None

    def __post_init__(self) -> None:
        if self.end < self.start:
            raise ValueError(f"Invalid TemporalSpan: end ({self.end}) < start ({self.start})")

    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start)

    def to_pair(self, ndigits: int = 2) -> list[float]:
        return [round(float(self.start), ndigits), round(float(self.end), ndigits)]

    def to_dict(self, ndigits: int = 3) -> dict[str, Any]:
        out: dict[str, Any] = {
            "start": round(float(self.start), ndigits),
            "end": round(float(self.end), ndigits),
        }
        if self.confidence is not None:
            out["p"] = round(float(self.confidence), 4)
        return out


@dataclass
class TemporalDecisionOutput:
    """Typed output of a System One temporal decision pass."""

    p_present: float
    spans: list[TemporalSpan] = field(default_factory=list)
    latency_ms: float | None = None
    raw_valid: bool = True
    frame_probs: list[float] | None = None

    @property
    def is_present(self) -> bool:
        return len(self.spans) > 0

    def to_json_ranges(self, ndigits: int = 2) -> list[list[float]]:
        return [s.to_pair(ndigits=ndigits) for s in self.spans]

    def to_dict(self) -> dict[str, Any]:
        return {
            "p_present": round(float(self.p_present), 4),
            "spans": [s.to_dict() for s in self.spans],
            "ranges": self.to_json_ranges(),
            "latency_ms": None if self.latency_ms is None else round(float(self.latency_ms), 2),
            "raw_valid": self.raw_valid,
        }


@dataclass
class TemporalExample:
    """One video + event query supervision/evaluation example."""

    example_id: str
    video_id: str
    source: str
    duration: float
    query: str
    gold_spans: list[TemporalSpan]
    category: str = ""
    split: str = "train"
    kind: str = "single"  # "absent" | "single" | "multi"
    video_path: str | None = None
    frame_paths: list[str] = field(default_factory=list)
    frame_timestamps: list[float] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def is_present(self) -> bool:
        return len(self.gold_spans) > 0

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["gold_spans"] = [s.to_pair() for s in self.gold_spans]
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TemporalExample":
        raw_spans = data.get("gold_spans", [])
        spans: list[TemporalSpan] = []
        for s in raw_spans:
            if isinstance(s, dict):
                spans.append(TemporalSpan(float(s["start"]), float(s["end"]), s.get("p")))
            else:
                spans.append(TemporalSpan(float(s[0]), float(s[1])))
        spans = normalize_spans(spans, duration=float(data["duration"]))
        kind = data.get("kind")
        if not kind:
            kind = "absent" if len(spans) == 0 else ("single" if len(spans) == 1 else "multi")
        return cls(
            example_id=str(data["example_id"]),
            video_id=str(data["video_id"]),
            source=str(data.get("source", "unknown")),
            duration=float(data["duration"]),
            query=str(data["query"]),
            gold_spans=spans,
            category=str(data.get("category", "")),
            split=str(data.get("split", "train")),
            kind=kind,
            video_path=data.get("video_path"),
            frame_paths=list(data.get("frame_paths") or []),
            frame_timestamps=[float(t) for t in (data.get("frame_timestamps") or [])],
            metadata=dict(data.get("metadata") or {}),
        )


def normalize_spans(
    spans: list[TemporalSpan],
    *,
    duration: float | None = None,
    merge_gap: float = 0.0,
    min_duration: float = 1e-3,
) -> list[TemporalSpan]:
    """Clamp to [0, duration], drop degenerate spans, sort, and merge overlaps (or gaps <= merge_gap)."""
    cleaned: list[TemporalSpan] = []
    for sp in spans:
        s = max(0.0, float(sp.start))
        e = float(sp.end)
        if duration is not None:
            s = min(s, duration)
            e = min(e, duration)
        if e - s >= min_duration:
            cleaned.append(TemporalSpan(s, e, sp.confidence))
    if not cleaned:
        return []
    cleaned.sort(key=lambda x: (x.start, x.end))
    merged: list[TemporalSpan] = [cleaned[0]]
    for cur in cleaned[1:]:
        prev = merged[-1]
        if cur.start <= prev.end + merge_gap:
            conf = prev.confidence
            if prev.confidence is not None and cur.confidence is not None:
                # Duration-weighted average confidence on merge
                w1, w2 = max(prev.duration, 1e-6), max(cur.duration, 1e-6)
                conf = (prev.confidence * w1 + cur.confidence * w2) / (w1 + w2)
            elif cur.confidence is not None:
                conf = cur.confidence
            merged[-1] = TemporalSpan(prev.start, max(prev.end, cur.end), conf)
        else:
            merged.append(cur)
    return merged
