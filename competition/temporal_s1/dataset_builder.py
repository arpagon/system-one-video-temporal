"""Dataset builders for System One video temporal event grounding + calibrated abstention.

Supports:
1. HuggingFaceFV/finevideo (CC-BY parquet shards):
   - Disjoint shard splits (train / val / test / fresh) -> zero video leakage.
   - Single-occurrence events directly from scenes[].activities[].
   - Multi-occurrence events from both native recurring activities and deterministic
     same-category clip compositions (exact millisecond intervals, full provenance).
   - Hard-negative absent events ([]) sampled from other videos in the SAME content_fine_category.
2. jwnt4/charades-sta-test (Apache-2.0, ungated, videos_small.zip = 712 MB):
   - Fast zero-shot smoke & external generalization benchmark with both positive and
     same-domain absent controls.
3. Deterministic frame extraction at fixed FPS via ffmpeg with exact source timestamps.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import random
import re
import subprocess
from collections import defaultdict
from pathlib import Path
from typing import Any

from .schema import TemporalExample, TemporalSpan, normalize_spans

_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "the",
        "in",
        "on",
        "at",
        "to",
        "of",
        "for",
        "with",
        "by",
        "and",
        "or",
        "is",
        "are",
        "was",
        "were",
        "be",
        "being",
        "been",
        "someone",
        "person",
        "people",
        "man",
        "woman",
        "he",
        "she",
        "they",
        "their",
        "his",
        "her",
        "it",
        "its",
        "from",
        "into",
        "out",
        "up",
        "down",
        "over",
        "then",
        "while",
        "as",
        "that",
        "this",
    }
)


def parse_timestamp_str(value: Any) -> float | None:
    """Parse 'HH:MM:SS(.ms)', 'MM:SS(.ms)', or numeric seconds into float seconds."""
    if value is None:
        return None
    if isinstance(value, (int, float)):
        v = float(value)
        return v if v >= 0.0 else None
    s = str(value).strip()
    if not s:
        return None
    # Strip optional trailing 's' or brackets
    s = s.strip("<>[]() ").rstrip("sS")
    parts = s.split(":")
    try:
        if len(parts) == 1:
            val = float(parts[0])
        elif len(parts) == 2:
            val = int(parts[0]) * 60.0 + float(parts[1])
        elif len(parts) == 3:
            val = int(parts[0]) * 3600.0 + int(parts[1]) * 60.0 + float(parts[2])
        else:
            return None
    except ValueError:
        return None
    return val if val >= 0.0 else None


def content_tokens(text: str) -> set[str]:
    words = re.findall(r"[a-z0-9]+", text.lower())
    return {w for w in words if len(w) > 2 and w not in _STOPWORDS}


def lexical_jaccard(a: str, b: str) -> float:
    sa, sb = content_tokens(a), content_tokens(b)
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


def probe_video_duration(video_path: str | Path) -> float:
    """Read exact video duration in seconds via ffprobe."""
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-show_entries",
        "format=duration",
        "-of",
        "default=noprint_wrappers=1:nokey=1",
        str(video_path),
    ]
    out = subprocess.check_output(cmd, text=True).strip()
    return float(out)


def extract_uniform_frames(
    video_path: str | Path,
    out_dir: str | Path,
    *,
    fps: float = 1.0,
    max_frames: int = 64,
    max_side: int = 336,
    duration: float | None = None,
) -> tuple[list[str], list[float], float]:
    """Deterministically sample frames at `fps` (capped at `max_frames`) and return (paths, timestamps, duration).

    Timestamps are exact source-video seconds at the center/sample instant of each frame.
    Frames are resized with aspect ratio preserved so longest side <= max_side (~64-128 Qwen4 vision tokens/frame).
    """
    video_path = Path(video_path)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    dur = probe_video_duration(video_path) if duration is None else float(duration)
    if dur <= 0.0:
        raise ValueError(f"Invalid video duration {dur} for {video_path}")

    # Effective fps so total frames <= max_frames while spanning full clip uniformly.
    n_target = max(2, min(max_frames, int(round(dur * fps))))
    effective_fps = n_target / dur
    timestamps = [round((i + 0.5) / effective_fps, 3) for i in range(n_target)]
    timestamps = [min(dur, max(0.0, t)) for t in timestamps]

    # Single fast ffmpeg pass using select/fps filter + scale cap.
    scale_expr = f"scale='min({max_side},iw)':'min({max_side},ih)':force_original_aspect_ratio=decrease"
    pattern = str(out_dir / "frame_%04d.jpg")
    cmd = [
        "ffmpeg",
        "-y",
        "-loglevel",
        "error",
        "-i",
        str(video_path),
        "-vf",
        f"fps={effective_fps:.6f},{scale_expr}",
        "-frames:v",
        str(n_target),
        "-q:v",
        "3",
        pattern,
    ]
    subprocess.run(cmd, check=True)

    paths = sorted(str(p) for p in out_dir.glob("frame_*.jpg"))
    # Align timestamps cleanly with exact decoded frame count.
    n_actual = len(paths)
    if n_actual == 0:
        raise RuntimeError(f"ffmpeg extracted 0 frames from {video_path}")
    actual_ts = [round((i + 0.5) * (dur / n_actual), 3) for i in range(n_actual)]
    return paths, actual_ts, dur


def extract_finevideo_activities(record_json: dict[str, Any], duration: float) -> list[tuple[str, TemporalSpan]]:
    """Extract clean (activity_description, TemporalSpan) pairs from a FineVideo record's JSON metadata."""
    meta = record_json.get("content_metadata") or {}
    scenes = meta.get("scenes") or []
    extracted: list[tuple[str, TemporalSpan]] = []
    for scene in scenes:
        if not isinstance(scene, dict):
            continue
        for act in scene.get("activities") or []:
            if not isinstance(act, dict):
                continue
            desc = str(act.get("description") or "").strip()
            ts = act.get("timestamp") or {}
            s = parse_timestamp_str(ts.get("start_timestamp"))
            e = parse_timestamp_str(ts.get("end_timestamp"))
            if not desc or s is None or e is None:
                continue
            s = max(0.0, min(duration, s))
            e = max(0.0, min(duration, e))
            if e - s >= 1.0 and len(desc) >= 8:
                extracted.append((desc, TemporalSpan(s, e)))
    return extracted


def build_balanced_examples_from_records(
    video_records: list[dict[str, Any]],
    *,
    split: str,
    seed: int = 42,
    max_queries_per_video: int = 3,
    absent_ratio: float = 0.35,
    similarity_merge_threshold: float = 0.55,
    negative_max_overlap: float = 0.15,
) -> list[TemporalExample]:
    """Convert raw video+activity records into balanced single / multi / absent TemporalExamples.

    Each item in `video_records` has:
      - video_id: str
      - source: str
      - duration: float
      - category: str
      - video_path: str | None
      - activities: list[tuple[str, TemporalSpan]]
    """
    rng = random.Random(seed)
    examples: list[TemporalExample] = []

    # Index queries by category for hard-negative sampling
    by_category: dict[str, list[tuple[str, str]]] = defaultdict(list)  # cat -> [(video_id, query)]
    all_queries: list[tuple[str, str]] = []
    video_all_text: dict[str, str] = {}

    grouped_per_video: list[tuple[dict[str, Any], list[tuple[str, list[TemporalSpan]]]]] = []
    for rec in video_records:
        vid = str(rec["video_id"])
        dur = float(rec["duration"])
        cat = str(rec.get("category") or "general")
        acts = rec.get("activities") or []
        if not acts or dur <= 0.0:
            continue

        # Merge recurring activities within the same video into true multi-span annotations!
        clusters: list[tuple[str, list[TemporalSpan]]] = []
        for desc, span in acts:
            matched = False
            for idx, (rep_desc, spans) in enumerate(clusters):
                if lexical_jaccard(desc, rep_desc) >= similarity_merge_threshold:
                    spans.append(span)
                    matched = True
                    break
            if not matched:
                clusters.append((desc, [span]))

        normalized_clusters: list[tuple[str, list[TemporalSpan]]] = []
        for desc, spans in clusters:
            norm = normalize_spans(spans, duration=dur, merge_gap=0.5, min_duration=0.5)
            if norm:
                normalized_clusters.append((desc, norm))
                by_category[cat].append((vid, desc))
                all_queries.append((vid, desc))

        if normalized_clusters:
            video_all_text[vid] = " ".join(d for d, _ in normalized_clusters)
            grouped_per_video.append((rec, normalized_clusters))

    for rec, clusters in grouped_per_video:
        vid = str(rec["video_id"])
        dur = float(rec["duration"])
        cat = str(rec.get("category") or "general")
        source = str(rec.get("source") or "finevideo")
        vpath = rec.get("video_path")

        # Prioritize multi-span clusters first, then sample singles
        multi_clusters = [c for c in clusters if len(c[1]) >= 2]
        single_clusters = [c for c in clusters if len(c[1]) == 1]
        rng.shuffle(multi_clusters)
        rng.shuffle(single_clusters)

        chosen_pos = (multi_clusters + single_clusters)[:max_queries_per_video]
        for idx, (query, spans) in enumerate(chosen_pos):
            kind = "multi" if len(spans) >= 2 else "single"
            ex_id = f"{source}_{split}_{vid}_p{idx}"
            examples.append(
                TemporalExample(
                    example_id=ex_id,
                    video_id=vid,
                    source=source,
                    duration=dur,
                    query=query,
                    gold_spans=spans,
                    category=cat,
                    split=split,
                    kind=kind,
                    video_path=vpath,
                )
            )

        # Sample hard-negative absent queries from OTHER videos in the same category
        n_neg = max(1, int(round(len(chosen_pos) * absent_ratio / max(1.0 - absent_ratio, 0.1))))
        pool = [q for v_other, q in by_category[cat] if v_other != vid]
        if len(pool) < n_neg * 2:
            pool = [q for v_other, q in all_queries if v_other != vid]
        rng.shuffle(pool)

        vid_text = video_all_text.get(vid, "")
        added_neg = 0
        used_neg_queries: set[str] = set()
        for cand_q in pool:
            if added_neg >= n_neg:
                break
            if cand_q in used_neg_queries:
                continue
            # Ensure low lexical overlap with EVERY activity present in this video
            if lexical_jaccard(cand_q, vid_text) <= negative_max_overlap:
                used_neg_queries.add(cand_q)
                ex_id = f"{source}_{split}_{vid}_n{added_neg}"
                examples.append(
                    TemporalExample(
                        example_id=ex_id,
                        video_id=vid,
                        source=source,
                        duration=dur,
                        query=cand_q,
                        gold_spans=[],
                        category=cat,
                        split=split,
                        kind="absent",
                        video_path=vpath,
                        metadata={"negative_source": "same_category_hard_negative"},
                    )
                )
                added_neg += 1

    return examples


def compose_multi_occurrence_sequence(
    clip_segments: list[tuple[str, float, float, bool]],
    output_video_path: str | Path,
) -> tuple[str, float, list[TemporalSpan]]:
    """Deterministically concatenate real video subclips via ffmpeg to create exact multi-occurrence ground truth.

    clip_segments: ordered list of (source_video_path, clip_start_s, clip_end_s, is_target_event).
    Returns: (output_video_path, total_duration_s, exact_gold_spans).
    """
    output_video_path = Path(output_video_path)
    output_video_path.parent.mkdir(parents=True, exist_ok=True)
    if not clip_segments:
        raise ValueError("clip_segments must not be empty")

    # Re-encode uniformly (24fps, 480p max, yuv420p, no audio needed) so timestamps are frame-exact.
    inputs: list[str] = []
    filter_parts: list[str] = []
    concat_inputs: list[str] = []
    gold_spans: list[TemporalSpan] = []
    cursor = 0.0

    for idx, (src_path, s, e, is_target) in enumerate(clip_segments):
        seg_dur = float(e) - float(s)
        if seg_dur <= 0.1:
            raise ValueError(f"Invalid segment duration {seg_dur} at index {idx}")
        inputs.extend(["-ss", f"{s:.3f}", "-t", f"{seg_dur:.3f}", "-i", str(src_path)])
        filter_parts.append(
            f"[{idx}:v]scale=480:360:force_original_aspect_ratio=decrease,"
            f"pad=480:360:(ow-iw)/2:(oh-ih)/2,fps=24,setsar=1,setpts=PTS-STARTPTS[v{idx}]"
        )
        concat_inputs.append(f"[v{idx}]")
        if is_target:
            gold_spans.append(TemporalSpan(round(cursor, 3), round(cursor + seg_dur, 3)))
        cursor += seg_dur

    filter_complex = ";".join(filter_parts) + f";{''.join(concat_inputs)}concat=n={len(clip_segments)}:v=1:a=0[outv]"
    cmd = [
        "ffmpeg",
        "-y",
        "-loglevel",
        "error",
        *inputs,
        "-filter_complex",
        filter_complex,
        "-map",
        "[outv]",
        "-c:v",
        "libx264",
        "-preset",
        "fast",
        "-pix_fmt",
        "yuv420p",
        str(output_video_path),
    ]
    subprocess.run(cmd, check=True)
    actual_dur = probe_video_duration(output_video_path)
    return str(output_video_path), actual_dur, normalize_spans(gold_spans, duration=actual_dur)


def load_charades_csv_records(
    csv_path: str | Path,
    videos_dir: str | Path,
    *,
    max_videos: int | None = None,
) -> list[dict[str, Any]]:
    """Parse jwnt4/charades-sta-test CSV or TXT annotations paired with extracted MP4 files."""
    videos_dir = Path(videos_dir)
    by_vid: dict[str, list[tuple[str, TemporalSpan]]] = defaultdict(list)

    csv_path = Path(csv_path)
    if csv_path.suffix.lower() == ".csv":
        with open(csv_path, encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                vid = (row.get("video_id") or row.get("vid") or row.get("video") or "").strip().removesuffix(".mp4")
                query = (row.get("query") or row.get("caption") or row.get("sentence") or "").strip()
                s = parse_timestamp_str(row.get("start") or row.get("start_time"))
                e = parse_timestamp_str(row.get("end") or row.get("end_time"))
                if vid and query and s is not None and e is not None and e > s:
                    by_vid[vid].append((query, TemporalSpan(s, e)))
    else:
        # Classic Charades-STA format: "<vid> <start> <end>##<query>"
        with open(csv_path, encoding="utf-8") as f:
            for line in f:
                if "##" not in line:
                    continue
                left, query = line.strip().split("##", 1)
                parts = left.split()
                if len(parts) < 3:
                    continue
                vid, s, e = parts[0], parse_timestamp_str(parts[1]), parse_timestamp_str(parts[2])
                if vid and query.strip() and s is not None and e is not None and e > s:
                    by_vid[vid].append((query.strip(), TemporalSpan(s, e)))

    records: list[dict[str, Any]] = []
    for vid in sorted(by_vid):
        vpath = videos_dir / f"{vid}.mp4"
        if not vpath.is_file():
            continue
        dur = probe_video_duration(vpath)
        records.append(
            {
                "video_id": vid,
                "source": "charades_sta",
                "duration": dur,
                "category": "indoor_activities",
                "video_path": str(vpath),
                "activities": by_vid[vid],
            }
        )
        if max_videos is not None and len(records) >= max_videos:
            break
    return records


def load_timer1_train_records(
    json_path: str | Path,
    videos_dir: str | Path,
    *,
    max_duration_s: float = 150.0,
    min_duration_s: float = 4.0,
    max_videos: int | None = None,
) -> list[dict[str, Any]]:
    """Parse xiaomi-research/Time-R1 train_2k5.json paired with Boshenxx/TimeR1-Dataset TimeRFT_data videos."""
    videos_dir = Path(videos_dir)
    # Build filename -> path index recursively in case zip extracts into nested subfolder
    mp4_index = {p.name: p for p in videos_dir.rglob("*.mp4")}
    raw = json.loads(Path(json_path).read_text(encoding="utf-8"))

    by_vid: dict[str, dict[str, Any]] = {}
    for row in raw:
        vname = Path(str(row.get("video", ""))).name
        vpath = mp4_index.get(vname)
        if vpath is None:
            continue
        dur = float(row.get("duration") or 0.0)
        if dur < min_duration_s or dur > max_duration_s:
            continue
        ts = row.get("timestamp")
        sent = str(row.get("sentence") or "").strip()
        if not sent or not isinstance(ts, list) or len(ts) != 2:
            continue
        s, e = float(ts[0]), float(ts[1])
        s = max(0.0, min(dur, s))
        e = max(0.0, min(dur, e))
        if e - s < 0.8:
            continue
        qid = str(row.get("qid") or "")
        cat = qid.split("|")[1] if "|" in qid else "general"
        vid = vpath.stem
        if vid not in by_vid:
            by_vid[vid] = {
                "video_id": vid,
                "source": "timer1_train",
                "duration": dur,
                "category": cat,
                "video_path": str(vpath),
                "activities": [],
            }
        by_vid[vid]["activities"].append((sent, TemporalSpan(s, e)))

    records = [by_vid[k] for k in sorted(by_vid)]
    if max_videos is not None:
        records = records[:max_videos]
    return records


def load_tvgbench_records(
    json_path: str | Path,
    videos_dir: str | Path,
    *,
    max_duration_s: float = 180.0,
    min_duration_s: float = 4.0,
    max_videos: int | None = None,
) -> list[dict[str, Any]]:
    """Parse xiaomi-research/Time-R1 tvgbench.json paired with Boshenxx/TimeR1-Dataset TVGBench videos."""
    videos_dir = Path(videos_dir)
    mp4_index = {p.name: p for p in videos_dir.rglob("*.mp4")}
    raw = json.loads(Path(json_path).read_text(encoding="utf-8"))

    by_vid: dict[str, dict[str, Any]] = {}
    for row in raw:
        vname = Path(str(row.get("path", ""))).name
        vpath = mp4_index.get(vname)
        if vpath is None:
            continue
        dur = float(row.get("duration") or 0.0)
        if dur < min_duration_s or dur > max_duration_s:
            continue
        ans = str(row.get("answer") or "").strip()
        q = str(row.get("question") or "").strip()
        if not q or "-" not in ans:
            continue
        parts = ans.split("-", 1)
        s = parse_timestamp_str(parts[0])
        e = parse_timestamp_str(parts[1])
        if s is None or e is None:
            continue
        s = max(0.0, min(dur, s))
        e = max(0.0, min(dur, e))
        if e - s < 0.8:
            continue
        cat = str(row.get("dataset_name") or "general")
        vid = vpath.stem
        if vid not in by_vid:
            by_vid[vid] = {
                "video_id": vid,
                "source": f"tvgbench_{cat}",
                "duration": dur,
                "category": cat,
                "video_path": str(vpath),
                "activities": [],
            }
        by_vid[vid]["activities"].append((q, TemporalSpan(s, e)))

    records = [by_vid[k] for k in sorted(by_vid)]
    if max_videos is not None:
        records = records[:max_videos]
    return records


def load_qvhighlights_records(
    jsonl_path: str | Path,
    videos_dir: str | Path,
    *,
    max_videos: int | None = None,
    prefer_multi_span: bool = True,
) -> list[dict[str, Any]]:
    """Parse jwnt4/qvhighlights-val highlight_val_release.jsonl paired with extracted MP4 videos (eval-only).

    Preserves native human-annotated multi-span `relevant_windows` without any synthetic splicing.
    """
    videos_dir = Path(videos_dir)
    mp4_index = {p.stem: p for p in videos_dir.rglob("*.mp4")}
    by_vid: dict[str, dict[str, Any]] = {}

    with open(jsonl_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            vid = str(row.get("vid") or "").strip()
            vpath = mp4_index.get(vid)
            if vpath is None:
                continue
            dur = float(row.get("duration") or 150.0)
            query = str(row.get("query") or "").strip()
            windows = row.get("relevant_windows") or []
            if not query or not windows:
                continue
            spans = [
                TemporalSpan(max(0.0, min(dur, float(w[0]))), max(0.0, min(dur, float(w[1]))))
                for w in windows
                if isinstance(w, (list, tuple)) and len(w) == 2 and float(w[1]) > float(w[0])
            ]
            norm_spans = normalize_spans(spans, duration=dur, merge_gap=0.5, min_duration=0.5)
            if not norm_spans:
                continue
            if vid not in by_vid:
                by_vid[vid] = {
                    "video_id": vid,
                    "source": "qvhighlights_val",
                    "duration": dur,
                    "category": "qvhighlights",
                    "video_path": str(vpath),
                    "activities": [],
                    "native_multi_count": 0,
                }
            # Store every span under the same exact query so build_balanced_examples clusters them intact.
            for sp in norm_spans:
                by_vid[vid]["activities"].append((query, sp))
            if len(norm_spans) >= 2:
                by_vid[vid]["native_multi_count"] += 1

    records = [by_vid[k] for k in sorted(by_vid)]
    if prefer_multi_span:
        records.sort(key=lambda r: (-int(r.get("native_multi_count", 0)), str(r["video_id"])))
    if max_videos is not None:
        records = records[:max_videos]
    return records


def build_composed_multi_examples(
    pos_examples: list[TemporalExample],
    out_dir: str | Path,
    *,
    num_multi: int,
    split: str,
    seed: int = 42,
    max_occ_dur_s: float = 8.0,
    max_dist_dur_s: float = 8.0,
) -> list[TemporalExample]:
    """Deterministically compose 2- or 3-occurrence clips strictly from within `pos_examples` (no split leakage)."""
    rng = random.Random(seed)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    candidates = [ex for ex in pos_examples if ex.video_path and ex.gold_spans]
    if len(candidates) < 2 or num_multi <= 0:
        return []

    by_cat: dict[str, list[TemporalExample]] = defaultdict(list)
    for ex in candidates:
        by_cat[ex.category].append(ex)

    shuffled = list(candidates)
    rng.shuffle(shuffled)
    multi_examples: list[TemporalExample] = []

    for idx in range(num_multi):
        target_ex = shuffled[idx % len(shuffled)]
        # Prefer distractor from the SAME category (and different video_id) so the visual transition is realistic.
        same_cat = [e for e in by_cat[target_ex.category] if e.video_id != target_ex.video_id]
        pool = same_cat if same_cat else [e for e in candidates if e.video_id != target_ex.video_id]
        if not pool:
            continue
        dist_ex = rng.choice(pool)
        t_sp = target_ex.gold_spans[0]
        t_dur = min(max_occ_dur_s, max(2.0, t_sp.duration))
        t_end = min(target_ex.duration, t_sp.start + t_dur)
        if t_end - t_sp.start < 1.5:
            continue

        n_occ = 2 if (idx % 3 != 2) else 3
        segs: list[tuple[str, float, float, bool]] = []
        d_chunk = min(max_dist_dur_s, max(2.0, dist_ex.duration / (n_occ + 1.5)))
        for k in range(n_occ):
            d_s = min(max(0.0, dist_ex.duration - d_chunk), k * d_chunk)
            d_e = min(dist_ex.duration, d_s + d_chunk)
            if d_e - d_s >= 1.2:
                segs.append((str(dist_ex.video_path), d_s, d_e, False))
            segs.append((str(target_ex.video_path), t_sp.start, t_end, True))
        # Trailing distractor on half the clips so events don't always end at clip end
        if idx % 2 == 0 and dist_ex.duration >= 3.0:
            tail_dur = min(5.0, dist_ex.duration * 0.25)
            segs.append((str(dist_ex.video_path), max(0.0, dist_ex.duration - tail_dur), dist_ex.duration, False))

        out_mp4 = out_dir / f"{split}_multi_{idx:04d}.mp4"
        if out_mp4.is_file():
            # Reconstruct exact spans deterministically from segment durations without re-encoding
            comp_dur = probe_video_duration(out_mp4)
            cursor = 0.0
            comp_spans: list[TemporalSpan] = []
            for _, s, e, is_t in segs:
                seg_d = e - s
                if is_t:
                    comp_spans.append(TemporalSpan(round(cursor, 3), round(cursor + seg_d, 3)))
                cursor += seg_d
            comp_spans = normalize_spans(comp_spans, duration=comp_dur)
            mp4_path = str(out_mp4)
        else:
            try:
                mp4_path, comp_dur, comp_spans = compose_multi_occurrence_sequence(segs, out_mp4)
            except Exception as exc:
                print(f"  [warn] skipping composed multi {idx}: {exc}")
                continue

        if len(comp_spans) < 2:
            continue
        multi_examples.append(
            TemporalExample(
                example_id=f"{target_ex.source}_{split}_multi_{idx:04d}",
                video_id=f"{split}_composed_multi_{idx:04d}",
                source=f"{target_ex.source}_multi",
                duration=comp_dur,
                query=target_ex.query,
                gold_spans=comp_spans,
                category=target_ex.category,
                split=split,
                kind="multi",
                video_path=mp4_path,
                metadata={
                    "composed_from": [target_ex.video_id, dist_ex.video_id],
                    "num_occurrences": len(comp_spans),
                },
            )
        )
    return multi_examples


def save_examples_jsonl(examples: list[TemporalExample], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for ex in examples:
            f.write(json.dumps(ex.to_dict(), ensure_ascii=False) + "\n")


def load_examples_jsonl(path: str | Path) -> list[TemporalExample]:
    examples: list[TemporalExample] = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                examples.append(TemporalExample.from_dict(json.loads(line)))
    return examples


def manifest_sha256(examples: list[TemporalExample]) -> str:
    """Stable hash of split IDs, queries, and gold spans for reproducibility audits."""
    h = hashlib.sha256()
    for ex in sorted(examples, key=lambda x: x.example_id):
        payload = json.dumps(
            {"id": ex.example_id, "vid": ex.video_id, "q": ex.query, "spans": [s.to_pair() for s in ex.gold_spans]},
            sort_keys=True,
        )
        h.update(payload.encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()
