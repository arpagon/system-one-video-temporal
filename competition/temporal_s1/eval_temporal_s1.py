#!/usr/bin/env python
"""Reproducible single-command evaluator for Halo Post-Training judges (System One Temporal Grounding).

Evaluates Base Qwen4-35B-A3B vs. Tuned System One (LoRA + TemporalDecisionHead) across 3 seeds,
supports both local checkpoints and public HuggingFace Hub repos (token-free), reports domain
breakdowns, unedited multi-span metrics, latency p50/p95, and Halo's 40-item General Check.

Example:
    python competition/temporal_s1/eval_temporal_s1.py \
      --mode compare \
      --checkpoint arpagon/qwen4-35b-a3b-temporal-s1 \
      --manifest /path/to/test.jsonl \
      --frames-root /path/to/frames \
      --seeds 42,43,44 \
      --run-general-check \
      --output-json eval_report.json
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from competition.temporal_s1.dataset_builder import (
    build_composed_multi_examples,
    extract_uniform_frames,
    load_examples_jsonl,
)
from competition.temporal_s1.decoder import decode_from_config
from competition.temporal_s1.features import (
    SYSTEM_PROMPT_JSON,
    HiddenStateTap,
    build_timestamped_frame_messages,
    extract_multilayer_temporal_features,
    prepare_qwen4_inputs,
    resolve_backbone_module,
    resolve_language_layers,
)
from competition.temporal_s1.general_check import run_general_check
from competition.temporal_s1.head import HEAD_CONFIG_NAME, TemporalDecisionHead
from competition.temporal_s1.metrics import evaluate_predictions, parse_generative_ranges
from competition.temporal_s1.schema import TemporalExample
from halo.trainers.temporal_decision import load_or_extract_frames, resolve_vision_token_ids


def resolve_checkpoint_dir(checkpoint: str) -> Path:
    """Accept either a local directory or a public HuggingFace Hub repo ID (no token needed)."""
    p = Path(checkpoint)
    if p.is_dir():
        return p
    from huggingface_hub import snapshot_download

    local_dir = snapshot_download(repo_id=checkpoint)
    return Path(local_dir)


def load_system1_bundle(
    base_model_id: str,
    revision: str,
    checkpoint: str | None,
    *,
    device: torch.device,
) -> tuple[Any, Any, TemporalDecisionHead | None, bool]:
    """Load Qwen4-35B-A3B base model + optional PEFT LoRA adapter + TemporalDecisionHead."""
    try:
        # Register Halo 1.3.1's native Qwen4VLProcessor (uses tokenizer-compat; no tiktoken/xgrammar needed)
        import halo.models.upstream.qwen4_processor  # noqa: F401
    except ImportError:
        pass

    from transformers import AutoModelForImageTextToText, AutoProcessor

    try:
        processor = AutoProcessor.from_pretrained(base_model_id, revision=revision)
    except ValueError:
        processor = AutoProcessor.from_pretrained(base_model_id, revision=revision, trust_remote_code=True)

    try:
        model = AutoModelForImageTextToText.from_pretrained(
            base_model_id,
            revision=revision,
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
            device_map={"": device.index or 0} if device.type == "cuda" else None,
        )
    except ValueError:
        model = AutoModelForImageTextToText.from_pretrained(
            base_model_id,
            revision=revision,
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
            device_map={"": device.index or 0} if device.type == "cuda" else None,
            trust_remote_code=True,
        )

    head: TemporalDecisionHead | None = None
    has_adapter = False
    if checkpoint:
        ckpt_dir = resolve_checkpoint_dir(checkpoint)
        if (ckpt_dir / "adapter_config.json").is_file():
            from peft import PeftModel

            model = PeftModel.from_pretrained(model, str(ckpt_dir))
            has_adapter = True
        if (ckpt_dir / HEAD_CONFIG_NAME).is_file():
            head = TemporalDecisionHead.from_pretrained(str(ckpt_dir), map_location=device)
            head.eval()

    model.eval()
    return model, processor, head, has_adapter


@torch.no_grad()
def eval_system1_single_pass(
    model: Any,
    processor: Any,
    head: TemporalDecisionHead,
    examples: list[TemporalExample],
    frames_root: Path,
    *,
    fps: float,
    max_frames: int,
    max_side: int,
    seed: int = 42,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Run 1-forward-pass calibrated System One evaluation (0 autoregressive decoding tokens)."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    model.eval()
    head.eval()

    device = next(model.parameters()).device
    vs_id, ve_id = resolve_vision_token_ids(processor, model)
    layers = resolve_language_layers(model)
    backbone = resolve_backbone_module(model)

    preds = []
    samples: list[dict[str, Any]] = []
    for idx, ex in enumerate(examples):
        imgs, ts, dur = load_or_extract_frames(ex, frames_root, fps=fps, max_frames=max_frames, max_side=max_side)
        msgs = build_timestamped_frame_messages(ts, ex.query, prompt_layout=head.config.prompt_layout)
        raw_inputs = prepare_qwen4_inputs(processor, msgs, images=imgs, enable_thinking=False)
        inputs = {k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in raw_inputs.items()}

        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        with HiddenStateTap(layers, head.config.feature_layers, expected_dim=head.config.backbone_dim) as tap:
            out_bb = backbone(**inputs, use_cache=False)
            tapped = tap.get_states(fallback_last=out_bb.last_hidden_state)
        feats = extract_multilayer_temporal_features(
            tapped,
            inputs["input_ids"],
            inputs.get("attention_mask"),
            vision_start_token_id=vs_id,
            vision_end_token_id=ve_id,
        )
        ts_t = torch.tensor([ts], dtype=torch.float32, device=device)
        dur_t = torch.tensor([dur], dtype=torch.float32, device=device)
        head_out = head(
            feats.frame_states,
            ts_t,
            dur_t,
            feats.query_states,
            feats.decision_state,
            frame_mask=feats.frame_mask,
            query_mask=feats.query_mask,
        )
        probs = head.calibrated_probabilities(head_out)
        if device.type == "cuda":
            torch.cuda.synchronize()
        total_ms = (time.perf_counter() - t0) * 1000.0

        pred = decode_from_config(
            probs,
            ts,
            dur,
            head.config,
            batch_index=0,
            valid_frames=len(ts),
            latency_ms=total_ms,
        )
        preds.append(pred)
        if idx < 16:
            samples.append(
                {
                    "id": ex.example_id,
                    "kind": ex.kind,
                    "category": ex.category,
                    "query": ex.query,
                    "gold": [s.to_pair() for s in ex.gold_spans],
                    "p_present": round(pred.p_present, 4),
                    "pred_spans": [
                        {"start": round(s.start, 3), "end": round(s.end, 3), "p": round(s.confidence or 0.0, 4)}
                        for s in pred.spans
                    ],
                    "total_ms": round(total_ms, 2),
                }
            )
    return evaluate_predictions(examples, preds), samples


@torch.no_grad()
def eval_base_generative(
    model: Any,
    processor: Any,
    examples: list[TemporalExample],
    frames_root: Path,
    *,
    enable_thinking: bool,
    max_new_tokens: int,
    fps: float,
    max_frames: int,
    max_side: int,
    seed: int = 42,
    prompt_layout: str = "video_first",
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Evaluate fair generative baseline (Base Qwen4 No-Think or Thinking) with anti-bbox_2d prompt."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    device = next(model.parameters()).device

    preds = []
    samples: list[dict[str, Any]] = []
    for idx, ex in enumerate(examples):
        imgs, ts, dur = load_or_extract_frames(ex, frames_root, fps=fps, max_frames=max_frames, max_side=max_side)
        msgs = build_timestamped_frame_messages(
            ts, ex.query, system_prompt=SYSTEM_PROMPT_JSON, prompt_layout=prompt_layout
        )
        raw_inputs = prepare_qwen4_inputs(processor, msgs, images=imgs, enable_thinking=enable_thinking)
        inputs = {k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in raw_inputs.items()}
        in_len = inputs["input_ids"].shape[1]

        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        gen = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            use_cache=True,
        )
        if device.type == "cuda":
            torch.cuda.synchronize()
        total_ms = (time.perf_counter() - t0) * 1000.0

        reply = processor.tokenizer.decode(gen[0, in_len:], skip_special_tokens=True).strip()
        # Strip completed thinking block if present
        if "</think>" in reply:
            reply_after = reply.split("</think>", 1)[1].strip()
        else:
            reply_after = reply
        pred = parse_generative_ranges(reply_after, duration=dur, latency_ms=total_ms)
        preds.append(pred)
        if idx < 12:
            samples.append(
                {
                    "id": ex.example_id,
                    "kind": ex.kind,
                    "query": ex.query,
                    "gold": [s.to_pair() for s in ex.gold_spans],
                    "raw": reply[:240],
                    "parsed": [s.to_pair() for s in pred.spans],
                    "ms": round(total_ms, 1),
                }
            )
    return evaluate_predictions(examples, preds), samples


def aggregate_seed_reports(seed_reports: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Compute mean/std across seeds for key headline metrics."""
    f1_03 = [r["event_micro"]["iou_0.3"]["f1"] for r in seed_reports.values()]
    f1_05 = [r["event_micro"]["iou_0.5"]["f1"] for r in seed_reports.values()]
    f1_07 = [r["event_micro"]["iou_0.7"]["f1"] for r in seed_reports.values()]
    abs_acc = [r["abstention"]["absent_accuracy"] for r in seed_reports.values()]
    brier = [r["calibration"]["presence_brier"] for r in seed_reports.values()]
    p50 = [r["operational"]["latency_p50_ms"] for r in seed_reports.values() if r["operational"]["latency_p50_ms"]]
    return {
        "seeds": list(seed_reports.keys()),
        "f1_0.3_mean": round(float(np.mean(f1_03)), 4),
        "f1_0.3_std": round(float(np.std(f1_03)), 4),
        "f1_0.5_mean": round(float(np.mean(f1_05)), 4),
        "f1_0.5_std": round(float(np.std(f1_05)), 4),
        "f1_0.7_mean": round(float(np.mean(f1_07)), 4),
        "f1_0.7_std": round(float(np.std(f1_07)), 4),
        "absent_acc_mean": round(float(np.mean(abs_acc)), 4),
        "presence_brier_mean": round(float(np.mean(brier)), 4),
        "latency_p50_ms_mean": round(float(np.mean(p50)), 2) if p50 else None,
    }


def resolve_manifest_path(manifest: str | None, dataset_repo: str | None, split: str) -> Path:
    """Resolve a local JSONL manifest or fetch the public split from HuggingFace Hub (token-free)."""
    if manifest:
        p = Path(manifest)
        if not p.is_file():
            raise FileNotFoundError(f"Manifest file not found: {p}")
        return p
    if not dataset_repo:
        raise ValueError("Provide either --manifest or --dataset-repo")
    from huggingface_hub import hf_hub_download

    split_file = {"train": "data/train.jsonl", "val": "data/validation.jsonl", "validation": "data/validation.jsonl", "test": "data/test.jsonl"}[split]
    return Path(hf_hub_download(repo_id=dataset_repo, filename=split_file, repo_type="dataset"))


def bootstrap_missing_frames_from_timer1(
    examples: list[TemporalExample],
    frames_root: Path,
    *,
    fps: float,
    max_frames: int,
    max_side: int,
    work_dir: Path,
    dataset_repo: str | None = None,
    split: str = "test",
) -> None:
    """Auto-populate missing frames on a clean node (prefers zero-ffmpeg Apache-2.0 frame tar from dataset_repo)."""
    import tarfile
    import zipfile
    from huggingface_hub import hf_hub_download

    missing_vids = {ex.video_id for ex in examples if not (frames_root / ex.video_id / "meta.json").is_file()}
    if not missing_vids:
        return

    frames_root.mkdir(parents=True, exist_ok=True)

    # Fast, zero-ffmpeg path: unpack pre-extracted Apache-2.0 frames tar from the public HF dataset repo when available.
    if dataset_repo and abs(fps - 1.0) < 1e-6 and max_frames == 32 and max_side == 280:
        split_key = "validation" if split == "val" else split
        tar_rel = f"data/{split_key}_frames_fps1.0_max32_s280.tar"
        try:
            tar_path = Path(hf_hub_download(repo_id=dataset_repo, filename=tar_rel, repo_type="dataset"))
            print(f"[eval_temporal_s1] Unpacking pre-extracted frames archive {dataset_repo}/{tar_rel} (zero-ffmpeg)...")
            with tarfile.open(tar_path, "r:*") as tf:
                try:
                    tf.extractall(path=frames_root, filter="data")
                except TypeError:
                    tf.extractall(path=frames_root)
            missing_vids = {ex.video_id for ex in examples if not (frames_root / ex.video_id / "meta.json").is_file()}
            if not missing_vids:
                return
        except Exception as exc:
            print(f"[eval_temporal_s1] Pre-extracted archive {tar_rel} unavailable ({exc}); falling back to TimeR1-Dataset + ffmpeg.")

    print(f"[eval_temporal_s1] Bootstrapping {len(missing_vids)} missing video frame sets from Boshenxx/TimeR1-Dataset...")
    raw_vdir = work_dir / "source_videos"
    raw_vdir.mkdir(parents=True, exist_ok=True)

    # Identify required source MP4 stems (including composed_from parent videos)
    need_archives: dict[str, set[str]] = {}
    for ex in examples:
        if ex.video_id not in missing_vids:
            continue
        archive = str(ex.metadata.get("upstream_archive") or ("TVGBench.zip" if ex.split == "test" else "TimeRFT_data.zip"))
        need_archives.setdefault(archive, set())
        if ex.video_id.startswith(f"{ex.split}_composed_multi_"):
            for pv in ex.metadata.get("composed_from") or []:
                need_archives[archive].add(f"{pv}.mp4")
        else:
            need_archives[archive].add(f"{ex.video_id}.mp4")

    for archive, wanted in need_archives.items():
        missing_mp4s = {name for name in wanted if not (raw_vdir / name).is_file()}
        if missing_mp4s:
            zip_path = hf_hub_download("Boshenxx/TimeR1-Dataset", archive, repo_type="dataset")
            with zipfile.ZipFile(zip_path, "r") as zf:
                for member in zf.namelist():
                    fname = Path(member).name
                    if fname in missing_mp4s:
                        (raw_vdir / fname).write_bytes(zf.read(member))

    # Populate video_path on base examples and deterministically rebuild any missing composed multi MP4s
    base_pos: list[TemporalExample] = []
    for ex in examples:
        cand = raw_vdir / f"{ex.video_id}.mp4"
        if cand.is_file():
            ex.video_path = str(cand)
            if ex.gold_spans and ex.kind != "multi":
                base_pos.append(ex)

    composed_needed = [ex for ex in examples if ex.video_id in missing_vids and ex.video_id.startswith(f"{ex.split}_composed_multi_")]
    if composed_needed and base_pos:
        split_name = composed_needed[0].split
        seed_offset = 100 if split_name == "train" else (200 if split_name == "val" else 300)
        rebuilt = build_composed_multi_examples(
            base_pos,
            work_dir / f"composed_{split_name}",
            num_multi=max(len(composed_needed), 40),
            split=split_name,
            seed=42 + seed_offset,
        )
        rebuilt_by_vid = {r.video_id: r.video_path for r in rebuilt if r.video_path}
        for ex in composed_needed:
            if ex.video_id in rebuilt_by_vid:
                ex.video_path = rebuilt_by_vid[ex.video_id]

    for ex in examples:
        if ex.video_id not in missing_vids:
            continue
        fdir = frames_root / ex.video_id
        if (fdir / "meta.json").is_file():
            continue
        if ex.video_path and Path(ex.video_path).is_file():
            paths, ts, dur = extract_uniform_frames(
                ex.video_path, fdir, fps=fps, max_frames=max_frames, max_side=max_side, duration=ex.duration if ex.duration > 0 else None
            )
            (fdir / "meta.json").write_text(
                json.dumps({"paths": [Path(p).name for p in paths], "timestamps": ts, "duration": dur}),
                encoding="utf-8",
            )


def select_stratified_subset(examples: list[TemporalExample], limit: int) -> list[TemporalExample]:
    """Deterministic stratified slice (~42% single, 25% multi, 33% absent) for apples-to-apples base comparison."""
    if limit <= 0 or limit >= len(examples):
        return list(examples)
    singles = [e for e in examples if e.kind == "single"]
    multis = [e for e in examples if e.kind == "multi"]
    absents = [e for e in examples if e.kind == "absent"]
    n_s = min(len(singles), max(1, int(round(limit * 0.42))))
    n_m = min(len(multis), max(1, int(round(limit * 0.25))))
    n_a = min(len(absents), max(0, limit - n_s - n_m))
    return singles[:n_s] + multis[:n_m] + absents[:n_a]


def main() -> None:
    parser = argparse.ArgumentParser(description="Halo System One Temporal Decision Evaluator")
    parser.add_argument("--base-model", default="Qwen/Qwen4-35B-A3B")
    parser.add_argument("--revision", default="849378c8db0d4537b7c6731738147378729d8920")
    parser.add_argument("--checkpoint", default=None, help="Local checkpoint dir or public HF repo ID")
    parser.add_argument("--manifest", default=None, help="Local JSONL manifest of TemporalExamples")
    parser.add_argument("--dataset-repo", default="arpagon/halo-temporal-s1-dataset", help="Public HF dataset repo ID")
    parser.add_argument("--split", choices=("train", "val", "validation", "test"), default="test")
    parser.add_argument("--frames-root", required=True, help="Directory holding/caching extracted video frames")
    parser.add_argument(
        "--mode",
        choices=("system1", "base_nothink", "base_thinking", "compare"),
        default="compare",
    )
    parser.add_argument("--seeds", default="42,43,44")
    parser.add_argument("--max-examples", type=int, default=None)
    parser.add_argument("--base-max-examples", type=int, default=60)
    parser.add_argument("--fps", type=float, default=1.0)
    parser.add_argument("--max-frames", type=int, default=32)
    parser.add_argument("--max-side", type=int, default=280)
    parser.add_argument("--run-general-check", action="store_true")
    parser.add_argument("--output-json", default="eval_temporal_s1_report.json")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    manifest_path = resolve_manifest_path(args.manifest, args.dataset_repo, args.split)
    examples = load_examples_jsonl(manifest_path)
    if args.max_examples is not None:
        examples = examples[: args.max_examples]
    frames_root = Path(args.frames_root)
    bootstrap_missing_frames_from_timer1(
        examples,
        frames_root,
        fps=args.fps,
        max_frames=args.max_frames,
        max_side=args.max_side,
        work_dir=frames_root.parent / "bootstrap_cache",
        dataset_repo=args.dataset_repo,
        split=args.split,
    )

    model, processor, head, has_adapter = load_system1_bundle(
        args.base_model, args.revision, args.checkpoint, device=device
    )

    report: dict[str, Any] = {
        "base_model": args.base_model,
        "revision": args.revision,
        "checkpoint": args.checkpoint,
        "manifest": str(manifest_path),
        "dataset_repo": args.dataset_repo if not args.manifest else None,
        "split": args.split,
        "count": len(examples),
        "seeds": seeds,
    }

    if args.mode in ("system1", "compare"):
        if head is None:
            raise ValueError("--checkpoint with temporal_decision_head.safetensors is required for system1/compare")
        s1_by_seed: dict[str, Any] = {}
        s1_samples: list[dict[str, Any]] = []
        for s in seeds:
            rep, samp = eval_system1_single_pass(
                model,
                processor,
                head,
                examples,
                frames_root,
                fps=args.fps,
                max_frames=args.max_frames,
                max_side=args.max_side,
                seed=s,
            )
            s1_by_seed[str(s)] = rep
            if not s1_samples:
                s1_samples = samp
        report["system1"] = {
            "summary": aggregate_seed_reports(s1_by_seed),
            "by_seed": s1_by_seed,
            "samples": s1_samples,
        }

    if args.mode in ("base_nothink", "base_thinking", "compare"):
        disable_ctx = model.disable_adapter() if has_adapter else nullcontext()
        base_subset = select_stratified_subset(examples, args.base_max_examples) if args.base_max_examples else examples
        thinking = args.mode == "base_thinking"
        with disable_ctx:
            base_rep, base_samp = eval_base_generative(
                model,
                processor,
                base_subset,
                frames_root,
                enable_thinking=thinking,
                max_new_tokens=768 if thinking else 96,
                fps=args.fps,
                max_frames=args.max_frames,
                max_side=args.max_side,
                seed=seeds[0],
            )
        report["base_generative"] = {
            "mode": "thinking" if thinking else "no_think",
            "count": len(base_subset),
            "metrics": base_rep,
            "samples": base_samp,
        }
        if args.mode == "compare" and head is not None:
            s1_matched_rep, _ = eval_system1_single_pass(
                model,
                processor,
                head,
                base_subset,
                frames_root,
                fps=args.fps,
                max_frames=args.max_frames,
                max_side=args.max_side,
                seed=seeds[0],
            )
            report["system1_matched_to_base"] = s1_matched_rep

    if args.run_general_check:
        gc: dict[str, Any] = {}
        if has_adapter:
            with model.disable_adapter():
                gc["base"] = run_general_check(model, processor)
            gc["tuned"] = run_general_check(model, processor)
            gc["delta_overall"] = round(gc["tuned"]["overall_accuracy"] - gc["base"]["overall_accuracy"], 4)
        else:
            gc["model"] = run_general_check(model, processor)
        report["general_check"] = gc

    out_path = Path(args.output_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "general_check"}, indent=2)[:2000])
    if "general_check" in report and "base" in report["general_check"]:
        print(
            "General Check:",
            "base=",
            report["general_check"]["base"]["overall_accuracy"],
            "tuned=",
            report["general_check"]["tuned"]["overall_accuracy"],
            "delta=",
            report["general_check"]["delta_overall"],
        )


if __name__ == "__main__":
    main()
