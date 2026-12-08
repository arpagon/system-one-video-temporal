"""Modal 1xB200 pipeline: TimeR1/TVGBench prep, Qwen4-35B-A3B feature caching, Arm 3 System One training,
post-hoc temperature calibration, and fair Arm 1 (No-Think & Thinking) vs Arm 3 sealed evaluation.

Usage (from /home/arpagon/Workspace/arpagon/halo):
    modal run competition/temporal_s1/modal_train_arm3.py
"""

from __future__ import annotations

import concurrent.futures
import json
import math
import os
import random
import time
import urllib.request
import zipfile
from pathlib import Path
from typing import Any

import modal

APP_NAME = "halo-qwen4-temporal-s1-arm3"
CACHE_VOLUME_NAME = "halo-qwen4-cache"
QWEN4_MODEL_ID = "Qwen/Qwen4-35B-A3B"
QWEN4_REVISION = "849378c8db0d4537b7c6731738147378729d8920"

TIMER1_TRAIN_ANNO_URL = (
    "https://raw.githubusercontent.com/xiaomi-research/Time-R1/main/dataset/timer1/annotations/train_2k5.json"
)
TIMER1_TVGBENCH_ANNO_URL = (
    "https://raw.githubusercontent.com/xiaomi-research/Time-R1/main/dataset/timer1/annotations/tvgbench.json"
)

app = modal.App(APP_NAME)
cache_vol = modal.Volume.from_name(CACHE_VOLUME_NAME, create_if_missing=True)

# Exact same layer sequence as modal_qwen4_smoke.py so Modal reuses the cached image in 0s!
image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("ffmpeg", "git")
    .pip_install(
        "torch>=2.6.0",
        "transformers>=5.26.0",
        "accelerate>=1.4.0",
        "kernels",
        "tiktoken",
        "qwen-vl-utils>=0.0.14",
        "safetensors",
        "scipy",
        "numpy",
        "pillow",
        "huggingface_hub",
    )
    .pip_install("xgrammar")
    .pip_install("torchvision", "av", "einops")
    .env(
        {
            "HF_HOME": "/cache/hf",
            "HF_HUB_ENABLE_HF_TRANSFER": "0",
            "TOKENIZERS_PARALLELISM": "false",
        }
    )
    .add_local_dir(
        local_path=str(Path(__file__).resolve().parent),
        remote_path="/root/temporal_s1",
    )
)


@app.function(
    image=image,
    gpu="B200",
    cpu=16.0,
    memory=163840,
    timeout=3600,
    volumes={"/cache": cache_vol},
)
def run_arm3_pipeline(
    train_videos_cap: int = 380,
    val_videos_cap: int = 80,
    test_videos_cap: int = 130,
    train_multi: int = 120,
    val_multi: int = 30,
    test_multi: int = 40,
    fps: float = 1.0,
    max_frames: int = 32,
    max_side: int = 280,
    epochs: int = 28,
    batch_size: int = 16,
    lr: float = 3e-4,
    arm1_nothink_n: int = 60,
    arm1_think_n: int = 18,
    seed: int = 42,
) -> dict[str, Any]:
    import sys

    sys.path.insert(0, "/root")

    import numpy as np
    import torch
    from huggingface_hub import hf_hub_download, snapshot_download
    from PIL import Image
    from transformers import AutoModelForImageTextToText, AutoProcessor

    from temporal_s1.dataset_builder import (
        build_balanced_examples_from_records,
        build_composed_multi_examples,
        extract_uniform_frames,
        load_timer1_train_records,
        load_tvgbench_records,
        manifest_sha256,
        save_examples_jsonl,
    )
    from temporal_s1.decoder import decode_from_config, fit_temperature_calibration
    from temporal_s1.features import (
        SYSTEM_PROMPT_JSON,
        build_timestamped_frame_messages,
        extract_temporal_features,
        prepare_qwen4_inputs,
    )
    from temporal_s1.head import (
        TemporalDecisionConfig,
        TemporalDecisionHead,
        TemporalDecisionLoss,
        build_bin_targets,
    )
    from temporal_s1.metrics import evaluate_predictions, parse_generative_ranges
    from temporal_s1.schema import TemporalExample

    t0 = time.perf_counter()
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    print(
        f"[1/6] GPU: {torch.cuda.get_device_name(0)} | VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB"
    )

    # ------------------------------------------------------------------
    # Stage 1: Fetch TimeR1-Dataset zips + annotations into /cache
    # ------------------------------------------------------------------
    ds_root = Path("/cache/datasets/timer1")
    ds_root.mkdir(parents=True, exist_ok=True)
    train_anno_path = ds_root / "train_2k5.json"
    tvg_anno_path = ds_root / "tvgbench.json"

    if not train_anno_path.exists():
        train_anno_path.write_bytes(urllib.request.urlopen(TIMER1_TRAIN_ANNO_URL, timeout=30).read())
    if not tvg_anno_path.exists():
        tvg_anno_path.write_bytes(urllib.request.urlopen(TIMER1_TVGBENCH_ANNO_URL, timeout=30).read())

    train_raw = json.loads(train_anno_path.read_text(encoding="utf-8"))
    tvg_raw = json.loads(tvg_anno_path.read_text(encoding="utf-8"))

    # Deterministically select needed video filenames BEFORE unzipping so we only unpack what we need!
    rng_sel = random.Random(seed)
    train_candidates = sorted(
        {
            Path(str(r["video"])).name
            for r in train_raw
            if 4.0 <= float(r.get("duration") or 0) <= 120.0
            and isinstance(r.get("timestamp"), list)
            and len(r["timestamp"]) == 2
            and float(r["timestamp"][1]) - float(r["timestamp"][0]) >= 1.0
        }
    )
    rng_sel.shuffle(train_candidates)
    need_trainval_vnames = set(train_candidates[: train_videos_cap + val_videos_cap + 40])

    tvg_by_cat: dict[str, list[str]] = {}
    for r in tvg_raw:
        if 4.0 <= float(r.get("duration") or 0) <= 150.0 and "-" in str(r.get("answer") or ""):
            cat = str(r.get("dataset_name") or "general")
            tvg_by_cat.setdefault(cat, []).append(Path(str(r["path"])).name)
    need_test_vnames: set[str] = set()
    per_cat = max(1, (test_videos_cap + 30) // max(len(tvg_by_cat), 1))
    for cat, vlist in sorted(tvg_by_cat.items()):
        uniq = sorted(set(vlist))
        rng_sel.shuffle(uniq)
        need_test_vnames.update(uniq[:per_cat])

    def ensure_zip_subset(zip_filename: str, target_dir: Path, wanted_names: set[str]) -> None:
        target_dir.mkdir(parents=True, exist_ok=True)
        existing = {p.name for p in target_dir.glob("*.mp4")}
        missing = wanted_names - existing
        if len(missing) <= max(5, int(0.05 * len(wanted_names))):
            print(f"  [cache hit] {target_dir.name}: {len(existing)} mp4s already extracted")
            return
        print(f"  Downloading {zip_filename} from Boshenxx/TimeR1-Dataset ({len(missing)} videos needed)...")
        zip_path = hf_hub_download("Boshenxx/TimeR1-Dataset", zip_filename, repo_type="dataset")
        extracted = 0
        with zipfile.ZipFile(zip_path, "r") as zf:
            for member in zf.namelist():
                if not member.endswith(".mp4"):
                    continue
                fname = Path(member).name
                if fname in missing:
                    out_p = target_dir / fname
                    if not out_p.exists():
                        out_p.write_bytes(zf.read(member))
                        extracted += 1
        print(f"  Extracted {extracted} mp4s into {target_dir} (total={len(list(target_dir.glob('*.mp4')))})")
        cache_vol.commit()

    train_vids_dir = ds_root / "videos_trainval"
    test_vids_dir = ds_root / "videos_tvgbench"
    ensure_zip_subset("TimeRFT_data.zip", train_vids_dir, need_trainval_vnames)
    ensure_zip_subset("TVGBench.zip", test_vids_dir, need_test_vnames)

    # ------------------------------------------------------------------
    # Stage 2: Build strictly video-disjoint Train / Val / Test splits
    # ------------------------------------------------------------------
    all_tv_records = load_timer1_train_records(train_anno_path, train_vids_dir, max_duration_s=120.0)
    rng_split = random.Random(seed)
    rng_split.shuffle(all_tv_records)
    train_recs = all_tv_records[:train_videos_cap]
    val_recs = all_tv_records[train_videos_cap : train_videos_cap + val_videos_cap]
    test_recs = load_tvgbench_records(tvg_anno_path, test_vids_dir, max_duration_s=150.0, max_videos=test_videos_cap)

    # Guarantee zero video ID overlap across splits (filter test against train/val defensively)
    train_vids_set = {r["video_id"] for r in train_recs}
    val_vids_set = {r["video_id"] for r in val_recs}
    seen_tv = train_vids_set | val_vids_set
    test_recs = [r for r in test_recs if r["video_id"] not in seen_tv]
    test_vids_set = {r["video_id"] for r in test_recs}
    assert train_vids_set.isdisjoint(val_vids_set), "Train/Val video leakage!"
    assert seen_tv.isdisjoint(test_vids_set), "Train/Val/Test video leakage!"

    train_base = build_balanced_examples_from_records(
        train_recs, split="train", seed=seed, max_queries_per_video=1, absent_ratio=0.35
    )
    val_base = build_balanced_examples_from_records(
        val_recs, split="val", seed=seed + 1, max_queries_per_video=1, absent_ratio=0.35
    )
    test_base = build_balanced_examples_from_records(
        test_recs, split="test", seed=seed + 2, max_queries_per_video=1, absent_ratio=0.35
    )

    comp_dir = ds_root / "composed_multi_v1"
    train_multi_exs = build_composed_multi_examples(
        [e for e in train_base if e.is_present], comp_dir, num_multi=train_multi, split="train", seed=seed
    )
    val_multi_exs = build_composed_multi_examples(
        [e for e in val_base if e.is_present], comp_dir, num_multi=val_multi, split="val", seed=seed + 1
    )
    test_multi_exs = build_composed_multi_examples(
        [e for e in test_base if e.is_present], comp_dir, num_multi=test_multi, split="test", seed=seed + 2
    )

    splits: dict[str, list[TemporalExample]] = {
        "train": train_base + train_multi_exs,
        "val": val_base + val_multi_exs,
        "test": test_base + test_multi_exs,
    }
    for sname, exs in splits.items():
        c_s = sum(1 for e in exs if e.kind == "single")
        c_m = sum(1 for e in exs if e.kind == "multi")
        c_a = sum(1 for e in exs if e.kind == "absent")
        print(f"[2/6] Split {sname:<5}: total={len(exs)} (single={c_s}, multi={c_m}, absent={c_a})")

    # Parallel ffmpeg frame extraction (cached per video_id)
    frames_root = ds_root / f"frames_fps{fps}_max{max_frames}_s{max_side}"
    unique_vids: dict[str, tuple[str, float]] = {}
    for exs in splits.values():
        for ex in exs:
            if ex.video_id not in unique_vids and ex.video_path:
                unique_vids[ex.video_id] = (ex.video_path, ex.duration)

    def _extract_one(item: tuple[str, tuple[str, float]]) -> tuple[str, list[str], list[float], float] | None:
        vid, (vpath, dur) = item
        fdir = frames_root / vid
        meta_file = fdir / "meta.json"
        if meta_file.is_file():
            m = json.loads(meta_file.read_text(encoding="utf-8"))
            if m.get("paths") and all(Path(p).is_file() for p in m["paths"]):
                return vid, m["paths"], m["timestamps"], float(m["duration"])
        try:
            paths, ts, actual_dur = extract_uniform_frames(
                vpath, fdir, fps=fps, max_frames=max_frames, max_side=max_side, duration=dur
            )
        except Exception as exc:
            print(f"  [warn] skipping corrupt/unreadable video {vid}: {exc}")
            return None
        meta_file.write_text(json.dumps({"paths": paths, "timestamps": ts, "duration": actual_dur}), encoding="utf-8")
        return vid, paths, ts, actual_dur

    t_frames = time.perf_counter()
    frame_map: dict[str, tuple[list[str], list[float], float]] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=12) as pool:
        for res_item in pool.map(_extract_one, unique_vids.items()):
            if res_item is not None:
                vid, paths, ts, actual_dur = res_item
                frame_map[vid] = (paths, ts, actual_dur)
    print(f"[2/6] Frames ready for {len(frame_map)}/{len(unique_vids)} unique videos in {time.perf_counter()-t_frames:.1f}s")

    for sname in list(splits.keys()):
        kept = []
        for ex in splits[sname]:
            if ex.video_id not in frame_map:
                continue
            paths, ts, actual_dur = frame_map[ex.video_id]
            ex.frame_paths = paths
            ex.frame_timestamps = ts
            ex.duration = actual_dur
            kept.append(ex)
        splits[sname] = kept

    manifests_dir = ds_root / "manifests_v1"
    for sname, exs in splits.items():
        save_examples_jsonl(exs, manifests_dir / f"{sname}.jsonl")
    cache_vol.commit()

    # ------------------------------------------------------------------
    # Stage 3: Load Qwen4-35B-A3B & extract cached (V, Q, q) hidden states
    # ------------------------------------------------------------------
    feat_root = Path(f"/cache/features/qwen4_timer1_v1_fps{fps}_max{max_frames}_s{max_side}")
    feat_root.mkdir(parents=True, exist_ok=True)

    all_examples = splits["train"] + splits["val"] + splits["test"]
    missing_feat_ids = [ex.example_id for ex in all_examples if not (feat_root / f"{ex.example_id}.pt").is_file()]

    t_load = time.perf_counter()
    local_model_dir = snapshot_download(QWEN4_MODEL_ID, revision=QWEN4_REVISION)
    processor = AutoProcessor.from_pretrained(local_model_dir, trust_remote_code=True)
    model = AutoModelForImageTextToText.from_pretrained(
        local_model_dir,
        dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        device_map="cuda:0",
        trust_remote_code=True,
    )
    model.eval()
    vis_start_id = int(model.config.vision_start_token_id)
    vis_end_id = int(model.config.vision_end_token_id)
    hidden_dim = int(model.config.get_text_config().hidden_size)
    print(
        f"[3/6] Loaded {QWEN4_MODEL_ID} in {time.perf_counter()-t_load:.1f}s | "
        f"VRAM={torch.cuda.memory_allocated()/1e9:.1f} GB | missing_features={len(missing_feat_ids)}/{len(all_examples)}"
    )

    prefill_latencies_ms: dict[str, float] = {}
    t_ext = time.perf_counter()
    n_extracted = 0
    for idx, ex in enumerate(all_examples):
        fpath = feat_root / f"{ex.example_id}.pt"
        if fpath.is_file():
            continue
        imgs = [Image.open(p).convert("RGB") for p in ex.frame_paths]
        msgs = build_timestamped_frame_messages(ex.frame_timestamps, ex.query)
        inps = prepare_qwen4_inputs(processor, msgs, images=imgs, enable_thinking=False)
        inps = {k: v.to("cuda:0") if torch.is_tensor(v) else v for k, v in inps.items()}

        torch.cuda.synchronize()
        t_p = time.perf_counter()
        with torch.no_grad():
            h = model.model(**inps, use_cache=False).last_hidden_state
            feats = extract_temporal_features(
                h,
                inps["input_ids"],
                inps.get("attention_mask"),
                vision_start_token_id=vis_start_id,
                vision_end_token_id=vis_end_id,
            )
        torch.cuda.synchronize()
        p_ms = (time.perf_counter() - t_p) * 1000.0
        # Skip the first 2 Triton JIT warmup calls from latency stats
        if n_extracted >= 2:
            prefill_latencies_ms[ex.example_id] = p_ms

        payload = {
            "frame_states": feats.frame_states[0].detach().to(torch.float16).cpu(),
            "query_states": feats.query_states[0].detach().to(torch.float16).cpu(),
            "decision_state": feats.decision_state[0].detach().to(torch.float16).cpu(),
            "frame_timestamps": torch.tensor(ex.frame_timestamps[: feats.frame_counts[0]], dtype=torch.float32),
            "duration": float(ex.duration),
            "prefill_ms": float(p_ms),
        }
        torch.save(payload, fpath)
        n_extracted += 1
        if n_extracted % 100 == 0:
            avg_s = (time.perf_counter() - t_ext) / n_extracted
            print(f"  Extracted {n_extracted}/{len(missing_feat_ids)} ({avg_s:.2f}s/ex, last prefill={p_ms:.0f}ms)")
            cache_vol.commit()

    if n_extracted > 0:
        cache_vol.commit()
    print(f"[3/6] Feature cache complete ({n_extracted} newly extracted in {time.perf_counter()-t_ext:.1f}s)")

    # ------------------------------------------------------------------
    # Stage 4: Evaluate Fair Base Qwen4 Zero-Shot (Arm 1a No-Think & Arm 1b Thinking)
    # ------------------------------------------------------------------
    # Build deterministic stratified subsets of sealed test split for fair apples-to-apples comparison
    test_singles = [e for e in splits["test"] if e.kind == "single"]
    test_multis = [e for e in splits["test"] if e.kind == "multi"]
    test_absents = [e for e in splits["test"] if e.kind == "absent"]

    n_s = min(len(test_singles), max(1, int(round(arm1_nothink_n * 0.42))))
    n_m = min(len(test_multis), max(1, int(round(arm1_nothink_n * 0.25))))
    n_a = min(len(test_absents), max(1, arm1_nothink_n - n_s - n_m))
    arm1_subset = test_singles[:n_s] + test_multis[:n_m] + test_absents[:n_a]
    arm1_subset_ids = {e.example_id for e in arm1_subset}

    tk_each = max(1, arm1_think_n // 3)
    arm1_think_subset = test_singles[:tk_each] + test_multis[:tk_each] + test_absents[:tk_each]
    arm1_think_ids = {e.example_id for e in arm1_think_subset}

    def eval_base_generative(
        subset: list[TemporalExample], *, enable_thinking: bool, max_new_tokens: int
    ) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        preds = []
        samples = []
        for idx, ex in enumerate(subset):
            imgs = [Image.open(p).convert("RGB") for p in ex.frame_paths]
            msgs = build_timestamped_frame_messages(ex.frame_timestamps, ex.query, system_prompt=SYSTEM_PROMPT_JSON)
            inps = prepare_qwen4_inputs(processor, msgs, images=imgs, enable_thinking=enable_thinking)
            inps = {k: v.to("cuda:0") if torch.is_tensor(v) else v for k, v in inps.items()}
            prompt_len = inps["input_ids"].shape[1]

            torch.cuda.synchronize()
            t_g = time.perf_counter()
            with torch.no_grad():
                gen_ids = model.generate(**inps, max_new_tokens=max_new_tokens, do_sample=False)
            torch.cuda.synchronize()
            gen_ms = (time.perf_counter() - t_g) * 1000.0
            raw_text = processor.tokenizer.decode(gen_ids[0, prompt_len:], skip_special_tokens=True).strip()
            # If thinking mode emitted </think>, parse the final answer after </think>
            answer_text = raw_text.split("</think>", 1)[-1].strip() if "</think>" in raw_text else raw_text
            pred = parse_generative_ranges(answer_text, ex.duration, latency_ms=gen_ms)
            preds.append(pred)
            if idx < 6 or (ex.kind == "multi" and len(samples) < 10):
                samples.append(
                    {
                        "id": ex.example_id,
                        "kind": ex.kind,
                        "query": ex.query,
                        "gold": [s.to_pair() for s in ex.gold_spans],
                        "raw": answer_text[:180],
                        "parsed": pred.to_json_ranges(),
                        "ms": round(gen_ms, 1),
                    }
                )
        return evaluate_predictions(subset, preds), samples

    print(f"[4/6] Running Arm 1a (Fair Base Qwen4 No-Think) on {len(arm1_subset)} sealed test examples...")
    arm1a_metrics, arm1a_samples = eval_base_generative(arm1_subset, enable_thinking=False, max_new_tokens=96)
    print(
        f"  Arm 1a (No-Think) | F1@0.5={arm1a_metrics['event_micro']['iou_0.5']['f1']} "
        f"| Multi F1@0.5={arm1a_metrics['by_kind']['multi']['iou_0.5']['f1']} "
        f"| Absent FP={arm1a_metrics['abstention']['absent_fp_rate']} "
        f"| p50={arm1a_metrics['operational']['latency_p50_ms']}ms"
    )

    print(f"[4/6] Running Arm 1b (Base Qwen4 Thinking) on {len(arm1_think_subset)} sealed test examples...")
    arm1b_metrics, arm1b_samples = eval_base_generative(arm1_think_subset, enable_thinking=True, max_new_tokens=768)
    print(
        f"  Arm 1b (Thinking) | F1@0.5={arm1b_metrics['event_micro']['iou_0.5']['f1']} "
        f"| Multi F1@0.5={arm1b_metrics['by_kind']['multi']['iou_0.5']['f1']} "
        f"| Absent FP={arm1b_metrics['abstention']['absent_fp_rate']} "
        f"| p50={arm1b_metrics['operational']['latency_p50_ms']}ms"
    )

    # Free Qwen4 from GPU before fast Arm 3 head training & sweeps
    del model
    torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # Stage 5: Train Arm 3 (TemporalDecisionHead on Frozen Qwen4 features)
    # ------------------------------------------------------------------
    def load_split_cache(exs: list[TemporalExample]) -> list[tuple[TemporalExample, dict[str, Any]]]:
        loaded = []
        for ex in exs:
            d = torch.load(feat_root / f"{ex.example_id}.pt", map_location="cpu", weights_only=True)
            loaded.append((ex, d))
        return loaded

    train_data = load_split_cache(splits["train"])
    val_data = load_split_cache(splits["val"])
    test_data = load_split_cache(splits["test"])

    def collate_feature_batch(
        items: list[tuple[TemporalExample, dict[str, Any]]], device: str = "cuda:0"
    ) -> dict[str, Any]:
        bsz = len(items)
        max_t = max(d["frame_states"].shape[0] for _, d in items)
        max_q = max(d["query_states"].shape[0] for _, d in items)
        dim = items[0][1]["frame_states"].shape[-1]

        f_states = torch.zeros((bsz, max_t, dim), dtype=torch.float32)
        f_mask = torch.zeros((bsz, max_t), dtype=torch.bool)
        f_ts = torch.zeros((bsz, max_t), dtype=torch.float32)
        q_states = torch.zeros((bsz, max_q, dim), dtype=torch.float32)
        q_mask = torch.zeros((bsz, max_q), dtype=torch.bool)
        d_states = torch.zeros((bsz, dim), dtype=torch.float32)
        durs = torch.zeros(bsz, dtype=torch.float32)
        gold_spans_batch: list[list[tuple[float, float]]] = []

        for i, (ex, d) in enumerate(items):
            t_i = d["frame_states"].shape[0]
            q_i = d["query_states"].shape[0]
            f_states[i, :t_i] = d["frame_states"].float()
            f_mask[i, :t_i] = True
            f_ts[i, :t_i] = d["frame_timestamps"].float()
            q_states[i, :q_i] = d["query_states"].float()
            q_mask[i, :q_i] = True
            d_states[i] = d["decision_state"].float()
            durs[i] = float(d["duration"])
            gold_spans_batch.append([(s.start, s.end) for s in ex.gold_spans])

        return {
            "frame_states": f_states.to(device),
            "frame_mask": f_mask.to(device),
            "frame_timestamps": f_ts.to(device),
            "query_states": q_states.to(device),
            "query_mask": q_mask.to(device),
            "decision_state": d_states.to(device),
            "durations": durs.to(device),
            "gold_spans": gold_spans_batch,
            "examples": [ex for ex, _ in items],
            "raw_items": items,
        }

    def collect_head_outputs(
        head_model: TemporalDecisionHead, items: list[tuple[TemporalExample, dict[str, Any]]]
    ) -> list[dict[str, Any]]:
        head_model.eval()
        results = []
        with torch.no_grad():
            for start in range(0, len(items), batch_size):
                batch = collate_feature_batch(items[start : start + batch_size])
                torch.cuda.synchronize()
                th0 = time.perf_counter()
                out = head_model(
                    batch["frame_states"],
                    batch["frame_timestamps"],
                    batch["durations"],
                    batch["query_states"],
                    batch["decision_state"],
                    frame_mask=batch["frame_mask"],
                    query_mask=batch["query_mask"],
                )
                torch.cuda.synchronize()
                per_ex_head_ms = ((time.perf_counter() - th0) * 1000.0) / len(batch["examples"])
                targs = build_bin_targets(batch["frame_timestamps"], batch["gold_spans"], frame_mask=batch["frame_mask"])
                for bi, (ex, d) in enumerate(batch["raw_items"]):
                    t_i = int(batch["frame_mask"][bi].sum().item())
                    prefill_ms = float(d.get("prefill_ms", 0.0))
                    results.append(
                        {
                            "example": ex,
                            "present_logit": float(out["present_logit"][bi].cpu().item()),
                            "active_logits": out["active_logits"][bi, :t_i].cpu().numpy(),
                            "start_logits": out["start_logits"][bi, :t_i].cpu().numpy(),
                            "end_logits": out["end_logits"][bi, :t_i].cpu().numpy(),
                            "boundary_offsets": out["boundary_offsets"][bi, :t_i].cpu().numpy(),
                            "timestamps": batch["frame_timestamps"][bi, :t_i].cpu().numpy(),
                            "duration": float(batch["durations"][bi].cpu().item()),
                            "y_present": float(targs["y_present"][bi].cpu().item()),
                            "y_active": targs["y_active"][bi, :t_i].cpu().numpy(),
                            "y_start": targs["y_start"][bi, :t_i].cpu().numpy(),
                            "y_end": targs["y_end"][bi, :t_i].cpu().numpy(),
                            "head_ms": per_ex_head_ms,
                            "total_ms": prefill_ms + per_ex_head_ms,
                        }
                    )
        return results

    def decode_collected(
        collected: list[dict[str, Any]], cfg: TemporalDecisionConfig, *, include_prefill_ms: bool = True
    ) -> list[Any]:
        out_preds = []
        t_p = max(cfg.temperature_present, 1e-3)
        t_a = max(cfg.temperature_active, 1e-3)
        t_b = max(cfg.temperature_boundary, 1e-3)
        for rec in collected:
            probs = {
                "p_present": torch.tensor([1.0 / (1.0 + math.exp(-rec["present_logit"] / t_p))]),
                "p_active": torch.sigmoid(torch.tensor(rec["active_logits"], dtype=torch.float32) / t_a).unsqueeze(0),
                "p_start": torch.sigmoid(torch.tensor(rec["start_logits"], dtype=torch.float32) / t_b).unsqueeze(0),
                "p_end": torch.sigmoid(torch.tensor(rec["end_logits"], dtype=torch.float32) / t_b).unsqueeze(0),
                "boundary_offsets": torch.tensor(rec["boundary_offsets"], dtype=torch.float32).unsqueeze(0),
            }
            lat = rec["total_ms"] if include_prefill_ms else rec["head_ms"]
            dec = decode_from_config(probs, rec["timestamps"], rec["duration"], cfg, batch_index=0, latency_ms=lat)
            out_preds.append(dec)
        return out_preds

    head_cfg = TemporalDecisionConfig(
        backbone_dim=hidden_dim,
        head_dim=512,
        num_heads=8,
        num_layers=2,
        dropout=0.15,
        backbone_model_id=QWEN4_MODEL_ID,
    )
    head = TemporalDecisionHead(head_cfg).to("cuda:0")
    loss_fn = TemporalDecisionLoss(
        w_present=1.5, w_active_bce=1.0, w_active_dice=1.2, w_boundary=0.5, w_offset=0.5
    )
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=2e-2)
    total_steps = epochs * max(1, math.ceil(len(train_data) / batch_size))
    warmup_steps = max(1, int(0.1 * total_steps))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return max(0.05, 0.5 * (1.0 + math.cos(math.pi * prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    best_val_score = -1.0
    best_state = None
    history = []
    rng_train = random.Random(seed)
    t_train = time.perf_counter()

    for ep in range(1, epochs + 1):
        head.train()
        order = list(train_data)
        rng_train.shuffle(order)
        ep_loss = 0.0
        n_batches = 0
        for start in range(0, len(order), batch_size):
            batch = collate_feature_batch(order[start : start + batch_size])
            targs = build_bin_targets(batch["frame_timestamps"], batch["gold_spans"], frame_mask=batch["frame_mask"])
            opt.zero_grad(set_to_none=True)
            out = head(
                batch["frame_states"],
                batch["frame_timestamps"],
                batch["durations"],
                batch["query_states"],
                batch["decision_state"],
                frame_mask=batch["frame_mask"],
                query_mask=batch["query_mask"],
            )
            losses = loss_fn(out, targs, frame_mask=batch["frame_mask"])
            losses["loss"].backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
            opt.step()
            sched.step()
            ep_loss += float(losses["loss"].item())
            n_batches += 1

        # Evaluate on val split every 2 epochs (and final epoch)
        if ep % 2 == 0 or ep == epochs:
            val_coll = collect_head_outputs(head, val_data)
            val_preds = decode_collected(val_coll, head_cfg)
            val_rep = evaluate_predictions([r["example"] for r in val_coll], val_preds)
            f1_05 = val_rep["event_micro"]["iou_0.5"]["f1"]
            f1_03 = val_rep["event_micro"]["iou_0.3"]["f1"]
            abs_acc = val_rep["abstention"]["absent_accuracy"]
            brier = val_rep["calibration"]["presence_brier"]
            score = f1_05 + 0.35 * abs_acc - 0.25 * brier
            history.append(
                {
                    "epoch": ep,
                    "train_loss": round(ep_loss / max(1, n_batches), 4),
                    "val_f1_0.3": f1_03,
                    "val_f1_0.5": f1_05,
                    "val_absent_acc": abs_acc,
                    "val_brier": brier,
                }
            )
            if score > best_val_score:
                best_val_score = score
                best_state = {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}

    assert best_state is not None
    head.load_state_dict(best_state)
    print(f"[5/6] Arm 3 head trained in {time.perf_counter()-t_train:.1f}s | best_val_score={best_val_score:.4f}")

    # Post-hoc temperature calibration + threshold tuning STRICTLY on validation set!
    val_coll = collect_head_outputs(head, val_data)
    cal = fit_temperature_calibration(
        present_logits=np.array([r["present_logit"] for r in val_coll]),
        present_targets=np.array([r["y_present"] for r in val_coll]),
        active_logits=np.concatenate([r["active_logits"] for r in val_coll]),
        active_targets=np.concatenate([r["y_active"] for r in val_coll]),
        boundary_logits=np.concatenate([r["start_logits"] for r in val_coll] + [r["end_logits"] for r in val_coll]),
        boundary_targets=np.concatenate([r["y_start"] for r in val_coll] + [r["y_end"] for r in val_coll]),
    )
    head_cfg.temperature_present = round(cal.temperature_present, 4)
    head_cfg.temperature_active = round(cal.temperature_active, 4)
    head_cfg.temperature_boundary = round(cal.temperature_boundary, 4)

    # Clean validation grid search over decode thresholds
    best_thr_score = -1.0
    best_thrs = (0.5, 0.5, 0.3)
    val_exs = [r["example"] for r in val_coll]
    for p_thr in (0.35, 0.45, 0.5, 0.55, 0.65):
        for hi_thr in (0.35, 0.45, 0.5, 0.6):
            lo_thr = round(max(0.15, hi_thr - 0.2), 2)
            head_cfg.present_threshold = p_thr
            head_cfg.active_high_threshold = hi_thr
            head_cfg.active_low_threshold = lo_thr
            vp = decode_collected(val_coll, head_cfg)
            vr = evaluate_predictions(val_exs, vp)
            sc = vr["event_micro"]["iou_0.5"]["f1"] + 0.3 * vr["abstention"]["absent_accuracy"]
            if sc > best_thr_score:
                best_thr_score = sc
                best_thrs = (p_thr, hi_thr, lo_thr)

    head_cfg.present_threshold, head_cfg.active_high_threshold, head_cfg.active_low_threshold = best_thrs
    head.config = head_cfg

    ckpt_dir = Path("/cache/checkpoints/arm3_qwen4_frozen_head_v1")
    head.save_pretrained(str(ckpt_dir))
    cache_vol.commit()

    # ------------------------------------------------------------------
    # Stage 6: Sealed Test Evaluation (Full + Matched Arm 1a & Arm 1b Subsets)
    # ------------------------------------------------------------------
    test_coll = collect_head_outputs(head, test_data)
    test_preds_full = decode_collected(test_coll, head_cfg, include_prefill_ms=True)
    test_preds_head_only_lat = decode_collected(test_coll, head_cfg, include_prefill_ms=False)

    arm3_full_metrics = evaluate_predictions([r["example"] for r in test_coll], test_preds_full)

    # Matched subsets for exact apples-to-apples comparison with Arm 1a & Arm 1b
    coll_by_id = {r["example"].example_id: (r, p) for r, p in zip(test_coll, test_preds_full)}
    arm3_on_1a_metrics = evaluate_predictions(
        arm1_subset, [coll_by_id[e.example_id][1] for e in arm1_subset]
    )
    arm3_on_1b_metrics = evaluate_predictions(
        arm1_think_subset, [coll_by_id[e.example_id][1] for e in arm1_think_subset]
    )

    # Sample Arm 3 predictions for qualitative inspection
    arm3_samples = []
    for ex in arm1_subset[:6] + [e for e in arm1_subset if e.kind == "multi"][:4]:
        _, pred = coll_by_id[ex.example_id]
        arm3_samples.append(
            {
                "id": ex.example_id,
                "kind": ex.kind,
                "query": ex.query,
                "gold": [s.to_pair() for s in ex.gold_spans],
                "p_present": round(pred.p_present, 4),
                "pred_spans": [s.to_dict() for s in pred.spans],
                "total_ms": pred.latency_ms,
            }
        )

    head_ms_p50 = float(np.percentile([p.latency_ms for p in test_preds_head_only_lat if p.latency_ms is not None], 50))
    # Filter out warmup outliers (>5000ms) for clean steady-state prefill latency report
    warm_totals = [p.latency_ms for p in test_preds_full if p.latency_ms is not None and p.latency_ms < 5000.0]

    summary = {
        "model": QWEN4_MODEL_ID,
        "revision": QWEN4_REVISION,
        "gpu": torch.cuda.get_device_name(0),
        "dataset": {
            "source_train_val": "Boshenxx/TimeR1-Dataset (TimeRFT_data.zip, Apache-2.0)",
            "source_test": "Boshenxx/TimeR1-Dataset (TVGBench.zip, Apache-2.0, OOD sealed)",
            "splits": {k: len(v) for k, v in splits.items()},
            "manifest_sha256": {k: manifest_sha256(v) for k, v in splits.items()},
        },
        "calibration": {
            "temperature_present": head_cfg.temperature_present,
            "temperature_active": head_cfg.temperature_active,
            "temperature_boundary": head_cfg.temperature_boundary,
            "nll_present_before": round(cal.nll_present_before, 4),
            "nll_present_after": round(cal.nll_present_after, 4),
            "nll_active_before": round(cal.nll_active_before, 4),
            "nll_active_after": round(cal.nll_active_after, 4),
            "thresholds": {
                "present": head_cfg.present_threshold,
                "active_high": head_cfg.active_high_threshold,
                "active_low": head_cfg.active_low_threshold,
            },
        },
        "arm3_head_latency_p50_ms": round(head_ms_p50, 3),
        "arm3_warm_total_p50_ms": round(float(np.percentile(warm_totals, 50)), 2) if warm_totals else None,
        "arm3_warm_total_p95_ms": round(float(np.percentile(warm_totals, 95)), 2) if warm_totals else None,
        "arm3_full_sealed_test": arm3_full_metrics,
        "comparison_60_matched": {
            "arm1a_base_nothink": arm1a_metrics,
            "arm3_frozen_qwen4_head": arm3_on_1a_metrics,
        },
        "comparison_18_matched": {
            "arm1b_base_thinking": arm1b_metrics,
            "arm3_frozen_qwen4_head": arm3_on_1b_metrics,
        },
        "train_history": history,
        "arm1a_samples": arm1a_samples,
        "arm1b_samples": arm1b_samples,
        "arm3_samples": arm3_samples,
        "checkpoint_volume_path": str(ckpt_dir),
        "elapsed_total_s": round(time.perf_counter() - t0, 1),
    }

    rep_path = Path("/cache/results/arm3_qwen4_report.json")
    rep_path.parent.mkdir(parents=True, exist_ok=True)
    rep_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    cache_vol.commit()

    print("[6/6] COMPLETE! Headline comparison on 60 matched sealed TVGBench examples:")
    print(
        f"  Arm 1a (Base No-Think): F1@0.5={arm1a_metrics['event_micro']['iou_0.5']['f1']} | "
        f"Multi F1@0.5={arm1a_metrics['by_kind']['multi']['iou_0.5']['f1']} | "
        f"Absent FP={arm1a_metrics['abstention']['absent_fp_rate']} | "
        f"Brier={arm1a_metrics['calibration']['presence_brier']} | "
        f"p50={arm1a_metrics['operational']['latency_p50_ms']}ms"
    )
    print(
        f"  Arm 3  (System 1 Head): F1@0.5={arm3_on_1a_metrics['event_micro']['iou_0.5']['f1']} | "
        f"Multi F1@0.5={arm3_on_1a_metrics['by_kind']['multi']['iou_0.5']['f1']} | "
        f"Absent FP={arm3_on_1a_metrics['abstention']['absent_fp_rate']} | "
        f"Brier={arm3_on_1a_metrics['calibration']['presence_brier']} | "
        f"warm p50={summary['arm3_warm_total_p50_ms']}ms (head={head_ms_p50:.2f}ms)"
    )
    return summary


@app.local_entrypoint()
def main(
    train_videos_cap: int = 380,
    val_videos_cap: int = 80,
    test_videos_cap: int = 130,
    train_multi: int = 120,
    val_multi: int = 30,
    test_multi: int = 40,
) -> None:
    res = run_arm3_pipeline.remote(
        train_videos_cap=train_videos_cap,
        val_videos_cap=val_videos_cap,
        test_videos_cap=test_videos_cap,
        train_multi=train_multi,
        val_multi=val_multi,
        test_multi=test_multi,
    )
    out_local = Path("competition/temporal_s1/arm3_qwen4_report.json")
    out_local.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Saved report locally to {out_local}")
    print("Full sealed test Arm 3:", json.dumps(res["arm3_full_sealed_test"], indent=2))
