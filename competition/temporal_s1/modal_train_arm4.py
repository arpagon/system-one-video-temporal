"""Modal 1xB200 pipeline for Halo Arm 4 (End-to-End Qwen4-35B-A3B Language LoRA + Multi-Layer TemporalDecisionHead).

Executes:
  1. Scaled data preparation on persistent cache volume `halo-qwen4-cache`:
     - Keeps exact video-disjoint `val` (190) and sealed OOD `TVGBench` `test` (288) from Arm 3 (identical SHA-256).
     - Scales `TimeRFT` training videos from 380 -> 1,200 unique videos (~2,100 balanced single/multi/absent rows).
     - Streams ~70 real unedited multi-span `jwnt4/qvhighlights-val` videos (eval-only, zero training leakage).
  2. Real Halo Post-Training via `scripts/training/temporal_decision.py` + `examples/sft/qwen4/qwen4-35b-a3b-1gpu-temporal-s1.yaml`:
     - Stage 1: Frozen `query_first` multi-layer (-17, -9, -1) + local-conv head warm-start (also yields Arm 3b ablation).
     - Stage 2: Joint Language-Only PEFT LoRA (QSA + GatedDeltaNet) + TemporalDecisionHead + interleaved UltraChat/math/tool anchor.
     - Stage 3: Strict validation-split post-hoc temperature calibration & threshold optimization.
  3. Comprehensive Evaluation:
     - Arm 3b (warm-started frozen multi-layer head) vs Arm 4 (Halo LoRA + head) on full 288 sealed TVGBench (by_kind + by_domain + matched 60/18).
     - Base Qwen4 No-Think vs Arm 4 on real unedited multi-span `QVHighlights-val`.
     - Halo 40-item General Check: Base Qwen4 (`disable_adapter()`) vs Arm 4 Tuned Qwen4 (+LoRA).

Usage (from /home/arpagon/Workspace/arpagon/halo):
    modal run competition/temporal_s1/modal_train_arm4.py
"""

from __future__ import annotations

import concurrent.futures
import json
import os
import random
import subprocess
import tarfile
import time
import urllib.request
import zipfile
from pathlib import Path
from typing import Any

import modal

APP_NAME = "halo-qwen4-temporal-s1-arm4"
CACHE_VOLUME_NAME = "halo-qwen4-cache"
QWEN4_MODEL_ID = "Qwen/Qwen4-35B-A3B"
QWEN4_REVISION = "849378c8db0d4537b7c6731738147378729d8920"

TIMER1_TRAIN_ANNO_URL = (
    "https://raw.githubusercontent.com/xiaomi-research/Time-R1/main/dataset/timer1/annotations/train_2k5.json"
)
TIMER1_TVGBENCH_ANNO_URL = (
    "https://raw.githubusercontent.com/xiaomi-research/Time-R1/main/dataset/timer1/annotations/tvgbench.json"
)
QVH_ANNO_URL = "https://huggingface.co/datasets/jwnt4/qvhighlights-val/resolve/main/highlight_val_release.jsonl"
QVH_TAR_URL = "https://huggingface.co/datasets/jwnt4/qvhighlights-val/resolve/main/videos.tar.gz"

REPO_ROOT = Path(__file__).resolve().parents[2]

app = modal.App(APP_NAME)
cache_vol = modal.Volume.from_name(CACHE_VOLUME_NAME, create_if_missing=True)

# Reuses the exact cached image layers from modal_qwen4_smoke.py & modal_train_arm3.py,
# adding only peft + datasets + pyyaml as a fast incremental layer.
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
    .pip_install("peft>=0.15.0", "datasets>=3.0.0", "pyyaml")
    .env(
        {
            "HF_HOME": "/cache/hf",
            "HF_HUB_ENABLE_HF_TRANSFER": "0",
            "TOKENIZERS_PARALLELISM": "false",
        }
    )
    .add_local_dir(
        local_path=str(REPO_ROOT / "competition/temporal_s1"),
        remote_path="/root/halo/competition/temporal_s1",
        ignore=["__pycache__", "*.pyc", "*.json"],
    )
    .add_local_dir(
        local_path=str(REPO_ROOT / "halo"),
        remote_path="/root/halo/halo",
        ignore=["__pycache__", "*.pyc"],
    )
    .add_local_dir(
        local_path=str(REPO_ROOT / "scripts/training"),
        remote_path="/root/halo/scripts/training",
        ignore=["__pycache__", "*.pyc"],
    )
    .add_local_dir(
        local_path=str(REPO_ROOT / "examples/sft/qwen4"),
        remote_path="/root/halo/examples/sft/qwen4",
    )
)


class _HTTPRangeFile:
    """Seekable HTTP Range reader so zipfile extracts only requested MP4 entries without downloading 25 GB."""

    def __init__(self, url: str) -> None:
        self.url = url
        req = urllib.request.Request(url, method="HEAD")
        with urllib.request.urlopen(req, timeout=30) as resp:
            self.size = int(resp.headers["Content-Length"])
        self.pos = 0

    def seekable(self) -> bool:
        return True

    def readable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = 0) -> int:
        if whence == 0:
            self.pos = offset
        elif whence == 1:
            self.pos += offset
        elif whence == 2:
            self.pos = self.size + offset
        self.pos = max(0, min(self.size, self.pos))
        return self.pos

    def read(self, n: int = -1) -> bytes:
        if self.pos >= self.size:
            return b""
        end = self.size - 1 if n < 0 else min(self.size - 1, self.pos + n - 1)
        req = urllib.request.Request(self.url, headers={"Range": f"bytes={self.pos}-{end}"})
        with urllib.request.urlopen(req, timeout=90) as resp:
            data = resp.read()
        self.pos += len(data)
        return data


def _extract_selected_mp4s_from_remote_zip(zip_url: str, needed_names: set[str], dest_dir: Path) -> int:
    dest_dir.mkdir(parents=True, exist_ok=True)
    missing = {name for name in needed_names if not (dest_dir / name).is_file()}
    if not missing:
        return 0
    print(f"  Streaming {len(missing)} new MP4s from {zip_url} via HTTP Range...")
    rf = _HTTPRangeFile(zip_url)
    extracted = 0
    with zipfile.ZipFile(rf) as zf:
        by_base = {Path(info.filename).name: info for info in zf.infolist() if info.filename.endswith(".mp4")}
        for idx, name in enumerate(sorted(missing)):
            info = by_base.get(name)
            if info is None:
                continue
            try:
                data = zf.read(info)
                (dest_dir / name).write_bytes(data)
                extracted += 1
            except Exception as exc:
                print(f"    [warn] failed extracting {name}: {exc}")
            if (idx + 1) % 150 == 0:
                print(f"    extracted {extracted}/{len(missing)} MP4s...")
    return extracted


def _stream_qvhighlights_subset(
    jsonl_path: Path,
    dest_dir: Path,
    *,
    target_videos: int = 65,
) -> int:
    """Stream videos.tar.gz sequentially and stop as soon as `target_videos` (prioritizing multi-span) are saved."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    existing = list(dest_dir.glob("*.mp4"))
    if len(existing) >= target_videos:
        print(f"  QVHighlights cache already has {len(existing)} MP4s; skipping stream.")
        return len(existing)

    # Identify all valid vids and mark which ones have native multi-span queries
    multi_vids: set[str] = set()
    all_vids: set[str] = set()
    with open(jsonl_path, encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            vid = str(row.get("vid") or "").strip()
            wins = row.get("relevant_windows") or []
            if vid and wins:
                all_vids.add(vid)
                if len(wins) >= 2:
                    multi_vids.add(vid)

    print(
        f"  Streaming QVHighlights-val videos.tar.gz (target={target_videos}, multi_pool={len(multi_vids)})..."
    )
    saved = len(existing)
    multi_saved = sum(1 for p in existing if p.stem in multi_vids)
    min_multi = min(40, target_videos - 15)

    req = urllib.request.Request(QVH_TAR_URL)
    scanned = 0
    with urllib.request.urlopen(req, timeout=180) as resp:
        with tarfile.open(fileobj=resp, mode="r|gz") as tf:
            for member in tf:
                if saved >= target_videos or scanned >= 600:
                    break
                if not member.isfile() or not member.name.endswith(".mp4"):
                    continue
                scanned += 1
                base = Path(member.name).name
                stem = Path(base).stem
                if stem not in all_vids:
                    continue
                out_path = dest_dir / base
                if out_path.is_file():
                    continue
                is_multi = stem in multi_vids
                # Reserve slots so at least `min_multi` videos have real unedited multi-span queries
                if not is_multi and (saved - multi_saved) >= (target_videos - min_multi):
                    continue
                fobj = tf.extractfile(member)
                if fobj is None:
                    continue
                out_path.write_bytes(fobj.read())
                saved += 1
                if is_multi:
                    multi_saved += 1
                if saved % 15 == 0:
                    print(f"    streamed {saved}/{target_videos} QVHighlights MP4s (multi={multi_saved})...")
    print(f"  QVHighlights subset ready: {saved} MP4s (native multi-span videos={multi_saved})")
    return saved


@app.function(
    image=image,
    gpu="B200",
    cpu=16.0,
    memory=163840,
    timeout=7200,
    volumes={"/cache": cache_vol},
)
def run_arm4_pipeline(
    train_videos_cap: int = 1200,
    train_multi: int = 260,
    qvhighlights_videos: int = 65,
    qvh_base_eval_n: int = 40,
    fps: float = 1.0,
    max_frames: int = 32,
    max_side: int = 280,
    warm_start_epochs: int = 12,
    num_train_epochs: float = 1.0,
    lora_r: int = 16,
    lora_alpha: int = 32,
    learning_rate: float = 3.0e-5,
    head_learning_rate: float = 1.5e-4,
    general_anchor_weight: float = 0.25,
    general_anchor_every: int = 4,
    seed: int = 42,
) -> dict[str, Any]:
    import sys

    sys.path.insert(0, "/root/halo")

    import numpy as np
    import torch

    from competition.temporal_s1.dataset_builder import (
        build_balanced_examples_from_records,
        build_composed_multi_examples,
        extract_uniform_frames,
        load_examples_jsonl,
        load_qvhighlights_records,
        load_timer1_train_records,
        manifest_sha256,
        save_examples_jsonl,
    )
    from competition.temporal_s1.eval_temporal_s1 import (
        eval_base_generative,
        eval_system1_single_pass,
    )
    from competition.temporal_s1.general_check import run_general_check
    from competition.temporal_s1.head import TemporalDecisionHead
    from competition.temporal_s1.schema import TemporalExample
    from halo.configs.temporal_decision import TemporalDecisionTrainingConfig
    from halo.log import configure_training_logging
    from halo.trainers.temporal_decision import HaloTemporalDecisionTrainer

    configure_training_logging()
    t0 = time.perf_counter()
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    print(
        f"[Arm4 1/4] GPU: {torch.cuda.get_device_name(0)} | VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB"
    )

    # ------------------------------------------------------------------
    # Stage 1: Reuse Arm 3 val & sealed TVGBench test, scale train -> 1,200 videos, prep QVHighlights-val
    # ------------------------------------------------------------------
    ds_root = Path("/cache/datasets/timer1")
    manifests_v1 = ds_root / "manifests_v1"
    manifests_v2 = ds_root / "manifests_v2"
    manifests_v2.mkdir(parents=True, exist_ok=True)
    frames_root = ds_root / f"frames_fps{fps}_max{max_frames}_s{max_side}"
    frames_root.mkdir(parents=True, exist_ok=True)

    val_examples = load_examples_jsonl(manifests_v1 / "val.jsonl")
    test_examples = load_examples_jsonl(manifests_v1 / "test.jsonl")
    val_vids = {ex.video_id for ex in val_examples}
    test_vids = {ex.video_id for ex in test_examples}
    # Also exclude parent videos used in val/test composed multi clips!
    for ex in val_examples + test_examples:
        for parent_vid in ex.metadata.get("composed_from", []):
            val_vids.add(str(parent_vid))

    train_anno_path = ds_root / "train_2k5.json"
    if not train_anno_path.exists():
        train_anno_path.write_bytes(urllib.request.urlopen(TIMER1_TRAIN_ANNO_URL, timeout=30).read())
    train_raw = json.loads(train_anno_path.read_text(encoding="utf-8"))

    # Gather all eligible <=120s TimeRFT videos strictly disjoint from val/test
    rng_sel = random.Random(seed)
    eligible_names = sorted(
        {
            Path(str(r["video"])).name
            for r in train_raw
            if 5.0 <= float(r.get("duration") or 0.0) <= 120.0
            and Path(str(r["video"])).stem not in val_vids
            and Path(str(r["video"])).stem not in test_vids
        }
    )
    rng_sel.shuffle(eligible_names)
    selected_train_names = set(eligible_names[:train_videos_cap])
    print(
        f"  Eligible disjoint TimeRFT train videos (<=120s): {len(eligible_names)} | selecting {len(selected_train_names)}"
    )

    train_zip_url = "https://huggingface.co/datasets/Boshenxx/TimeR1-Dataset/resolve/main/TimeRFT_data.zip"
    train_vdir = ds_root / "timerft_videos"
    _extract_selected_mp4s_from_remote_zip(train_zip_url, selected_train_names, train_vdir)

    all_train_records = load_timer1_train_records(train_anno_path, train_vdir, max_duration_s=120.0)
    train_records = [
        r
        for r in all_train_records
        if r["video_id"] not in val_vids and r["video_id"] not in test_vids and Path(r["video_path"]).name in selected_train_names
    ]
    print(f"  Loaded {len(train_records)} disjoint train video records")

    train_base = build_balanced_examples_from_records(
        train_records, split="train", seed=seed, max_queries_per_video=1, absent_ratio=0.38
    )
    train_pos = [ex for ex in train_base if ex.gold_spans]
    train_multi_exs = build_composed_multi_examples(
        train_pos,
        ds_root / "composed_multi_v2",
        num_multi=train_multi,
        split="train",
        seed=seed + 100,
    )
    train_examples = train_base + train_multi_exs

    # Strict zero-leakage assertion across train / val / test
    train_vid_set = {ex.video_id for ex in train_examples}
    assert train_vid_set.isdisjoint(val_vids), "Train/Val video leakage detected!"
    assert train_vid_set.isdisjoint(test_vids), "Train/Test video leakage detected!"

    train_manifest_path = manifests_v2 / "train.jsonl"
    val_manifest_path = manifests_v1 / "val.jsonl"
    test_manifest_path = manifests_v1 / "test.jsonl"
    save_examples_jsonl(train_examples, train_manifest_path)

    print(
        f"  Splits ready: train={len(train_examples)} "
        f"(single={sum(e.kind == 'single' for e in train_examples)}, "
        f"multi={sum(e.kind == 'multi' for e in train_examples)}, "
        f"absent={sum(e.kind == 'absent' for e in train_examples)}) | "
        f"val={len(val_examples)} | sealed_test={len(test_examples)}"
    )

    # Stream QVHighlights-val real unedited multi-span benchmark (eval-only!)
    qvh_root = Path("/cache/datasets/qvhighlights_val")
    qvh_root.mkdir(parents=True, exist_ok=True)
    qvh_anno_path = qvh_root / "highlight_val_release.jsonl"
    if not qvh_anno_path.exists():
        qvh_anno_path.write_bytes(urllib.request.urlopen(QVH_ANNO_URL, timeout=60).read())
    qvh_vdir = qvh_root / "videos"
    _stream_qvhighlights_subset(qvh_anno_path, qvh_vdir, target_videos=qvhighlights_videos)
    qvh_records = load_qvhighlights_records(qvh_anno_path, qvh_vdir, max_videos=qvhighlights_videos)
    qvh_examples = build_balanced_examples_from_records(
        qvh_records, split="test", seed=seed + 777, max_queries_per_video=2, absent_ratio=0.25
    )
    qvh_manifest_path = qvh_root / "test_qvhighlights.jsonl"
    save_examples_jsonl(qvh_examples, qvh_manifest_path)
    print(
        f"  QVHighlights-val unedited eval ready: total={len(qvh_examples)} "
        f"(single={sum(e.kind == 'single' for e in qvh_examples)}, "
        f"native_multi={sum(e.kind == 'multi' for e in qvh_examples)}, "
        f"absent={sum(e.kind == 'absent' for e in qvh_examples)})"
    )

    # Parallel ffmpeg frame extraction on 16 CPUs for all new videos (train + QVHighlights)
    unique_vids: dict[str, tuple[str, float]] = {}
    for ex in train_examples + val_examples + test_examples + qvh_examples:
        if ex.video_id not in unique_vids and ex.video_path:
            unique_vids[ex.video_id] = (ex.video_path, ex.duration)

    def _extract_one(item: tuple[str, tuple[str, float]]) -> str:
        vid, (vpath, dur) = item
        fdir = frames_root / vid
        meta = fdir / "meta.json"
        if meta.is_file():
            return "cached"
        paths, ts, actual_dur = extract_uniform_frames(
            vpath, fdir, fps=fps, max_frames=max_frames, max_side=max_side, duration=dur if dur > 0 else None
        )
        meta.write_text(json.dumps({"paths": paths, "timestamps": ts, "duration": actual_dur}), encoding="utf-8")
        return "extracted"

    t_f = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=12) as pool:
        statuses = list(pool.map(_extract_one, unique_vids.items()))
    print(
        f"  Frames ready ({len(unique_vids)} unique videos): "
        f"cached={statuses.count('cached')}, newly_extracted={statuses.count('extracted')} in {time.perf_counter() - t_f:.1f}s"
    )
    cache_vol.commit()

    # ------------------------------------------------------------------
    # Stage 2: Run Native Halo Arm 4 Trainer (YAML recipe + CLI overrides)
    # ------------------------------------------------------------------
    print("[Arm4 2/4] Launching HaloTemporalDecisionTrainer via examples/sft/qwen4/qwen4-35b-a3b-1gpu-temporal-s1.yaml")
    ckpt_dir = Path("/cache/checkpoints/arm4_qwen4_halo_v1")
    feat_cache_dir = Path(f"/cache/features/qwen4_arm4_qf_ml3_fps{fps}_max{max_frames}_s{max_side}")

    yaml_path = "/root/halo/examples/sft/qwen4/qwen4-35b-a3b-1gpu-temporal-s1.yaml"
    cfg = TemporalDecisionTrainingConfig.from_yaml_and_cli(
        [
            yaml_path,
            f"--train_manifest={train_manifest_path}",
            f"--val_manifest={val_manifest_path}",
            f"--frames_root={frames_root}",
            f"--feature_cache_dir={feat_cache_dir}",
            f"--output_dir={ckpt_dir}",
            f"--warm_start_head_epochs={warm_start_epochs}",
            f"--num_train_epochs={num_train_epochs}",
            f"--lora_r={lora_r}",
            f"--lora_alpha={lora_alpha}",
            f"--learning_rate={learning_rate}",
            f"--head_learning_rate={head_learning_rate}",
            f"--general_anchor_weight={general_anchor_weight}",
            f"--general_anchor_every={general_anchor_every}",
            f"--seed={seed}",
        ]
    )
    trainer = HaloTemporalDecisionTrainer(cfg)
    train_summary = trainer.train()
    cache_vol.commit()

    # ------------------------------------------------------------------
    # Stage 3: Full 4-Arm & Ablation Evaluation + QVHighlights + Halo General Check
    # ------------------------------------------------------------------
    print("[Arm4 3/4] Running sealed TVGBench (Arm 3b vs Arm 4), QVHighlights-val, and Halo General Check...")
    assert trainer.model is not None and trainer.processor is not None and trainer.head is not None
    model = trainer.model
    processor = trainer.processor
    arm4_head = trainer.head
    arm4_head.eval()

    # Build the exact same matched 60 and 18 TVGBench slices used in Arm 3's report for apples-to-apples comparison
    singles_t = [e for e in test_examples if e.kind == "single"]
    multis_t = [e for e in test_examples if e.kind == "multi"]
    absents_t = [e for e in test_examples if e.kind == "absent"]
    matched_60 = singles_t[:25] + multis_t[:15] + absents_t[:20]
    matched_18 = singles_t[:6] + multis_t[:6] + absents_t[:6]
    matched_60_ids = {e.example_id for e in matched_60}
    matched_18_ids = {e.example_id for e in matched_18}

    # 3a. Evaluate Arm 4 (LoRA + Head) on full 288 sealed TVGBench
    arm4_tvg_full, arm4_tvg_samples = eval_system1_single_pass(
        model,
        processor,
        arm4_head,
        test_examples,
        frames_root,
        fps=fps,
        max_frames=max_frames,
        max_side=max_side,
        seed=seed,
    )
    arm4_tvg_60, _ = eval_system1_single_pass(
        model,
        processor,
        arm4_head,
        matched_60,
        frames_root,
        fps=fps,
        max_frames=max_frames,
        max_side=max_side,
        seed=seed,
    )
    arm4_tvg_18, _ = eval_system1_single_pass(
        model,
        processor,
        arm4_head,
        matched_18,
        frames_root,
        fps=fps,
        max_frames=max_frames,
        max_side=max_side,
        seed=seed,
    )

    # 3b. Evaluate Arm 3b ablation (Frozen Qwen4 via disable_adapter + calibrated warm_start_head) on full 288 TVGBench
    ws_head_dir = ckpt_dir / "warm_start_head"
    arm3b_tvg_full = None
    if ws_head_dir.is_dir():
        ws_head = TemporalDecisionHead.from_pretrained(str(ws_head_dir), map_location=trainer.device)
        ws_head.eval()
        orig_head = trainer.head
        trainer.head = ws_head
        with model.disable_adapter():
            ws_val_rows = trainer.collect_live_logits(val_examples, frames_root)
            arm3b_cal = trainer.calibrate_and_tune_thresholds(ws_val_rows)
            ws_head.save_pretrained(str(ws_head_dir))
            arm3b_tvg_full, _ = eval_system1_single_pass(
                model,
                processor,
                ws_head,
                test_examples,
                frames_root,
                fps=fps,
                max_frames=max_frames,
                max_side=max_side,
                seed=seed,
            )
            arm3b_tvg_full["temperature_calibration"] = arm3b_cal
        trainer.head = orig_head

    # 3c. Evaluate real unedited multi-span QVHighlights-val (Arm 4 vs Base Qwen4 No-Think)
    arm4_qvh_full, arm4_qvh_samples = eval_system1_single_pass(
        model,
        processor,
        arm4_head,
        qvh_examples,
        frames_root,
        fps=fps,
        max_frames=max_frames,
        max_side=max_side,
        seed=seed,
    )
    qvh_multi = [e for e in qvh_examples if e.kind == "multi"]
    qvh_single = [e for e in qvh_examples if e.kind == "single"]
    qvh_absent = [e for e in qvh_examples if e.kind == "absent"]
    qvh_matched = qvh_multi[:20] + qvh_single[:10] + qvh_absent[:10]
    qvh_matched = qvh_matched[:qvh_base_eval_n]

    arm4_qvh_matched, _ = eval_system1_single_pass(
        model,
        processor,
        arm4_head,
        qvh_matched,
        frames_root,
        fps=fps,
        max_frames=max_frames,
        max_side=max_side,
        seed=seed,
    )
    with model.disable_adapter():
        base_qvh_matched, base_qvh_samples = eval_base_generative(
            model,
            processor,
            qvh_matched,
            frames_root,
            enable_thinking=False,
            max_new_tokens=96,
            fps=fps,
            max_frames=max_frames,
            max_side=max_side,
            seed=seed,
        )

    # 3d. Halo 40-item General Check: Base Qwen4 vs Arm 4 Tuned Qwen4 (+LoRA)
    print("[Arm4 4/4] Running Halo 40-item General Check (Base vs Tuned Arm 4)...")
    with model.disable_adapter():
        gc_base = run_general_check(model, processor, max_new_tokens=128)
    gc_tuned = run_general_check(model, processor, max_new_tokens=128)
    gc_delta = round(gc_tuned["overall_accuracy"] - gc_base["overall_accuracy"], 4)

    report: dict[str, Any] = {
        "model": QWEN4_MODEL_ID,
        "revision": QWEN4_REVISION,
        "gpu": torch.cuda.get_device_name(0),
        "checkpoint_volume_path": str(ckpt_dir),
        "dataset": {
            "train_count": len(train_examples),
            "val_count": len(val_examples),
            "test_tvgbench_count": len(test_examples),
            "test_qvhighlights_count": len(qvh_examples),
            "manifest_sha256": {
                "train_v2": manifest_sha256(train_examples),
                "val_v1": manifest_sha256(val_examples),
                "test_tvgbench_v1": manifest_sha256(test_examples),
                "test_qvhighlights": manifest_sha256(qvh_examples),
            },
        },
        "training_summary": train_summary,
        "tvgbench_sealed_288": {
            "arm3b_frozen_qf_multilayer": arm3b_tvg_full,
            "arm4_halo_lora_multilayer": arm4_tvg_full,
            "arm4_samples": arm4_tvg_samples,
        },
        "tvgbench_matched_60_arm4": arm4_tvg_60,
        "tvgbench_matched_18_arm4": arm4_tvg_18,
        "qvhighlights_unedited": {
            "arm4_full": arm4_qvh_full,
            "arm4_samples": arm4_qvh_samples,
            "matched_count": len(qvh_matched),
            "base_nothink_matched": base_qvh_matched,
            "arm4_matched": arm4_qvh_matched,
            "base_samples": base_qvh_samples,
        },
        "general_check": {
            "base": {k: v for k, v in gc_base.items() if k != "details"},
            "tuned": {k: v for k, v in gc_tuned.items() if k != "details"},
            "delta_overall": gc_delta,
            "base_details": gc_base["details"],
            "tuned_details": gc_tuned["details"],
        },
        "elapsed_total_s": round(time.perf_counter() - t0, 1),
    }

    res_dir = Path("/cache/results")
    res_dir.mkdir(parents=True, exist_ok=True)
    (res_dir / "arm4_qwen4_halo_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    cache_vol.commit()

    print(
        "=== ARM 4 COMPLETE ===\n"
        f"TVGBench-288 Arm 4: F1@0.3={arm4_tvg_full['event_micro']['iou_0.3']['f1']} | "
        f"F1@0.5={arm4_tvg_full['event_micro']['iou_0.5']['f1']} "
        f"(single={arm4_tvg_full['by_kind']['single']['iou_0.5']['f1']}, "
        f"multi={arm4_tvg_full['by_kind']['multi']['iou_0.5']['f1']}) | "
        f"absent_acc={arm4_tvg_full['abstention']['absent_accuracy']} | "
        f"Brier={arm4_tvg_full['calibration']['presence_brier']} | "
        f"p50={arm4_tvg_full['operational']['latency_p50_ms']} ms\n"
        f"QVHighlights-val (unedited) Arm 4: F1@0.3={arm4_qvh_full['event_micro']['iou_0.3']['f1']} | "
        f"F1@0.5={arm4_qvh_full['event_micro']['iou_0.5']['f1']} "
        f"(multi={arm4_qvh_full['by_kind']['multi']['iou_0.5']['f1']}) | "
        f"Base No-Think matched F1@0.5={base_qvh_matched['event_micro']['iou_0.5']['f1']} vs "
        f"Arm 4 matched F1@0.5={arm4_qvh_matched['event_micro']['iou_0.5']['f1']}\n"
        f"General Check (40 items): Base={gc_base['overall_accuracy']} -> Tuned={gc_tuned['overall_accuracy']} (delta={gc_delta:+.4f})"
    )
    return report


@app.local_entrypoint()
def main() -> None:
    report = run_arm4_pipeline.remote()
    out_path = Path(__file__).resolve().parent / "arm4_qwen4_halo_report.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved full Arm 4 report locally to {out_path}")
