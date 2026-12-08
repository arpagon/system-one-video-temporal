"""Modal two-stage pipeline for Halo Arm 4 (CPU-only data prep -> 1xB200 Halo LoRA + TemporalDecisionHead).

Stage A (CPU-only, no GPU spend):
  - Reuses cached TimeRFT_data.zip in /cache/hf + /cache/datasets/timer1/videos_trainval (0s download!).
  - Keeps exact video-disjoint `val` (190) and sealed OOD `TVGBench` `test` (288) from Arm 3 (identical SHA-256).
  - Scales `TimeRFT` training videos from 380 -> 1,200 unique videos (~2,150 balanced single/multi/absent rows).
  - Streams ~65 real unedited multi-span `jwnt4/qvhighlights-val` videos (eval-only, zero training leakage).
  - Extracts all missing uniform frames in parallel on 16 CPUs and commits `/cache`.

Stage B (1xB200 GPU):
  - Runs real Halo Post-Training (`HaloTemporalDecisionTrainer` + `examples/sft/qwen4/qwen4-35b-a3b-1gpu-temporal-s1.yaml`):
      1. Stage 1 warm-start of multi-layer (-17, -9, -1) + local-conv `query_first` head (also yields Arm 3b ablation).
      2. Stage 2 joint Language-Only PEFT LoRA (QSA + GatedDeltaNet) + head + interleaved UltraChat/math/tool anchor.
      3. Stage 3 strict validation-split post-hoc temperature calibration & threshold optimization.
  - Runs complete evaluation:
      - Arm 3b vs Arm 4 on full 288 sealed TVGBench (by_kind + by_domain + matched 60/18).
      - Base Qwen4 No-Think vs Arm 4 on real unedited multi-span `QVHighlights-val`.
      - Halo 40-item General Check: Base Qwen4 (`disable_adapter()`) vs Arm 4 Tuned Qwen4 (+LoRA).

Usage (from /home/arpagon/Workspace/arpagon/halo):
    modal run competition/temporal_s1/modal_train_arm4.py
"""

from __future__ import annotations

import concurrent.futures
import json
import random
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
QVH_ANNO_URL = "https://huggingface.co/datasets/jwnt4/qvhighlights-val/resolve/main/highlight_val_release.jsonl"
QVH_TAR_URL = "https://huggingface.co/datasets/jwnt4/qvhighlights-val/resolve/main/videos.tar.gz"

_HERE = Path(__file__).resolve()
REPO_ROOT = _HERE.parents[2] if len(_HERE.parents) > 2 else Path("/root/halo")

app = modal.App(APP_NAME)
cache_vol = modal.Volume.from_name(CACHE_VOLUME_NAME, create_if_missing=True)

# Exact cached image layers from modal_qwen4_smoke.py + modal_train_arm3.py + peft/datasets/pyyaml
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
            "HALO_TORCH_NUM_THREADS": "8",
        }
    )
)
if modal.is_local():
    image = (
        image.add_local_dir(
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


def _stream_qvhighlights_subset(
    jsonl_path: Path,
    dest_dir: Path,
    *,
    target_videos: int = 65,
) -> int:
    """Stream videos.tar.gz sequentially and stop once `target_videos` (prioritizing multi-span) are saved."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    existing = list(dest_dir.glob("*.mp4"))
    if len(existing) >= target_videos:
        print(f"  [cache hit] QVHighlights already has {len(existing)} MP4s.", flush=True)
        return len(existing)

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
        f"  Streaming QVHighlights-val videos.tar.gz (target={target_videos}, multi_pool={len(multi_vids)})...",
        flush=True,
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
                    print(f"    streamed {saved}/{target_videos} QVHighlights MP4s (multi={multi_saved})...", flush=True)
    print(f"  QVHighlights subset ready: {saved} MP4s (native multi-span videos={multi_saved})", flush=True)
    return saved


@app.function(
    image=image,
    cpu=16.0,
    memory=32768,
    timeout=1800,
    volumes={"/cache": cache_vol},
)
def prep_arm4_datasets(
    train_videos_cap: int = 1200,
    train_multi: int = 260,
    qvhighlights_videos: int = 65,
    fps: float = 1.0,
    max_frames: int = 32,
    max_side: int = 280,
    seed: int = 42,
) -> dict[str, Any]:
    """CPU-only fast data preparation: zero GPU dollars spent on unzipping, streaming, or ffmpeg."""
    import sys

    sys.path.insert(0, "/root/halo")
    from huggingface_hub import hf_hub_download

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

    t0 = time.perf_counter()
    print("[Stage A: CPU Data Prep] Preparing scaled TimeRFT train (1,200 videos) + QVHighlights-val...", flush=True)

    ds_root = Path("/cache/datasets/timer1")
    manifests_v1 = ds_root / "manifests_v1"
    manifests_v2 = ds_root / "manifests_v2"
    manifests_v2.mkdir(parents=True, exist_ok=True)
    frames_root = ds_root / f"frames_fps{fps}_max{max_frames}_s{max_side}"
    frames_root.mkdir(parents=True, exist_ok=True)
    qvh_root = Path("/cache/datasets/qvhighlights_val")
    qvh_manifest_path = qvh_root / "test_qvhighlights.jsonl"
    train_manifest_path = manifests_v2 / "train.jsonl"
    frames_tar_path = ds_root / f"frames_fps{fps}_max{max_frames}_s{max_side}_v2.tar"

    # Instant fast-path if Stage A already ran and committed manifests + frames to /cache
    if train_manifest_path.is_file() and qvh_manifest_path.is_file() and (manifests_v1 / "val.jsonl").is_file():
        train_examples = load_examples_jsonl(train_manifest_path)
        val_examples = load_examples_jsonl(manifests_v1 / "val.jsonl")
        test_examples = load_examples_jsonl(manifests_v1 / "test.jsonl")
        qvh_examples = load_examples_jsonl(qvh_manifest_path)
        if not frames_tar_path.is_file():
            print(
                f"  Extracting frames for all splits directly to local NVMe & bundling {frames_tar_path.name} on CPU...",
                flush=True,
            )
            t_tar = time.perf_counter()
            import shutil
            import subprocess

            local_nvme_frames = Path("/tmp/frames_nvme_build")
            local_nvme_frames.mkdir(parents=True, exist_ok=True)
            unique_vids: dict[str, tuple[str, float]] = {}
            for ex in train_examples + val_examples + test_examples + qvh_examples:
                if ex.video_id not in unique_vids and ex.video_path:
                    unique_vids[ex.video_id] = (ex.video_path, ex.duration)

            done_cnt = 0

            def _extract_to_nvme(item: tuple[str, tuple[str, float]]) -> str:
                vid, (vpath, dur) = item
                fdir = local_nvme_frames / vid
                paths, ts, actual_dur = extract_uniform_frames(
                    vpath, fdir, fps=fps, max_frames=max_frames, max_side=max_side, duration=dur if dur > 0 else None
                )
                (fdir / "meta.json").write_text(
                    json.dumps({"paths": [Path(p).name for p in paths], "timestamps": ts, "duration": actual_dur}),
                    encoding="utf-8",
                )
                return vid

            with concurrent.futures.ThreadPoolExecutor(max_workers=12) as pool:
                for _ in pool.map(_extract_to_nvme, unique_vids.items()):
                    done_cnt += 1
                    if done_cnt % 250 == 0 or done_cnt == len(unique_vids):
                        print(
                            f"    extracted {done_cnt}/{len(unique_vids)} videos to local NVMe "
                            f"in {time.perf_counter() - t_tar:.1f}s",
                            flush=True,
                        )

            local_tar = Path("/tmp/frames_bundle.tar")
            subprocess.run(["tar", "-cf", str(local_tar), "-C", str(local_nvme_frames), "."], check=True)
            tmp_dest = frames_tar_path.with_suffix(".tar.tmp")
            shutil.copyfile(local_tar, tmp_dest)
            tmp_dest.replace(frames_tar_path)
            cache_vol.commit()
            print(
                f"  Bundled {frames_tar_path.name} ({frames_tar_path.stat().st_size / 1e6:.1f} MB) "
                f"in {time.perf_counter() - t_tar:.1f}s",
                flush=True,
            )
        info = {
            "train_manifest": str(train_manifest_path),
            "val_manifest": str(manifests_v1 / "val.jsonl"),
            "test_tvgbench_manifest": str(manifests_v1 / "test.jsonl"),
            "test_qvhighlights_manifest": str(qvh_manifest_path),
            "frames_root": str(frames_root),
            "frames_tar": str(frames_tar_path),
            "counts": {
                "train": len(train_examples),
                "train_single": sum(e.kind == "single" for e in train_examples),
                "train_multi": sum(e.kind == "multi" for e in train_examples),
                "train_absent": sum(e.kind == "absent" for e in train_examples),
                "val": len(val_examples),
                "test_tvgbench": len(test_examples),
                "test_qvhighlights": len(qvh_examples),
                "test_qvhighlights_native_multi": sum(e.kind == "multi" for e in qvh_examples),
            },
            "manifest_sha256": {
                "train_v2": manifest_sha256(train_examples),
                "val_v1": manifest_sha256(val_examples),
                "test_tvgbench_v1": manifest_sha256(test_examples),
                "test_qvhighlights": manifest_sha256(qvh_examples),
            },
            "elapsed_s": round(time.perf_counter() - t0, 1),
        }
        print(f"[Stage A Cache Hit in {info['elapsed_s']}s] {json.dumps(info['counts'])}", flush=True)
        return info

    val_examples = load_examples_jsonl(manifests_v1 / "val.jsonl")
    test_examples = load_examples_jsonl(manifests_v1 / "test.jsonl")
    val_vids = {ex.video_id for ex in val_examples}
    test_vids = {ex.video_id for ex in test_examples}
    for ex in val_examples + test_examples:
        for parent_vid in ex.metadata.get("composed_from", []):
            val_vids.add(str(parent_vid))

    train_anno_path = ds_root / "train_2k5.json"
    if not train_anno_path.exists():
        train_anno_path.write_bytes(urllib.request.urlopen(TIMER1_TRAIN_ANNO_URL, timeout=30).read())
    train_raw = json.loads(train_anno_path.read_text(encoding="utf-8"))

    rng_sel = random.Random(seed)
    eligible_names = sorted(
        {
            Path(str(r["video"])).name
            for r in train_raw
            if 5.0 <= float(r.get("duration") or 0.0) <= 120.0
            and isinstance(r.get("timestamp"), list)
            and len(r["timestamp"]) == 2
            and float(r["timestamp"][1]) - float(r["timestamp"][0]) >= 1.0
            and Path(str(r["video"])).stem not in val_vids
            and Path(str(r["video"])).stem not in test_vids
        }
    )
    rng_sel.shuffle(eligible_names)
    selected_train_names = set(eligible_names[:train_videos_cap])

    # Reuse the exact Arm 3 directory AND cached local TimeRFT_data.zip in /cache/hf (0s network!)
    train_vdir = ds_root / "videos_trainval"
    train_vdir.mkdir(parents=True, exist_ok=True)
    existing_mp4s = {p.name for p in train_vdir.glob("*.mp4")}
    missing_mp4s = selected_train_names - existing_mp4s
    print(
        f"  TimeRFT videos: eligible={len(eligible_names)}, selected={len(selected_train_names)}, "
        f"already_cached={len(selected_train_names) - len(missing_mp4s)}, to_extract={len(missing_mp4s)}",
        flush=True,
    )
    if missing_mp4s:
        zip_path = hf_hub_download("Boshenxx/TimeR1-Dataset", "TimeRFT_data.zip", repo_type="dataset")
        extracted = 0
        with zipfile.ZipFile(zip_path, "r") as zf:
            for member in zf.namelist():
                if not member.endswith(".mp4"):
                    continue
                fname = Path(member).name
                if fname in missing_mp4s:
                    out_p = train_vdir / fname
                    if not out_p.exists():
                        out_p.write_bytes(zf.read(member))
                        extracted += 1
        print(f"  Extracted {extracted} MP4s from local TimeRFT_data.zip in {time.perf_counter() - t0:.1f}s", flush=True)

    all_train_records = load_timer1_train_records(train_anno_path, train_vdir, max_duration_s=120.0)
    train_records = [
        r
        for r in all_train_records
        if r["video_id"] not in val_vids
        and r["video_id"] not in test_vids
        and Path(r["video_path"]).name in selected_train_names
    ]
    train_base = build_balanced_examples_from_records(
        train_records, split="train", seed=seed, max_queries_per_video=1, absent_ratio=0.38
    )
    train_pos = [ex for ex in train_base if ex.gold_spans]
    print(f"  Composing {train_multi} train multi-occurrence clips on CPU...", flush=True)
    train_multi_exs = build_composed_multi_examples(
        train_pos,
        ds_root / "composed_multi_v2",
        num_multi=train_multi,
        split="train",
        seed=seed + 100,
    )
    train_examples = train_base + train_multi_exs

    train_vid_set = {ex.video_id for ex in train_examples}
    assert train_vid_set.isdisjoint(val_vids), "Train/Val video leakage detected!"
    assert train_vid_set.isdisjoint(test_vids), "Train/Test video leakage detected!"

    train_manifest_path = manifests_v2 / "train.jsonl"
    save_examples_jsonl(train_examples, train_manifest_path)

    # Stream real unedited multi-span QVHighlights-val (eval-only!)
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

    # Parallel 16-CPU ffmpeg frame extraction for all unique videos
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
    with concurrent.futures.ThreadPoolExecutor(max_workers=14) as pool:
        statuses = list(pool.map(_extract_one, unique_vids.items()))
    cache_vol.commit()

    info = {
        "train_manifest": str(train_manifest_path),
        "val_manifest": str(manifests_v1 / "val.jsonl"),
        "test_tvgbench_manifest": str(manifests_v1 / "test.jsonl"),
        "test_qvhighlights_manifest": str(qvh_manifest_path),
        "frames_root": str(frames_root),
        "counts": {
            "train": len(train_examples),
            "train_single": sum(e.kind == "single" for e in train_examples),
            "train_multi": sum(e.kind == "multi" for e in train_examples),
            "train_absent": sum(e.kind == "absent" for e in train_examples),
            "val": len(val_examples),
            "test_tvgbench": len(test_examples),
            "test_qvhighlights": len(qvh_examples),
            "test_qvhighlights_native_multi": sum(e.kind == "multi" for e in qvh_examples),
        },
        "frames_cached": statuses.count("cached"),
        "frames_extracted": statuses.count("extracted"),
        "manifest_sha256": {
            "train_v2": manifest_sha256(train_examples),
            "val_v1": manifest_sha256(val_examples),
            "test_tvgbench_v1": manifest_sha256(test_examples),
            "test_qvhighlights": manifest_sha256(qvh_examples),
        },
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }
    print(f"[Stage A Complete in {info['elapsed_s']}s] {json.dumps(info['counts'])}", flush=True)
    return info


@app.function(
    image=image,
    gpu="B200",
    cpu=16.0,
    memory=163840,
    timeout=7200,
    volumes={"/cache": cache_vol},
)
def run_arm4_training_and_eval(
    prep_info: dict[str, Any],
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
    """Stage B (1xB200): Native Halo Arm 4 training, calibration, 4-arm + QVHighlights eval, and General Check."""
    import sys

    sys.path.insert(0, "/root/halo")
    cache_vol.reload()

    import numpy as np
    import torch

    from competition.temporal_s1.dataset_builder import load_examples_jsonl
    from competition.temporal_s1.eval_temporal_s1 import eval_base_generative, eval_system1_single_pass
    from competition.temporal_s1.general_check import run_general_check
    from competition.temporal_s1.head import TemporalDecisionHead
    from halo.configs.temporal_decision import TemporalDecisionTrainingConfig
    from halo.log import configure_training_logging
    from halo.trainers.temporal_decision import HaloTemporalDecisionTrainer

    configure_training_logging()
    t0 = time.perf_counter()
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    print(
        f"[Stage B: B200 GPU] {torch.cuda.get_device_name(0)} | "
        f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB",
        flush=True,
    )

    train_manifest_path = Path(prep_info["train_manifest"])
    val_manifest_path = Path(prep_info["val_manifest"])
    test_manifest_path = Path(prep_info["test_tvgbench_manifest"])
    qvh_manifest_path = Path(prep_info["test_qvhighlights_manifest"])
    frames_root = Path(prep_info["frames_root"])
    frames_tar = prep_info.get("frames_tar")
    if frames_tar and Path(frames_tar).is_file():
        import subprocess

        local_frames = Path("/tmp/frames_nvme")
        local_frames.mkdir(parents=True, exist_ok=True)
        t_u = time.perf_counter()
        subprocess.run(["tar", "-xf", str(frames_tar), "-C", str(local_frames)], check=True)
        print(f"  Unpacked frames tar to local NVMe {local_frames} in {time.perf_counter() - t_u:.1f}s", flush=True)
        frames_root = local_frames

    val_examples = load_examples_jsonl(val_manifest_path)
    test_examples = load_examples_jsonl(test_manifest_path)
    qvh_examples = load_examples_jsonl(qvh_manifest_path)

    ckpt_dir = Path("/cache/checkpoints/arm4_qwen4_halo_v1")
    feat_cache_dir = Path(f"/cache/features/arm4_qf_ml3_2048_fps{fps}_max{max_frames}_s{max_side}.pt")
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
    # Comprehensive Evaluation: Arm 3b vs Arm 4 on TVGBench, Base vs Arm 4 on QVHighlights, General Check
    # ------------------------------------------------------------------
    print("[Stage B Eval] Evaluating Arm 3b, Arm 4, QVHighlights-val, and Halo 40-item General Check...", flush=True)
    assert trainer.model is not None and trainer.processor is not None and trainer.head is not None
    model = trainer.model
    processor = trainer.processor
    arm4_head = trainer.head
    arm4_head.eval()

    singles_t = [e for e in test_examples if e.kind == "single"]
    multis_t = [e for e in test_examples if e.kind == "multi"]
    absents_t = [e for e in test_examples if e.kind == "absent"]
    matched_60 = singles_t[:25] + multis_t[:15] + absents_t[:20]
    matched_18 = singles_t[:6] + multis_t[:6] + absents_t[:6]

    arm4_tvg_full, arm4_tvg_samples = eval_system1_single_pass(
        model, processor, arm4_head, test_examples, frames_root, fps=fps, max_frames=max_frames, max_side=max_side, seed=seed
    )
    arm4_tvg_60, _ = eval_system1_single_pass(
        model, processor, arm4_head, matched_60, frames_root, fps=fps, max_frames=max_frames, max_side=max_side, seed=seed
    )
    arm4_tvg_18, _ = eval_system1_single_pass(
        model, processor, arm4_head, matched_18, frames_root, fps=fps, max_frames=max_frames, max_side=max_side, seed=seed
    )

    # Arm 3b ablation: Frozen Qwen4 (adapter disabled) + calibrated warm-started multi-layer query_first head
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
                model, processor, ws_head, test_examples, frames_root, fps=fps, max_frames=max_frames, max_side=max_side, seed=seed
            )
            arm3b_tvg_full["temperature_calibration"] = arm3b_cal
        trainer.head = orig_head

    # Real unedited multi-span QVHighlights-val: Arm 4 full + matched comparison vs Base Qwen4 No-Think
    arm4_qvh_full, arm4_qvh_samples = eval_system1_single_pass(
        model, processor, arm4_head, qvh_examples, frames_root, fps=fps, max_frames=max_frames, max_side=max_side, seed=seed
    )
    qvh_multi = [e for e in qvh_examples if e.kind == "multi"]
    qvh_single = [e for e in qvh_examples if e.kind == "single"]
    qvh_absent = [e for e in qvh_examples if e.kind == "absent"]
    qvh_matched = (qvh_multi[:20] + qvh_single[:10] + qvh_absent[:10])[:qvh_base_eval_n]

    arm4_qvh_matched, _ = eval_system1_single_pass(
        model, processor, arm4_head, qvh_matched, frames_root, fps=fps, max_frames=max_frames, max_side=max_side, seed=seed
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

    # Halo 40-item General Check: Base vs Arm 4 Tuned
    print("[Stage B General Check] Running 40-item General Check (Base vs Tuned Arm 4)...", flush=True)
    with model.disable_adapter():
        gc_base = run_general_check(model, processor, max_new_tokens=128)
    gc_tuned = run_general_check(model, processor, max_new_tokens=128)
    gc_delta = round(gc_tuned["overall_accuracy"] - gc_base["overall_accuracy"], 4)

    report: dict[str, Any] = {
        "model": QWEN4_MODEL_ID,
        "revision": QWEN4_REVISION,
        "gpu": torch.cuda.get_device_name(0),
        "checkpoint_volume_path": str(ckpt_dir),
        "dataset": prep_info,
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
        "gpu_elapsed_s": round(time.perf_counter() - t0, 1),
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
        f"Base matched F1@0.5={base_qvh_matched['event_micro']['iou_0.5']['f1']} vs "
        f"Arm 4 matched F1@0.5={arm4_qvh_matched['event_micro']['iou_0.5']['f1']}\n"
        f"General Check (40 items): Base={gc_base['overall_accuracy']} -> Tuned={gc_tuned['overall_accuracy']} (delta={gc_delta:+.4f})",
        flush=True,
    )
    return report


@app.function(
    image=image,
    gpu="B200",
    cpu=8.0,
    memory=163840,
    timeout=600,
    volumes={"/cache": cache_vol},
)
def probe_lora_grad_health() -> dict[str, Any]:
    """60-second diagnostic pinpointing exact layer/op behind NaN LoRA grad on Qwen4-35B-A3B."""
    import subprocess
    import sys

    sys.path.insert(0, "/root/halo")
    cache_vol.reload()
    import torch

    from competition.temporal_s1.dataset_builder import load_examples_jsonl
    from competition.temporal_s1.head import build_bin_targets
    from halo.configs.temporal_decision import TemporalDecisionTrainingConfig
    from halo.trainers.temporal_decision import (
        HaloTemporalDecisionTrainer,
        attach_language_only_lora,
        build_general_anchor_batches,
    )

    local_frames = Path("/tmp/frames_probe")
    local_frames.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["tar", "-xf", "/cache/datasets/timer1/frames_fps1.0_max32_s280_v2.tar", "-C", str(local_frames)],
        check=True,
    )
    train_exs = load_examples_jsonl("/cache/datasets/timer1/manifests_v2/train.jsonl")
    cfg = TemporalDecisionTrainingConfig.from_yaml_and_cli(
        [
            "/root/halo/examples/sft/qwen4/qwen4-35b-a3b-1gpu-temporal-s1.yaml",
            "--train_manifest=/cache/datasets/timer1/manifests_v2/train.jsonl",
            "--val_manifest=/cache/datasets/timer1/manifests_v1/val.jsonl",
            f"--frames_root={local_frames}",
        ]
    )
    trainer = HaloTemporalDecisionTrainer(cfg)
    trainer.setup_model_and_head()
    trainer.model, targets = attach_language_only_lora(
        trainer.model,
        lora_r=cfg.lora_r,
        lora_alpha=cfg.lora_alpha,
        lora_dropout=cfg.lora_dropout,
        target_leaf_names=cfg.lora_target_modules,
    )
    trainer.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    anchor_rows = build_general_anchor_batches(
        trainer.processor, dataset_id="", split="train", max_rows=0, max_length=512, seed=42
    )

    def _inspect_grads(tag: str) -> dict[str, Any]:
        nan_names = []
        inf_names = []
        max_g = 0.0
        nonzero = 0
        for name, p in trainer.model.named_parameters():
            if not p.requires_grad or p.grad is None:
                continue
            g = p.grad.detach().float()
            if torch.isnan(g).any():
                nan_names.append(name)
            elif torch.isinf(g).any():
                inf_names.append(name)
            else:
                gn = float(g.norm().item())
                if gn > 0:
                    nonzero += 1
                    max_g = max(max_g, gn)
        res = {
            "tag": tag,
            "nan_count": len(nan_names),
            "nan_sample": nan_names[:10],
            "inf_count": len(inf_names),
            "inf_sample": inf_names[:10],
            "nonzero_finite": nonzero,
            "max_finite_norm": round(max_g, 4),
            "vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
        }
        print(f"[PROBE] {res}", flush=True)
        trainer.model.zero_grad(set_to_none=True)
        trainer.head.zero_grad(set_to_none=True)
        return res

    results = {}
    trainer.model.train()
    trainer.head.train()

    # Probe 1: Anchor text-only step with GC=True
    arow = anchor_rows[0]
    lm_out = trainer.model(
        input_ids=arow["input_ids"].to(trainer.device),
        attention_mask=arow["attention_mask"].to(trainer.device),
        labels=arow["labels"].to(trainer.device),
        use_cache=False,
    )
    print(f"  anchor loss={lm_out.loss.item():.4f}, seq_len={arow['input_ids'].shape[1]}", flush=True)
    lm_out.loss.backward()
    results["anchor_gc_true"] = _inspect_grads("anchor_gc_true")

    # Probe 2: Short video (<=16 frames, seq_len < 2048) with GC=True
    short_ex = next(e for e in train_exs if e.duration <= 16.0 and e.gold_spans)
    inputs_s, ts_s, dur_s = trainer._prepare_video_batch(short_ex, local_frames)
    f_st, f_m, q_st, q_m, d_st = trainer._forward_video_features(inputs_s)
    ts_t = torch.tensor([ts_s], dtype=torch.float32, device=trainer.device)
    dur_t = torch.tensor([dur_s], dtype=torch.float32, device=trainer.device)
    out = trainer.head(f_st, ts_t, dur_t, q_st, d_st, frame_mask=f_m, query_mask=q_m)
    targs = build_bin_targets(ts_t, [[(s.start, s.end) for s in short_ex.gold_spans]], frame_mask=f_m)
    loss_s = trainer.loss_fn(out, targs, frame_mask=f_m)["loss"]
    print(f"  short video loss={loss_s.item():.4f}, seq_len={inputs_s['input_ids'].shape[1]}, frames={len(ts_s)}", flush=True)
    loss_s.backward()
    results["short_video_gc_true"] = _inspect_grads("short_video_gc_true")

    # Probe 3: Long video (32 frames, seq_len > 2048 -> triggers QSA sparse indexer!) with GC=True
    long_ex = next(e for e in train_exs if e.duration >= 40.0 and e.gold_spans)
    inputs_l, ts_l, dur_l = trainer._prepare_video_batch(long_ex, local_frames)
    f_st, f_m, q_st, q_m, d_st = trainer._forward_video_features(inputs_l)
    ts_t = torch.tensor([ts_l], dtype=torch.float32, device=trainer.device)
    dur_t = torch.tensor([dur_l], dtype=torch.float32, device=trainer.device)
    out = trainer.head(f_st, ts_t, dur_t, q_st, d_st, frame_mask=f_m, query_mask=q_m)
    targs = build_bin_targets(ts_t, [[(s.start, s.end) for s in long_ex.gold_spans]], frame_mask=f_m)
    loss_l = trainer.loss_fn(out, targs, frame_mask=f_m)["loss"]
    print(f"  long video loss={loss_l.item():.4f}, seq_len={inputs_l['input_ids'].shape[1]}, frames={len(ts_l)}", flush=True)
    loss_l.backward()
    results["long_video_gc_true"] = _inspect_grads("long_video_gc_true")

    # Probe 4: Long video with GC=False
    trainer.model.gradient_checkpointing_disable()
    f_st, f_m, q_st, q_m, d_st = trainer._forward_video_features(inputs_l)
    out = trainer.head(f_st, ts_t, dur_t, q_st, d_st, frame_mask=f_m, query_mask=q_m)
    loss_l2 = trainer.loss_fn(out, targs, frame_mask=f_m)["loss"]
    loss_l2.backward()
    results["long_video_gc_false"] = _inspect_grads("long_video_gc_false")
    return results


@app.local_entrypoint()
def main(probe: bool = False) -> None:
    if probe:
        res = probe_lora_grad_health.remote()
        print(json.dumps(res, indent=2))
        return
    prep_info = prep_arm4_datasets.remote()
    print(f"CPU data prep finished in {prep_info['elapsed_s']}s. Launching B200 Halo Arm 4 run...")
    report = run_arm4_training_and_eval.remote(prep_info)
    out_path = Path(__file__).resolve().parent / "arm4_qwen4_halo_report.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved full Arm 4 report locally to {out_path}")
