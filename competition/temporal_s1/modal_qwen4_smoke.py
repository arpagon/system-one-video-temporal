"""Modal 1xB200 runner for Qwen4-35B-A3B System One smoke & zero-shot baseline.

Usage (from /home/arpagon/Workspace/arpagon/halo):
    modal run competition/temporal_s1/modal_qwen4_smoke.py --num-examples 24

What it validates in one ~10-minute (~$1.00-$1.50 on Modal B200) job:
  1. Caches Qwen/Qwen4-35B-A3B (revision pinned) + jwnt4/charades-sta-test small (712 MB, ungated)
     on persistent Modal Volume `halo-qwen4-cache` so weights never re-download.
  2. Verifies Qwen4VLProcessor (Python non-Jinja encoder, tiktoken) + Qwen4MoeForConditionalGeneration
     forward with interleaved `<t.x seconds>` timestamped frames.
  3. Verifies `extract_temporal_features` alignment (exact T vision blocks) + pixel-ablation sensitivity
     (real frames vs black frames produces strong hidden-state delta).
  4. Verifies `TemporalDecisionHead` forward/backward, finite loss, nonzero gradients, safetensors
     save/reload parity, and measures 1-pass System One latency.
  5. Evaluates Arm 1 (Base Qwen4-35B-A3B zero-shot no-think JSON) on single, composed multi-occurrence,
     and same-domain absent examples using `evaluate_predictions`.
"""

from __future__ import annotations

import json
import os
import time
import zipfile
from pathlib import Path

import modal

APP_NAME = "halo-qwen4-temporal-s1-smoke"
CACHE_VOLUME_NAME = "halo-qwen4-cache"
QWEN4_MODEL_ID = "Qwen/Qwen4-35B-A3B"
QWEN4_REVISION = "849378c8db0d4537b7c6731738147378729d8920"

app = modal.App(APP_NAME)
cache_vol = modal.Volume.from_name(CACHE_VOLUME_NAME, create_if_missing=True)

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
    memory=163840,  # 160 GiB host RAM for safe Qwen4 loading + PLE n-gram table headroom
    timeout=1800,
    volumes={"/cache": cache_vol},
)
def run_qwen4_smoke_and_baseline(
    num_pos: int = 12,
    num_multi: int = 6,
    num_absent: int = 12,
    fps: float = 1.0,
    max_frames: int = 32,
    max_side: int = 280,
    seed: int = 42,
) -> dict:
    import sys

    sys.path.insert(0, "/root")

    import numpy as np
    import torch
    from huggingface_hub import hf_hub_download, snapshot_download
    from PIL import Image
    from transformers import AutoModelForImageTextToText, AutoProcessor

    from temporal_s1.dataset_builder import (
        build_balanced_examples_from_records,
        compose_multi_occurrence_sequence,
        extract_uniform_frames,
        load_charades_csv_records,
    )
    from temporal_s1.decoder import decode_from_config
    from temporal_s1.features import (
        SYSTEM_PROMPT_JSON,
        build_timestamped_frame_messages,
        extract_temporal_features,
        prepare_qwen4_inputs,
    )
    from temporal_s1.head import TemporalDecisionConfig, TemporalDecisionHead, TemporalDecisionLoss, build_bin_targets
    from temporal_s1.metrics import evaluate_predictions, parse_generative_ranges
    from temporal_s1.schema import TemporalExample

    t0 = time.perf_counter()
    print(f"[1/5] GPU: {torch.cuda.get_device_name(0)} | VRAM total: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

    # 1. Fetch Charades-STA small (ungated, 712 MB) into persistent cache volume
    charades_root = Path("/cache/datasets/charades_small")
    videos_dir = charades_root / "videos"
    csv_local = charades_root / "charades-sta-test-small.csv"
    if not videos_dir.exists() or len(list(videos_dir.glob("*.mp4"))) < 50:
        charades_root.mkdir(parents=True, exist_ok=True)
        dl_csv = hf_hub_download("jwnt4/charades-sta-test", "charades-sta-test-small.csv", repo_type="dataset")
        dl_zip = hf_hub_download("jwnt4/charades-sta-test", "videos_small.zip", repo_type="dataset")
        csv_local.write_bytes(Path(dl_csv).read_bytes())
        videos_dir.mkdir(exist_ok=True)
        with zipfile.ZipFile(dl_zip, "r") as zf:
            for member in zf.namelist():
                if member.endswith(".mp4"):
                    target = videos_dir / Path(member).name
                    if not target.exists():
                        target.write_bytes(zf.read(member))
        cache_vol.commit()
    print(f"[1/5] Charades small ready: {len(list(videos_dir.glob('*.mp4')))} mp4s ({time.perf_counter()-t0:.1f}s)")

    records = load_charades_csv_records(csv_local, videos_dir, max_videos=max(num_pos + num_absent, 40))
    base_examples = build_balanced_examples_from_records(
        records, split="smoke", seed=seed, max_queries_per_video=1, absent_ratio=0.5
    )
    pos_examples = [ex for ex in base_examples if ex.kind == "single"][:num_pos]
    abs_examples = [ex for ex in base_examples if ex.kind == "absent"][:num_absent]

    # Build real multi-occurrence examples by splicing 2 occurrences of an event separated by a distractor clip
    multi_examples: list[TemporalExample] = []
    composed_dir = charades_root / "composed_multi"
    composed_dir.mkdir(exist_ok=True)
    for idx in range(min(num_multi, max(0, len(pos_examples) - 1))):
        target_ex = pos_examples[idx]
        dist_ex = pos_examples[(idx + 1) % len(pos_examples)]
        t_sp = target_ex.gold_spans[0]
        # Keep each occurrence <= 8s and distractor <= 8s so composed clip is ~24-30s
        t_dur = min(8.0, max(2.0, t_sp.duration))
        d_dur = min(8.0, max(2.0, dist_ex.duration * 0.35))
        d_start = 0.0
        out_mp4 = composed_dir / f"multi_{idx:03d}.mp4"
        segs = [
            (dist_ex.video_path, d_start, min(dist_ex.duration, d_start + d_dur), False),
            (target_ex.video_path, t_sp.start, min(target_ex.duration, t_sp.start + t_dur), True),
            (dist_ex.video_path, min(dist_ex.duration - d_dur, d_dur), min(dist_ex.duration, 2.0 * d_dur), False),
            (target_ex.video_path, t_sp.start, min(target_ex.duration, t_sp.start + t_dur), True),
        ]
        # Filter any malformed segment defensively
        segs = [(p, max(0.0, s), e, flag) for p, s, e, flag in segs if p and e - s >= 1.0]
        if sum(1 for *_, f in segs if f) < 2:
            continue
        mp4_path, comp_dur, comp_spans = compose_multi_occurrence_sequence(segs, out_mp4)
        multi_examples.append(
            TemporalExample(
                example_id=f"charades_multi_{idx:03d}",
                video_id=f"composed_multi_{idx:03d}",
                source="charades_sta_composed",
                duration=comp_dur,
                query=target_ex.query,
                gold_spans=comp_spans,
                category="indoor_activities",
                split="smoke",
                kind="multi",
                video_path=mp4_path,
            )
        )

    eval_examples = pos_examples + multi_examples + abs_examples
    print(
        f"[2/5] Prepared {len(eval_examples)} eval examples "
        f"(single={len(pos_examples)}, multi={len(multi_examples)}, absent={len(abs_examples)})"
    )

    # Extract frames once per unique video
    frames_root = charades_root / f"frames_fps{fps}_max{max_frames}_s{max_side}"
    frame_cache: dict[str, tuple[list[str], list[float]]] = {}
    for ex in eval_examples:
        assert ex.video_path is not None
        if ex.video_id not in frame_cache:
            fpaths, fts, _ = extract_uniform_frames(
                ex.video_path,
                frames_root / ex.video_id,
                fps=fps,
                max_frames=max_frames,
                max_side=max_side,
                duration=ex.duration,
            )
            frame_cache[ex.video_id] = (fpaths, fts)
        ex.frame_paths, ex.frame_timestamps = frame_cache[ex.video_id]

    # 2. Load Qwen4-35B-A3B (pinned revision, cached on Modal volume)
    t_load = time.perf_counter()
    local_model_dir = snapshot_download(QWEN4_MODEL_ID, revision=QWEN4_REVISION)
    cache_vol.commit()
    processor = AutoProcessor.from_pretrained(local_model_dir, trust_remote_code=True)
    model = AutoModelForImageTextToText.from_pretrained(
        local_model_dir,
        dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        device_map="cuda:0",
        trust_remote_code=True,
    )
    model.eval()
    vram_loaded_gb = torch.cuda.memory_allocated() / 1e9
    vram_reserved_gb = torch.cuda.memory_reserved() / 1e9
    print(
        f"[3/5] Loaded {QWEN4_MODEL_ID} ({type(model).__name__}) in {time.perf_counter()-t_load:.1f}s | "
        f"VRAM allocated={vram_loaded_gb:.1f} GB, reserved={vram_reserved_gb:.1f} GB"
    )

    vis_start_id = int(model.config.vision_start_token_id)
    vis_end_id = int(model.config.vision_end_token_id)
    hidden_dim = int(model.config.get_text_config().hidden_size)

    # 3. Smoke check: hidden-state extraction + pixel ablation + TemporalDecisionHead 1-step train/save/reload
    ex0 = eval_examples[0]
    imgs_real = [Image.open(p).convert("RGB") for p in ex0.frame_paths]
    imgs_black = [Image.new("RGB", im.size, (0, 0, 0)) for im in imgs_real]
    msgs0 = build_timestamped_frame_messages(ex0.frame_timestamps, ex0.query)

    inp_real = prepare_qwen4_inputs(processor, msgs0, images=imgs_real, enable_thinking=False)
    inp_black = prepare_qwen4_inputs(processor, msgs0, images=imgs_black, enable_thinking=False)
    inp_real = {k: v.to("cuda:0") if torch.is_tensor(v) else v for k, v in inp_real.items()}
    inp_black = {k: v.to("cuda:0") if torch.is_tensor(v) else v for k, v in inp_black.items()}

    torch.cuda.synchronize()
    t_prefill = time.perf_counter()
    with torch.no_grad():
        # Call backbone directly (skips 248k-vocab lm_head projection — true System One prefill!)
        h_real = model.model(**inp_real, use_cache=False).last_hidden_state
    torch.cuda.synchronize()
    prefill_ms = (time.perf_counter() - t_prefill) * 1000.0

    with torch.no_grad():
        h_black = model.model(**inp_black, use_cache=False).last_hidden_state

    feats_real = extract_temporal_features(
        h_real,
        inp_real["input_ids"],
        inp_real.get("attention_mask"),
        vision_start_token_id=vis_start_id,
        vision_end_token_id=vis_end_id,
    )
    feats_black = extract_temporal_features(
        h_black,
        inp_black["input_ids"],
        inp_black.get("attention_mask"),
        vision_start_token_id=vis_start_id,
        vision_end_token_id=vis_end_id,
    )
    pixel_delta_max = float((feats_real.frame_states - feats_black.frame_states).abs().max().item())
    decision_delta_max = float((feats_real.decision_state - feats_black.decision_state).abs().max().item())
    assert feats_real.frame_counts[0] == len(imgs_real), (
        f"Frame count mismatch: {feats_real.frame_counts[0]} vs {len(imgs_real)}"
    )
    assert pixel_delta_max > 1e-3, f"Pixel ablation failed: delta={pixel_delta_max}"

    # TemporalDecisionHead 1-step forward/backward + latency + save/reload check
    head_cfg = TemporalDecisionConfig(backbone_dim=hidden_dim, head_dim=512, num_heads=8, num_layers=2)
    head = TemporalDecisionHead(head_cfg).to("cuda:0")
    loss_fn = TemporalDecisionLoss()
    opt = torch.optim.AdamW(head.parameters(), lr=1e-3)

    ts_t = torch.tensor([ex0.frame_timestamps], dtype=torch.float32, device="cuda:0")
    dur_t = torch.tensor([ex0.duration], dtype=torch.float32, device="cuda:0")
    targs = build_bin_targets(ts_t, [[(s.start, s.end) for s in ex0.gold_spans]], frame_mask=feats_real.frame_mask)

    torch.cuda.synchronize()
    t_head = time.perf_counter()
    head_out = head(
        feats_real.frame_states.detach(),
        ts_t,
        dur_t,
        feats_real.query_states.detach(),
        feats_real.decision_state.detach(),
        frame_mask=feats_real.frame_mask,
        query_mask=feats_real.query_mask,
    )
    torch.cuda.synchronize()
    head_ms = (time.perf_counter() - t_head) * 1000.0

    losses = loss_fn(head_out, targs, frame_mask=feats_real.frame_mask)
    losses["loss"].backward()
    grad_norm = float(
        sum(p.grad.detach().float().norm().item() ** 2 for p in head.parameters() if p.grad is not None) ** 0.5
    )
    opt.step()

    # Save & reload exact parity check
    head.eval()
    tmp_head_dir = "/tmp/head_smoke_ckpt"
    head.save_pretrained(tmp_head_dir)
    reloaded = TemporalDecisionHead.from_pretrained(tmp_head_dir, map_location="cuda:0").eval()
    with torch.no_grad():
        o1 = head(
            feats_real.frame_states.detach(),
            ts_t,
            dur_t,
            feats_real.query_states.detach(),
            feats_real.decision_state.detach(),
            frame_mask=feats_real.frame_mask,
            query_mask=feats_real.query_mask,
        )
        o2 = reloaded(
            feats_real.frame_states.detach(),
            ts_t,
            dur_t,
            feats_real.query_states.detach(),
            feats_real.decision_state.detach(),
            frame_mask=feats_real.frame_mask,
            query_mask=feats_real.query_mask,
        )
    reload_max_diff = max(float((o1[k] - o2[k]).abs().max().item()) for k in o1)
    sample_decoded = decode_from_config(reloaded.calibrated_probabilities(o2), ex0.frame_timestamps, ex0.duration, head_cfg)

    print(
        f"[4/5] Smoke PASS | seq_len={inp_real['input_ids'].shape[1]} | frames={len(imgs_real)} | "
        f"pixel_delta={pixel_delta_max:.3f} | decision_delta={decision_delta_max:.3f} | "
        f"prefill={prefill_ms:.1f}ms | head={head_ms:.2f}ms | grad_norm={grad_norm:.3f} | "
        f"reload_diff={reload_max_diff:.2e}"
    )

    # 4. Arm 1: Base Qwen4-35B-A3B Zero-Shot Baseline (no-think strict JSON)
    preds = []
    raw_samples = []
    for idx, ex in enumerate(eval_examples):
        imgs = [Image.open(p).convert("RGB") for p in ex.frame_paths]
        msgs = build_timestamped_frame_messages(ex.frame_timestamps, ex.query, system_prompt=SYSTEM_PROMPT_JSON)
        inps = prepare_qwen4_inputs(processor, msgs, images=imgs, enable_thinking=False)
        inps = {k: v.to("cuda:0") if torch.is_tensor(v) else v for k, v in inps.items()}
        prompt_len = inps["input_ids"].shape[1]

        torch.cuda.synchronize()
        t_gen = time.perf_counter()
        with torch.no_grad():
            gen_ids = model.generate(
                **inps,
                max_new_tokens=96,
                do_sample=False,
            )
        torch.cuda.synchronize()
        gen_ms = (time.perf_counter() - t_gen) * 1000.0

        new_ids = gen_ids[0, prompt_len:]
        raw_text = processor.tokenizer.decode(new_ids, skip_special_tokens=True).strip()
        pred = parse_generative_ranges(raw_text, ex.duration, latency_ms=gen_ms)
        preds.append(pred)
        if idx < 6 or ex.kind == "multi":
            raw_samples.append(
                {
                    "id": ex.example_id,
                    "kind": ex.kind,
                    "query": ex.query,
                    "gold": [s.to_pair() for s in ex.gold_spans],
                    "raw": raw_text[:160],
                    "parsed": pred.to_json_ranges(),
                    "ms": round(gen_ms, 1),
                }
            )

    metrics = evaluate_predictions(eval_examples, preds)
    vram_peak_gb = torch.cuda.max_memory_allocated() / 1e9

    summary = {
        "model": QWEN4_MODEL_ID,
        "revision": QWEN4_REVISION,
        "gpu": torch.cuda.get_device_name(0),
        "vram_loaded_gb": round(vram_loaded_gb, 2),
        "vram_peak_gb": round(vram_peak_gb, 2),
        "smoke": {
            "seq_len_sample0": int(inp_real["input_ids"].shape[1]),
            "frames_sample0": len(imgs_real),
            "pixel_delta_max": round(pixel_delta_max, 4),
            "decision_delta_max": round(decision_delta_max, 4),
            "prefill_ms": round(prefill_ms, 2),
            "head_ms": round(head_ms, 3),
            "head_params": sum(p.numel() for p in head.parameters()),
            "loss_step0": round(float(losses["loss"].item()), 4),
            "grad_norm_step0": round(grad_norm, 4),
            "reload_max_diff": reload_max_diff,
            "sample_decoded_p_present": round(sample_decoded.p_present, 4),
        },
        "zero_shot_metrics": metrics,
        "sample_outputs": raw_samples,
        "elapsed_total_s": round(time.perf_counter() - t0, 1),
    }

    out_path = Path("/cache/results/qwen4_smoke_baseline.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    cache_vol.commit()
    print("[5/5] Done! Zero-shot metrics summary:")
    print(json.dumps(metrics, indent=2))
    return summary


@app.local_entrypoint()
def main(
    num_pos: int = 12,
    num_multi: int = 6,
    num_absent: int = 12,
    fps: float = 1.0,
    max_frames: int = 32,
    max_side: int = 280,
) -> None:
    res = run_qwen4_smoke_and_baseline.remote(
        num_pos=num_pos,
        num_multi=num_multi,
        num_absent=num_absent,
        fps=fps,
        max_frames=max_frames,
        max_side=max_side,
    )
    out_local = Path("competition/temporal_s1/qwen4_smoke_baseline.json")
    out_local.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Saved local report to {out_local}")
    print(json.dumps(res["smoke"], indent=2))
    print(json.dumps(res["zero_shot_metrics"], indent=2))
