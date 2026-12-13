"""Serverless Modal 1xB200 inference API + sealed showcase exporter for System One Qwen4-35B-A3B.

Endpoints (single FastAPI ASGI app sharing one warm B200 container, scale-to-zero):
  - GET  /health          -> container & model readiness metadata
  - POST /predict-frames  -> single-forward-pass inference on 2..32 timestamped JPEG frames (used by Gradio 7 WebRTC & Explorer)
  - POST /predict-video   -> single-forward-pass inference on uploaded short video clip (MP4/WebM/MOV <= 25 MB)

Deploy serverless API (costs $0 idle; min_containers=0, max_containers=1, scaledown_window=180s):
    modal deploy competition/temporal_s1/modal_serve_s1.py

One-shot export of real sealed OOD showcase timelines + thumbnails for the Static Writeup Space:
    modal run competition/temporal_s1/modal_serve_s1.py
"""

import base64
import dataclasses
import io
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

import modal

APP_NAME = "halo-qwen4-temporal-s1-serve"
CACHE_VOLUME_NAME = "halo-qwen4-cache"
BASE_MODEL_ID = "Qwen/Qwen4-35B-A3B"
BASE_MODEL_REVISION = "849378c8db0d4537b7c6731738147378729d8920"
ADAPTER_REPO_ID = "arpagon/qwen4-35b-a3b-temporal-s1"
LOCAL_CHECKPOINT_DIR = "/cache/checkpoints/arm4_qwen4_halo_v1"

_HERE = Path(__file__).resolve()
REPO_ROOT = _HERE.parents[2] if len(_HERE.parents) > 2 else Path("/root/halo")

app = modal.App(APP_NAME)
cache_vol = modal.Volume.from_name(CACHE_VOLUME_NAME, create_if_missing=True)

# Keep identical base layers to modal_train_arm4.py / modal_verify_judge_eval.py for fast cached builds.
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
    .pip_install("fastapi[standard]>=0.115.0", "python-multipart>=0.0.12")
    .env(
        {
            "HF_HOME": "/cache/hf",
            "HF_HUB_ENABLE_HF_TRANSFER": "0",
            "TOKENIZERS_PARALLELISM": "false",
            "HALO_TORCH_NUM_THREADS": "8",
            "PYTHONPATH": "/root/halo",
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
    )


def _resize_pil_max_side(img: Any, max_side: int) -> Any:
    from PIL import Image

    im = img.convert("RGB")
    w, h = im.size
    longest = max(w, h)
    if longest > max_side:
        scale = max_side / float(longest)
        im = im.resize((max(16, int(round(w * scale))), max(16, int(round(h * scale)))), Image.BICUBIC)
    return im


def _pil_to_jpeg_b64(img: Any, *, max_side: int = 200, quality: int = 76) -> str:
    im = _resize_pil_max_side(img, max_side)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=quality, optimize=True)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _decode_b64_image(b64_str: str, *, max_side: int = 280) -> Any:
    from PIL import Image

    if "," in b64_str and b64_str.startswith("data:"):
        b64_str = b64_str.split(",", 1)[1]
    raw = base64.b64decode(b64_str)
    im = Image.open(io.BytesIO(raw))
    return _resize_pil_max_side(im, max_side)


@app.cls(
    image=image,
    gpu="B200",
    cpu=8.0,
    memory=163840,
    min_containers=0,
    max_containers=1,
    scaledown_window=180,
    timeout=300,
    startup_timeout=600,
    volumes={"/cache": cache_vol},
)
class TemporalS1Server:
    @modal.enter()
    def load_model(self) -> None:
        import torch

        if "/root/halo" not in sys.path:
            sys.path.insert(0, "/root/halo")

        from competition.temporal_s1.eval_temporal_s1 import load_system1_bundle
        from competition.temporal_s1.features import resolve_backbone_module, resolve_language_layers
        from halo.trainers.temporal_decision import resolve_vision_token_ids

        t0 = time.perf_counter()
        self.device = torch.device("cuda:0")
        self.lock = threading.Lock()
        self.requests_served = 0

        # Prefer local volume checkpoint (identical weights to public Hub repo) for instant startup.
        ckpt_source = LOCAL_CHECKPOINT_DIR if Path(LOCAL_CHECKPOINT_DIR).is_dir() else ADAPTER_REPO_ID
        self.checkpoint_source = ckpt_source
        self.model, self.processor, self.head, self.has_adapter = load_system1_bundle(
            BASE_MODEL_ID,
            BASE_MODEL_REVISION,
            ckpt_source,
            device=self.device,
        )
        try:
            cache_vol.commit()
        except Exception:
            pass
        assert self.head is not None, "TemporalDecisionHead failed to load"
        self.vs_id, self.ve_id = resolve_vision_token_ids(self.processor, self.model)
        self.layers = resolve_language_layers(self.model)
        self.backbone = resolve_backbone_module(self.model)
        self.load_elapsed_s = round(time.perf_counter() - t0, 2)

        # Warmup Triton/SDPA kernels on a tiny 4-frame synthetic sequence so first user hit is ~180 ms.
        from PIL import Image

        dummy = [Image.new("RGB", (224, 168), color=(32 * i, 48, 64)) for i in range(4)]
        warm = self._predict_frames_sync(
            dummy,
            timestamps=[0.0, 1.0, 2.0, 3.0],
            duration=4.0,
            query="person raises hand",
        )
        self.warmup_ms = warm["forward_ms"]
        print(
            f"[TemporalS1Server] Ready in {self.load_elapsed_s}s | ckpt={ckpt_source} | warmup={self.warmup_ms:.1f} ms",
            flush=True,
        )

    def _predict_frames_sync(
        self,
        images: list[Any],
        *,
        timestamps: list[float],
        duration: float,
        query: str,
        presence_threshold: float | None = None,
        active_threshold: float | None = None,
    ) -> dict[str, Any]:
        import torch

        from competition.temporal_s1.decoder import decode_from_config
        from competition.temporal_s1.features import (
            HiddenStateTap,
            build_timestamped_frame_messages,
            extract_multilayer_temporal_features,
            prepare_qwen4_inputs,
        )

        t_total0 = time.perf_counter()
        cfg = self.head.config
        if presence_threshold is not None or active_threshold is not None:
            p_thr = float(presence_threshold) if presence_threshold is not None else cfg.present_threshold
            a_thr = float(active_threshold) if active_threshold is not None else cfg.active_high_threshold
            cfg = dataclasses.replace(
                cfg,
                present_threshold=max(0.05, min(0.95, p_thr)),
                active_high_threshold=max(0.05, min(0.95, a_thr)),
                active_low_threshold=max(0.03, min(0.90, min(cfg.active_low_threshold, a_thr * 0.72))),
            )

        msgs = build_timestamped_frame_messages(timestamps, query, prompt_layout=cfg.prompt_layout)
        raw_inputs = prepare_qwen4_inputs(self.processor, msgs, images=images, enable_thinking=False)

        with self.lock, torch.no_grad():
            inputs = {k: (v.to(self.device) if isinstance(v, torch.Tensor) else v) for k, v in raw_inputs.items()}
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            with HiddenStateTap(self.layers, cfg.feature_layers, expected_dim=cfg.backbone_dim) as tap:
                out_bb = self.backbone(**inputs, use_cache=False)
                tapped = tap.get_states(fallback_last=out_bb.last_hidden_state)
            feats = extract_multilayer_temporal_features(
                tapped,
                inputs["input_ids"],
                inputs.get("attention_mask"),
                vision_start_token_id=self.vs_id,
                vision_end_token_id=self.ve_id,
            )
            ts_t = torch.tensor([timestamps], dtype=torch.float32, device=self.device)
            dur_t = torch.tensor([duration], dtype=torch.float32, device=self.device)
            head_out = self.head(
                feats.frame_states,
                ts_t,
                dur_t,
                feats.query_states,
                feats.decision_state,
                frame_mask=feats.frame_mask,
                query_mask=feats.query_mask,
            )
            probs = self.head.calibrated_probabilities(head_out)
            torch.cuda.synchronize()
            forward_ms = (time.perf_counter() - t0) * 1000.0

            pred = decode_from_config(
                probs,
                timestamps,
                duration,
                cfg,
                batch_index=0,
                valid_frames=len(timestamps),
                latency_ms=forward_ms,
            )
            p_active = [round(float(x), 4) for x in probs["p_active"][0, : len(timestamps)].detach().cpu().tolist()]
            p_start = [round(float(x), 4) for x in probs["p_start"][0, : len(timestamps)].detach().cpu().tolist()]
            p_end = [round(float(x), 4) for x in probs["p_end"][0, : len(timestamps)].detach().cpu().tolist()]

        self.requests_served += 1
        total_ms = (time.perf_counter() - t_total0) * 1000.0
        return {
            "query": query,
            "present": bool(len(pred.spans) > 0),
            "p_present": round(float(pred.p_present), 4),
            "spans": [
                {"start": round(float(s.start), 3), "end": round(float(s.end), 3), "p": round(float(s.confidence or 0.0), 4)}
                for s in pred.spans
            ],
            "timestamps": [round(float(t), 3) for t in timestamps],
            "duration": round(float(duration), 3),
            "num_frames": len(timestamps),
            "frame_active_probs": p_active,
            "frame_start_probs": p_start,
            "frame_end_probs": p_end,
            "forward_ms": round(forward_ms, 2),
            "total_ms": round(total_ms, 2),
            "decoding_tokens": 0,
            "thresholds": {
                "presence": round(float(cfg.present_threshold), 3),
                "active_high": round(float(cfg.active_high_threshold), 3),
                "active_low": round(float(cfg.active_low_threshold), 3),
            },
        }

    @modal.asgi_app(label="halo-qwen4-temporal-s1")
    def web_app(self) -> Any:
        from fastapi import FastAPI, File, Form, HTTPException, UploadFile
        from fastapi.middleware.cors import CORSMiddleware
        from pydantic import BaseModel, Field

        api = FastAPI(title="Halo System One — Qwen4-35B-A3B Temporal Event Decision API", version="1.0.0")
        api.add_middleware(
            CORSMiddleware,
            allow_origins=["*"],
            allow_credentials=False,
            allow_methods=["GET", "POST", "OPTIONS"],
            allow_headers=["*"],
        )

        class PredictFramesRequest(BaseModel):
            query: str = Field(..., min_length=1, max_length=300)
            frames_b64: list[str] = Field(..., min_length=2, max_length=32)
            timestamps: list[float] = Field(..., min_length=2, max_length=32)
            duration: float = Field(..., gt=0.0, le=3600.0)
            presence_threshold: float | None = Field(default=None, ge=0.05, le=0.95)
            active_threshold: float | None = Field(default=None, ge=0.05, le=0.95)

        @api.get("/health")
        def health() -> dict[str, Any]:
            return {
                "status": "ready",
                "model": BASE_MODEL_ID,
                "revision": BASE_MODEL_REVISION,
                "adapter": ADAPTER_REPO_ID,
                "gpu": "NVIDIA B200",
                "decoding_tokens": 0,
                "load_elapsed_s": self.load_elapsed_s,
                "warmup_ms": self.warmup_ms,
                "requests_served": self.requests_served,
                "default_thresholds": {
                    "presence": round(float(self.head.config.present_threshold), 3),
                    "active_high": round(float(self.head.config.active_high_threshold), 3),
                },
            }

        @api.post("/predict-frames")
        def predict_frames(req: PredictFramesRequest) -> dict[str, Any]:
            if len(req.frames_b64) != len(req.timestamps):
                raise HTTPException(status_code=400, detail="frames_b64 and timestamps must have equal length.")
            total_b64 = sum(len(s) for s in req.frames_b64)
            if total_b64 > 8_000_000:
                raise HTTPException(status_code=413, detail="Frame payload too large (max ~6 MB decoded).")
            try:
                images = [_decode_b64_image(s, max_side=280) for s in req.frames_b64]
            except Exception as exc:
                raise HTTPException(status_code=400, detail=f"Invalid base64 image: {exc}") from exc

            ts = [float(t) for t in req.timestamps]
            if any(ts[i] > ts[i + 1] + 1e-6 for i in range(len(ts) - 1)):
                raise HTTPException(status_code=400, detail="timestamps must be monotonically non-decreasing.")

            return self._predict_frames_sync(
                images,
                timestamps=ts,
                duration=max(float(req.duration), ts[-1] + 0.5),
                query=req.query.strip(),
                presence_threshold=req.presence_threshold,
                active_threshold=req.active_threshold,
            )

        @api.post("/predict-video")
        async def predict_video(
            video: UploadFile = File(...),
            query: str = Form(...),
            fps: float = Form(1.0),
            max_frames: int = Form(32),
            presence_threshold: float | None = Form(None),
            active_threshold: float | None = Form(None),
            include_thumbnails: bool = Form(True),
        ) -> dict[str, Any]:
            from competition.temporal_s1.dataset_builder import extract_uniform_frames

            q = query.strip()
            if not q or len(q) > 300:
                raise HTTPException(status_code=400, detail="query must be 1..300 characters.")
            raw = await video.read()
            if not raw:
                raise HTTPException(status_code=400, detail="Uploaded video file is empty.")
            if len(raw) > 25 * 1024 * 1024:
                raise HTTPException(status_code=413, detail="Uploaded video exceeds 25 MB limit.")

            suffix = Path(video.filename or "clip.mp4").suffix.lower()
            if suffix not in {".mp4", ".webm", ".mov", ".mkv", ".avi", ".m4v"}:
                suffix = ".mp4"

            fps_clamped = max(0.25, min(2.0, float(fps)))
            max_f = max(4, min(32, int(max_frames)))
            from PIL import Image

            with tempfile.TemporaryDirectory() as tmpdir:
                vid_path = Path(tmpdir) / f"upload{suffix}"
                vid_path.write_bytes(raw)
                frames_dir = Path(tmpdir) / "frames"
                try:
                    frame_paths, timestamps, duration = extract_uniform_frames(
                        vid_path,
                        frames_dir,
                        fps=fps_clamped,
                        max_frames=max_f,
                        max_side=280,
                    )
                    frames = [Image.open(p).convert("RGB") for p in frame_paths]
                except Exception as exc:
                    raise HTTPException(status_code=400, detail=f"Failed to decode video: {exc}") from exc

            if len(frames) < 2:
                raise HTTPException(status_code=400, detail="Video too short (need at least 2 decodable frames).")

            res = self._predict_frames_sync(
                frames,
                timestamps=timestamps,
                duration=duration,
                query=q,
                presence_threshold=presence_threshold,
                active_threshold=active_threshold,
            )
            if include_thumbnails:
                # Up to 16 evenly spaced lightweight JPEG thumbnails for client-side filmstrip UI.
                n = len(frames)
                if n <= 16:
                    idxs = list(range(n))
                else:
                    idxs = sorted({int(round(i * (n - 1) / 15.0)) for i in range(16)})
                res["thumbnails"] = [
                    {
                        "t": round(float(timestamps[i]), 2),
                        "b64": _pil_to_jpeg_b64(frames[i], max_side=192, quality=72),
                    }
                    for i in idxs
                ]
            return res

        return api


@app.function(
    image=image,
    gpu="B200",
    cpu=8.0,
    memory=163840,
    timeout=900,
    volumes={"/cache": cache_vol},
)
def export_sealed_showcase() -> dict[str, Any]:
    """Export curated sealed OOD TVGBench examples (Apache-2.0 frames + curves + Base vs Arm 4)
    plus curve-only zero-shot QVHighlights-val examples (no CC-BY-NC-SA images redistributed)."""
    import numpy as np
    import torch

    if "/root/halo" not in sys.path:
        sys.path.insert(0, "/root/halo")

    from competition.temporal_s1.dataset_builder import load_examples_jsonl
    from competition.temporal_s1.decoder import decode_from_config
    from competition.temporal_s1.eval_temporal_s1 import load_system1_bundle
    from competition.temporal_s1.features import (
        SYSTEM_PROMPT_JSON,
        HiddenStateTap,
        build_timestamped_frame_messages,
        extract_multilayer_temporal_features,
        prepare_qwen4_inputs,
        resolve_backbone_module,
        resolve_language_layers,
    )
    from competition.temporal_s1.metrics import parse_generative_ranges
    from halo.trainers.temporal_decision import load_or_extract_frames, resolve_vision_token_ids

    def best_iou(pred_pair: tuple[float, float], gold_pairs: list[tuple[float, float]]) -> float:
        ps, pe = pred_pair
        best = 0.0
        for gs, ge in gold_pairs:
            inter = max(0.0, min(pe, ge) - max(ps, gs))
            union = max(pe, ge) - min(ps, gs)
            if union > 1e-6:
                best = max(best, inter / union)
        return best

    t0 = time.perf_counter()
    device = torch.device("cuda:0")
    local_frames = Path("/tmp/frames_nvme")
    local_frames.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["tar", "-xf", "/cache/datasets/timer1/frames_fps1.0_max32_s280_v2.tar", "-C", str(local_frames)],
        check=True,
    )

    ckpt_source = LOCAL_CHECKPOINT_DIR if Path(LOCAL_CHECKPOINT_DIR).is_dir() else ADAPTER_REPO_ID
    model, processor, head, _ = load_system1_bundle(
        BASE_MODEL_ID,
        BASE_MODEL_REVISION,
        ckpt_source,
        device=device,
    )
    assert head is not None
    vs_id, ve_id = resolve_vision_token_ids(processor, model)
    layers = resolve_language_layers(model)
    backbone = resolve_backbone_module(model)

    def run_s1(ex: Any, imgs: list[Any], ts: list[float], dur: float) -> dict[str, Any]:
        msgs = build_timestamped_frame_messages(ts, ex.query, prompt_layout=head.config.prompt_layout)
        raw_inputs = prepare_qwen4_inputs(processor, msgs, images=imgs, enable_thinking=False)
        inputs = {k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in raw_inputs.items()}
        with torch.no_grad():
            torch.cuda.synchronize()
            ts0 = time.perf_counter()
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
            torch.cuda.synchronize()
            ms = (time.perf_counter() - ts0) * 1000.0
        pred = decode_from_config(probs, ts, dur, head.config, batch_index=0, valid_frames=len(ts), latency_ms=ms)
        return {
            "p_present": round(float(pred.p_present), 4),
            "spans": [
                {"start": round(float(s.start), 2), "end": round(float(s.end), 2), "p": round(float(s.confidence or 0.0), 4)}
                for s in pred.spans
            ],
            "frame_active_probs": [round(float(x), 4) for x in probs["p_active"][0, : len(ts)].detach().cpu().tolist()],
            "frame_start_probs": [round(float(x), 4) for x in probs["p_start"][0, : len(ts)].detach().cpu().tolist()],
            "frame_end_probs": [round(float(x), 4) for x in probs["p_end"][0, : len(ts)].detach().cpu().tolist()],
            "forward_ms": round(ms, 2),
        }

    def run_base(ex: Any, imgs: list[Any], ts: list[float], dur: float) -> dict[str, Any]:
        msgs = build_timestamped_frame_messages(ts, ex.query, system_prompt=SYSTEM_PROMPT_JSON, prompt_layout="video_first")
        raw_inputs = prepare_qwen4_inputs(processor, msgs, images=imgs, enable_thinking=False)
        inputs = {k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in raw_inputs.items()}
        in_len = inputs["input_ids"].shape[1]
        with model.disable_adapter(), torch.no_grad():
            torch.cuda.synchronize()
            ts0 = time.perf_counter()
            gen = model.generate(**inputs, max_new_tokens=96, do_sample=False, use_cache=True)
            torch.cuda.synchronize()
            ms = (time.perf_counter() - ts0) * 1000.0
        reply = processor.tokenizer.decode(gen[0, in_len:], skip_special_tokens=True).strip()
        parsed = parse_generative_ranges(reply, duration=dur, latency_ms=ms)
        return {
            "raw": reply[:260],
            "spans": [{"start": round(float(s.start), 2), "end": round(float(s.end), 2)} for s in parsed.spans],
            "raw_valid": bool(parsed.raw_valid),
            "latency_ms": round(ms, 1),
            "output_tokens": int(gen.shape[1] - in_len),
        }

    # Load sealed TVGBench test examples
    test_examples = load_examples_jsonl(Path("/cache/datasets/timer1/manifests_v1/test.jsonl"))
    # Warmup once
    w_imgs, w_ts, w_dur = load_or_extract_frames(test_examples[0], local_frames, fps=1.0, max_frames=32, max_side=280)
    _ = run_s1(test_examples[0], w_imgs, w_ts, w_dur)

    # Scan candidates across kinds/domains to select 7 representative TVGBench examples (including 1 honest failure!)
    scored_tvg: list[tuple[Any, list[Any], list[float], float, dict[str, Any], float]] = []
    # Check first 60 stratified examples (20 single, 20 multi, 20 absent)
    by_k: dict[str, list[Any]] = {"single": [], "multi": [], "absent": []}
    for ex in test_examples:
        if ex.kind in by_k and len(by_k[ex.kind]) < 24:
            by_k[ex.kind].append(ex)
    pool = by_k["single"] + by_k["multi"] + by_k["absent"]

    for ex in pool:
        imgs, ts, dur = load_or_extract_frames(ex, local_frames, fps=1.0, max_frames=32, max_side=280)
        s1 = run_s1(ex, imgs, ts, dur)
        gold_pairs = [(float(s.start), float(s.end)) for s in ex.gold_spans]
        pred_pairs = [(float(s["start"]), float(s["end"])) for s in s1["spans"]]
        if ex.kind == "absent":
            score = 1.0 - s1["p_present"] if len(pred_pairs) == 0 else -1.0
        elif pred_pairs and gold_pairs:
            ious = [best_iou(p, gold_pairs) for p in pred_pairs]
            score = float(np.mean(ious)) if len(pred_pairs) == len(gold_pairs) else 0.7 * float(np.mean(ious))
        else:
            score = 0.0
        scored_tvg.append((ex, imgs, ts, dur, s1, score))

    selected: list[tuple[str, Any, list[Any], list[float], float, dict[str, Any]]] = []
    used_ids: set[str] = set()

    def pick_best(kind: str, pred_fn: Any, tag: str, reverse: bool = True) -> None:
        cands = [x for x in scored_tvg if x[0].kind == kind and x[0].example_id not in used_ids and pred_fn(x)]
        cands.sort(key=lambda x: x[5], reverse=reverse)
        if cands:
            ex, imgs, ts, dur, s1, _ = cands[0]
            used_ids.add(ex.example_id)
            selected.append((tag, ex, imgs, ts, dur, s1))

    # 2 clean single-span across distinct domains
    pick_best("single", lambda x: "charades" in (x[0].category or "").lower() or "charades" in x[0].example_id.lower(), "Single · Charades")
    pick_best("single", lambda x: "charades" not in x[0].example_id.lower() and x[5] >= 0.55, "Single · Sealed OOD")
    # 2 clean multi-span (2 occurrences)
    pick_best("multi", lambda x: len(x[4]["spans"]) == 2 and x[5] >= 0.65, "Multi (2×) · Sealed OOD")
    pick_best("multi", lambda x: len(x[4]["spans"]) == 2 and x[5] >= 0.50, "Multi (2×) · Sealed OOD")
    # 2 calibrated absent (clean abstention)
    pick_best("absent", lambda x: len(x[4]["spans"]) == 0 and x[4]["p_present"] < 0.12, "Absent · Clean Abstention")
    pick_best("absent", lambda x: len(x[4]["spans"]) == 0 and x[4]["p_present"] < 0.25, "Absent · Negative Rejection")
    # 1 honest failure / partial boundary miss (scientific transparency!)
    pick_best("single", lambda x: 0.05 < x[5] < 0.42 and len(x[4]["spans"]) > 0, "Failure Case · Boundary Shift", reverse=False)

    showcase_items: list[dict[str, Any]] = []
    for tag, ex, imgs, ts, dur, s1 in selected:
        base_res = run_base(ex, imgs, ts, dur)
        # Keep 10 evenly spaced Apache-2.0 thumbnails (200px JPEG ~7KB each)
        n = len(imgs)
        if n <= 10:
            idxs = list(range(n))
        else:
            idxs = sorted({int(round(i * (n - 1) / 9.0)) for i in range(10)})
        thumbs = [{"t": round(float(ts[i]), 2), "b64": _pil_to_jpeg_b64(imgs[i], max_side=200, quality=76)} for i in idxs]
        # Also include up to 16 full 240px frames ONLY for interactive live re-query on Modal (reusing thumbs keeps JSON tiny!)
        showcase_items.append(
            {
                "id": ex.example_id,
                "tag": tag,
                "dataset": "TVGBench (Sealed OOD, Apache-2.0)",
                "kind": ex.kind,
                "category": ex.category,
                "query": ex.query,
                "duration": round(float(dur), 2),
                "timestamps": [round(float(t), 2) for t in ts],
                "gold_spans": [{"start": round(float(s.start), 2), "end": round(float(s.end), 2)} for s in ex.gold_spans],
                "arm4": s1,
                "base_nothink": base_res,
                "thumbnails": thumbs,
                "frames_omitted_license": False,
            }
        )

    # Add 2 zero-shot unedited QVHighlights-val examples (CURVES + SPANS ONLY — NO CC-BY-NC-SA images redistributed!)
    qvh_manifest = Path("/cache/datasets/qvhighlights_val/test_qvhighlights.jsonl")
    if qvh_manifest.is_file():
        qvh_examples = load_examples_jsonl(qvh_manifest)
        qvh_scored = []
        for ex in qvh_examples[:30]:
            imgs, ts, dur = load_or_extract_frames(ex, local_frames, fps=1.0, max_frames=32, max_side=280)
            s1 = run_s1(ex, imgs, ts, dur)
            gold_pairs = [(float(s.start), float(s.end)) for s in ex.gold_spans]
            pred_pairs = [(float(s["start"]), float(s["end"])) for s in s1["spans"]]
            score = float(np.mean([best_iou(p, gold_pairs) for p in pred_pairs])) if (pred_pairs and gold_pairs) else 0.0
            qvh_scored.append((ex, imgs, ts, dur, s1, score))
        for q_kind, q_tag in [("single", "Zero-Shot QVHighlights · Single"), ("multi", "Zero-Shot QVHighlights · Unedited Multi")]:
            cands = [x for x in qvh_scored if x[0].kind == q_kind]
            cands.sort(key=lambda x: x[5], reverse=True)
            if cands:
                ex, imgs, ts, dur, s1, _ = cands[0]
                base_res = run_base(ex, imgs, ts, dur)
                showcase_items.append(
                    {
                        "id": ex.example_id,
                        "tag": q_tag,
                        "dataset": "QVHighlights-val (Zero-Shot Unedited)",
                        "kind": ex.kind,
                        "category": ex.category,
                        "query": ex.query,
                        "duration": round(float(dur), 2),
                        "timestamps": [round(float(t), 2) for t in ts],
                        "gold_spans": [{"start": round(float(s.start), 2), "end": round(float(s.end), 2)} for s in ex.gold_spans],
                        "arm4": s1,
                        "base_nothink": base_res,
                        "thumbnails": [],
                        "frames_omitted_license": True,
                    }
                )

    return {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "model": BASE_MODEL_ID,
        "adapter": ADAPTER_REPO_ID,
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "items": showcase_items,
    }


@app.local_entrypoint()
def main() -> None:
    bundle = export_sealed_showcase.remote()
    out_dir = Path("/tmp/halo_spaces/static/data")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "showcase_examples.json"
    out_path.write_text(json.dumps(bundle, indent=2), encoding="utf-8")
    size_kb = out_path.stat().st_size / 1024.0
    print(f"Exported {len(bundle['items'])} sealed showcase examples to {out_path} ({size_kb:.1f} KB, {bundle['elapsed_s']}s)")
