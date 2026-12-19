# System One Video Temporal (`Qwen4-35B-A3B` + `EventRanges`)

A single-forward-pass, calibrated **System One** video temporal event decision model built on [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B).

Instead of generating autoregressive text tokens to localize moments in a video, the model reads multi-layer video and query hidden states in **one forward pass (`0` decoding tokens)** and outputs calibrated presence probability `p(present)` plus ordered temporal intervals `EventRanges = [[start, end), ...]` — running in **~150–218 ms** on 1× NVIDIA B200.

## Live Demos & Open Artifacts

- **Interactive Writeup & Video Uploader:** [huggingface.co/spaces/arpagon/qwen4-temporal-s1](https://huggingface.co/spaces/arpagon/qwen4-temporal-s1)
- **Live Webcam WebRTC Demo (Gradio 7 + Modal B200):** [huggingface.co/spaces/arpagon/qwen4-temporal-s1-live](https://huggingface.co/spaces/arpagon/qwen4-temporal-s1-live)
- **Open Weights (LoRA + `TemporalDecisionHead`):** [huggingface.co/arpagon/qwen4-35b-a3b-temporal-s1](https://huggingface.co/arpagon/qwen4-35b-a3b-temporal-s1)
- **Open Dataset & Sealed Test Split:** [huggingface.co/datasets/arpagon/halo-temporal-s1-dataset](https://huggingface.co/datasets/arpagon/halo-temporal-s1-dataset)

---

## Key Results

All headline numbers come from the token-free, 3-seed Hub reload evaluation ([`competition/temporal_s1/judge_eval_3seed_report.json`](competition/temporal_s1/judge_eval_3seed_report.json)) on 1× NVIDIA `B200` (`bf16` + SDPA, 1.0 fps uniform sampling, max 32 frames, max side 280 px, batch size 1, seeds `42, 43, 44`), plus in-training ablations ([`arm4_qwen4_halo_report.json`](competition/temporal_s1/arm4_qwen4_halo_report.json), [`arm3_qwen4_report.json`](competition/temporal_s1/arm3_qwen4_report.json)).

| Benchmark / Slice | Metric | Base `Qwen4-35B-A3B` | System One (Arm 4) | Delta |
|---|---|---:|---:|---|
| **TVGBench sealed matched-60** (Hub reload) | Event F1@0.5 | `0.0656` | **`0.5849`** | **8.9×** |
| **TVGBench sealed matched-60** (Hub reload) | Event F1@0.3 | `0.0656` | **`0.6604`** | **10.1×** |
| **TVGBench sealed matched-60** (Hub reload) | Event F1@0.7 | `0.0000` | **`0.4528`** | — |
| **TVGBench sealed matched-60** (Hub reload) | Presence Brier (↓) | `0.6333` | **`0.1219`** | **-0.5114** |
| **TVGBench sealed matched-60** (Hub reload) | Latency p50 (↓) | `320.75 ms` | **`218.6 ms`** | **1.47× faster** |
| **TVGBench sealed full-288** (3-seed Hub reload) | Event F1@0.5 | `0.3013` *(Arm 3 frozen head)* | **`0.5012`** (`std = 0.0000`) | **+0.1999** |
| **TVGBench sealed matched-18** vs Base Thinking (`768` tok) | Event F1@0.5 / p50 | `0.0000` / `37,144 ms` | **`0.5000`** / **`175.55 ms`** | **~211× faster** |
| **QVHighlights-val** zero-shot unedited (matched-40) | Event F1@0.5 / Brier | `0.1443` / `0.3750` | **`0.2476`** / **`0.0297`** | **1.72× F1** |
| **Halo 40-item General Check** | Accuracy | `0.925` (`37/40`) | **`0.950`** (`38/40`) | **+0.025** (0 drift) |

---

## Architecture

1. **Backbone (`Qwen/Qwen4-35B-A3B`, pinned rev `849378c8db0d4537b7c6731738147378729d8920`):**
   - Surgical language-only PEFT LoRA (`r=16` on QSA + GatedDeltaNet projections).
   - Vision tower, router, MoE experts, and PLE stay completely frozen.
   - Regularized every 4 micro-steps by a representation self-anchor (SmoothL1 + cosine similarity against the adapter-disabled base model) to preserve general VLM/LLM capability.
2. **Multi-Layer `TemporalDecisionHead` (`14.7M` parameters, [`competition/temporal_s1/head.py`](competition/temporal_s1/head.py)):**
   - Taps hidden states at layers `23, 31, 39` and collapses Qwen4's `hc_count=4` hyper-connection streams.
   - Pools timestamped vision-frame and query states to predict calibrated frame-level `p_active(t)`, boundary probabilities (`p_start(t)`, `p_end(t)`), and clip-level presence `p_present` in a single forward pass.
3. **Deterministic Hysteresis Decoder & Post-Hoc Calibration ([`competition/temporal_s1/decoder.py`](competition/temporal_s1/decoder.py)):**
   - Converts calibrated frame curves into ordered half-open spans `[[start, end), ...]` or clean abstention `[]` when below threshold.

---

## Repository Layout

```text
competition/
  temporal_s1/
    head.py                   # Multi-layer TemporalDecisionHead (14.7M params)
    features.py               # Hidden-state tap & timestamped frame formatting
    decoder.py                # Calibrated span decoding + abstention
    schema.py                 # EventRanges data contracts
    metrics.py                # Event micro F1@IoU, Brier, absent accuracy
    dataset_builder.py        # Uniform frame extraction & manifest builder
    eval_temporal_s1.py       # Standalone compare / multi-seed evaluator
    general_check.py          # 40-item general-capability regression check
    modal_serve_s1.py         # Scale-to-zero Modal 1xB200 FastAPI inference API
    modal_train_arm3.py       # Arm 3 frozen-head baseline trainer on Modal
    modal_train_arm4.py       # Arm 4 LoRA + head trainer on Modal
    modal_verify_judge_eval.py# Token-free 3-seed Hub reload verifier
    tests/test_temporal_s1.py # Unit tests for head, decoder, schema, and metrics
    *.json                    # Verified evaluation reports
  spaces/
    writeup/                  # Static interactive explorer + live upload Space
    webrtc_live/              # Gradio 7 native WebRTC live webcam HUD Space
halo/
  configs/temporal_decision.py# HaloTemporalDecisionConfig
  trainers/temporal_decision.py# HaloTemporalDecisionTrainer (Halo 1.3.1 native)
scripts/
  training/temporal_decision.py # Training CLI entrypoint (inside Halo 1.3.1)
  demo/render_xqc_epic.py     # 1080p30 synchronized probability-curve HUD renderer
examples/
  sft/qwen4/qwen4-35b-a3b-1gpu-temporal-s1.yaml
```

---

## Quick Start

### 1. Run unit tests (CPU)

```bash
pytest competition/temporal_s1/tests/test_temporal_s1.py
```

### 2. Deploy serverless 1×B200 inference API on Modal

```bash
modal deploy competition/temporal_s1/modal_serve_s1.py
```

Endpoints exposed:
- `GET /health` — model readiness and default thresholds
- `POST /predict-video` — upload a short clip (`MP4`/`WebM`/`MOV` ≤ 25 MB) + natural-language `query`
- `POST /predict-frames` — timestamped base64 JPEG frames (2–32 frames, used by the live WebRTC Space)

### 3. Reproduce the 3-seed Hub evaluation (inside Halo 1.3.1)

The training and native Halo evaluation modules (`halo/trainers/temporal_decision.py`, `scripts/training/temporal_decision.py`) plug directly into [White Circle Halo 1.3.1](https://github.com/whitecircle/halo) (`public.ecr.aws/whitecircle/halo:blackwell-1.3.1`, `transformers >= 5.26.0`):

```bash
python3 competition/temporal_s1/eval_temporal_s1.py \
  --mode compare \
  --checkpoint arpagon/qwen4-35b-a3b-temporal-s1 \
  --dataset-repo arpagon/halo-temporal-s1-dataset \
  --split test \
  --frames-root /tmp/temporal_s1_frames \
  --seeds 42,43,44 \
  --base-max-examples 60 \
  --run-general-check \
  --output-json /tmp/eval_temporal_s1_report.json
```

### 4. Render a synchronized 1080p30 HUD demo video

Requires `pycairo`, `numpy`, `scipy`, and `ffmpeg`:

```bash
python3 scripts/demo/render_xqc_epic.py \
  --video clip.mp4 \
  --results modal_results.json \
  --output demo_1080p.mp4
```

---

## Limitations

- Uniform `1.0 fps` sampling capped at `32` frames (`max_side=280 px`) bounds temporal precision on long videos (>60 s) and sub-second actions; audio is not used.
- Removing autoregressive decoding gives `~150–218 ms` single-pass responses in exchange for multi-step chain-of-thought reasoning.
- Trained on `2,660` curated TimeRFT rows (`1,200` single-span, `260` composed multi-span, `1,200` hard-negative absent); unedited zero-shot multi-span localization (`0.2476` F1@0.5 on QVHighlights-val) and visually close negative queries still have clear headroom.
- Running `qwen4_moe` requires `transformers >= 5.26.0`, and scale-to-zero Modal B200 cold starts take ~45–70 s before warm requests serve in ~130–210 ms.

---

## Credits & License

Built on:
- [White Circle Halo](https://github.com/whitecircle/halo) (Halo 1.3.1)
- [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) (Apache-2.0)
- [`Boshenxx/TimeR1-Dataset`](https://huggingface.co/datasets/Boshenxx/TimeR1-Dataset) (Apache-2.0), [`HuggingFaceH4/ultrachat_200k`](https://huggingface.co/datasets/HuggingFaceH4/ultrachat_200k) (MIT), [`jwnt4/qvhighlights-val`](https://huggingface.co/datasets/jwnt4/qvhighlights-val) (CC-BY-NC-SA 4.0, eval-only, not redistributed)
- [Gradio 7 native WebRTC](https://github.com/gradio-app/gradio/pull/13965) (Apache-2.0)

Licensed under the [Apache License 2.0](LICENSE).
