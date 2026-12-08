---
title: System One Qwen4-35B-A3B — Live Gradio 7 WebRTC
emoji: ⚡
colorFrom: yellow
colorTo: red
sdk: gradio
sdk_version: 7.0.0.dev0
app_file: app.py
pinned: false
license: apache-2.0
short_description: Live Gradio 7 WebRTC + Modal B200 Qwen4-35B-A3B video demo
---

# System One Video Temporal Event Decisions — Live Gradio 7 WebRTC Demo

Real-time streaming temporal event detection with **`Qwen/Qwen4-35B-A3B`** post-trained in **Halo** (`arpagon/qwen4-35b-a3b-temporal-s1`), running in **one forward pass (~180 ms, 0 decoding tokens)** on a serverless **Modal `1×B200`** GPU over **Gradio 7 native WebRTC** (`transport="webrtc"`, `AsyncVideoStreamHandler`, per-session turn queue).

- **Full Writeup & Sealed Benchmark Explorer:** [huggingface.co/spaces/arpagon/qwen4-temporal-s1](https://huggingface.co/spaces/arpagon/qwen4-temporal-s1)
- **Post-Trained Adapter & Head:** [huggingface.co/arpagon/qwen4-35b-a3b-temporal-s1](https://huggingface.co/arpagon/qwen4-35b-a3b-temporal-s1)
- **Dataset:** [huggingface.co/datasets/arpagon/halo-temporal-s1-dataset](https://huggingface.co/datasets/arpagon/halo-temporal-s1-dataset)
- **Team lead:** `@arpagon` · **Platforms used:** Modal (`1×B200` training, verification & serverless serving), Hugging Face (Model, Dataset, Spaces, Gradio 7)
