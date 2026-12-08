"""Token-free 3-seed judge reproducibility verification on Modal 1xB200.

Runs the exact public judge command (`competition/temporal_s1/eval_temporal_s1.py`) with NO HF_TOKEN,
downloading BOTH the model (`arpagon/qwen4-35b-a3b-temporal-s1`) and test manifest
(`arpagon/halo-temporal-s1-dataset/data/test.jsonl`) anonymously from HuggingFace Hub.

Usage (from /home/arpagon/Workspace/arpagon/halo):
    modal run competition/temporal_s1/modal_verify_judge_eval.py
"""

from __future__ import annotations

import json
import os
import subprocess
import time
from pathlib import Path
from typing import Any

import modal

APP_NAME = "halo-qwen4-temporal-s1-judge-verify"
CACHE_VOLUME_NAME = "halo-qwen4-cache"

_HERE = Path(__file__).resolve()
REPO_ROOT = _HERE.parents[2] if len(_HERE.parents) > 2 else Path("/root/halo")

app = modal.App(APP_NAME)
cache_vol = modal.Volume.from_name(CACHE_VOLUME_NAME, create_if_missing=False)

# Identical cached image layers to modal_train_arm4.py (0s rebuild)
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
    )


@app.function(
    image=image,
    gpu="B200",
    cpu=8.0,
    memory=163840,
    timeout=1800,
    volumes={"/cache": cache_vol},
)
def run_token_free_judge_eval(
    checkpoint_repo: str = "arpagon/qwen4-35b-a3b-temporal-s1",
    dataset_repo: str = "arpagon/halo-temporal-s1-dataset",
    seeds: str = "42,43,44",
    base_max_examples: int = 60,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    # Explicitly strip any HF token from subprocess env to prove 100% anonymous judge reproducibility
    env = dict(os.environ)
    for k in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HUGGINGFACE_HUB_TOKEN"):
        env.pop(k, None)
    env["PYTHONPATH"] = "/root/halo"

    # Unpack pre-extracted frames tar onto local NVMe so test takes ~5 min instead of re-downloading 13GB zip
    local_frames = Path("/tmp/frames_nvme")
    local_frames.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["tar", "-xf", "/cache/datasets/timer1/frames_fps1.0_max32_s280_v2.tar", "-C", str(local_frames)],
        check=True,
    )

    out_json = Path("/tmp/judge_eval_3seed_report.json")
    cmd = [
        "python3",
        "/root/halo/competition/temporal_s1/eval_temporal_s1.py",
        "--mode",
        "compare",
        "--checkpoint",
        checkpoint_repo,
        "--dataset-repo",
        dataset_repo,
        "--split",
        "test",
        "--frames-root",
        str(local_frames),
        "--seeds",
        seeds,
        "--base-max-examples",
        str(base_max_examples),
        "--run-general-check",
        "--output-json",
        str(out_json),
    ]
    print("[Judge Verify] Running token-free command:", " ".join(cmd), flush=True)
    subprocess.run(cmd, env=env, check=True)

    report = json.loads(out_json.read_text(encoding="utf-8"))
    report["token_free_verified"] = True
    report["verify_elapsed_s"] = round(time.perf_counter() - t0, 1)
    print(
        "[Judge Verify PASSED]",
        json.dumps(
            {
                "system1_3seed_summary": report["system1"]["summary"],
                "base_matched_f1_0.5": report["base_generative"]["metrics"]["event_micro"]["iou_0.5"]["f1"],
                "system1_matched_f1_0.5": report["system1_matched_to_base"]["event_micro"]["iou_0.5"]["f1"],
                "general_check_base": report["general_check"]["base"]["overall_accuracy"],
                "general_check_tuned": report["general_check"]["tuned"]["overall_accuracy"],
                "general_check_delta": report["general_check"]["delta_overall"],
                "elapsed_s": report["verify_elapsed_s"],
            },
            indent=2,
        ),
        flush=True,
    )
    return report


@app.local_entrypoint()
def main() -> None:
    report = run_token_free_judge_eval.remote()
    out_path = Path(__file__).resolve().parent / "judge_eval_3seed_report.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved token-free 3-seed judge report locally to {out_path}")
