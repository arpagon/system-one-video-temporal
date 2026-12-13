"""Token-free 3-seed judge reproducibility verification inside the EXACT official Halo 1.3.1 Blackwell image.

Runs the exact public judge command (`competition/temporal_s1/eval_temporal_s1.py`) inside unmodified
`public.ecr.aws/whitecircle/halo:blackwell-1.3.1` with ZERO pip/apt installs and NO HF_TOKEN, downloading
BOTH the model (`arpagon/qwen4-35b-a3b-temporal-s1`) and test manifest
(`arpagon/halo-temporal-s1-dataset/data/test.jsonl`) anonymously from HuggingFace Hub.

Usage (from /home/arpagon/Workspace/arpagon/halo):
    MODAL_IMAGE_BUILDER_VERSION=2025.06 modal run competition/temporal_s1/modal_verify_judge_eval.py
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
HALO_JUDGE_IMAGE = "public.ecr.aws/whitecircle/halo:blackwell-1.3.1"

_HERE = Path(__file__).resolve()
REPO_ROOT = _HERE.parents[2] if len(_HERE.parents) > 2 else Path("/workspace")

app = modal.App(APP_NAME)
cache_vol = modal.Volume.from_name(CACHE_VOLUME_NAME, create_if_missing=False)

# Exact unmodified official Halo 1.3.1 judge image (ZERO pip/apt installs!)
image = (
    modal.Image.from_registry(HALO_JUDGE_IMAGE)
    .entrypoint([])
    .env(
        {
            "HF_HOME": "/cache/hf",
            "HF_HUB_ENABLE_HF_TRANSFER": "0",
            "TOKENIZERS_PARALLELISM": "false",
            "HALO_TORCH_NUM_THREADS": "8",
            "PYTHONPATH": "/workspace",
        }
    )
)
if modal.is_local():
    image = (
        image.add_local_dir(
            local_path=str(REPO_ROOT / "competition/temporal_s1"),
            remote_path="/workspace/competition/temporal_s1",
            ignore=["__pycache__", "*.pyc", "*.json"],
        )
        .add_local_file(
            local_path=str(REPO_ROOT / "halo/trainers/temporal_decision.py"),
            remote_path="/workspace/halo/trainers/temporal_decision.py",
        )
        .add_local_file(
            local_path=str(REPO_ROOT / "halo/configs/temporal_decision.py"),
            remote_path="/workspace/halo/configs/temporal_decision.py",
        )
        .add_local_file(
            local_path=str(REPO_ROOT / "scripts/training/temporal_decision.py"),
            remote_path="/workspace/scripts/training/temporal_decision.py",
        )
        .add_local_file(
            local_path=str(REPO_ROOT / "examples/sft/qwen4/qwen4-35b-a3b-1gpu-temporal-s1.yaml"),
            remote_path="/workspace/examples/sft/qwen4/qwen4-35b-a3b-1gpu-temporal-s1.yaml",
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
    use_cached_frames: bool = True,
) -> str:
    t0 = time.perf_counter()
    # Explicitly strip any HF token from subprocess env to prove 100% anonymous judge reproducibility
    env = dict(os.environ)
    for k in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HUGGINGFACE_HUB_TOKEN"):
        env.pop(k, None)
    env["PYTHONPATH"] = "/workspace"

    # Run CPU unit tests inside the exact Halo 1.3.1 judge image first
    print("[Judge Verify] Running unit tests inside unmodified Halo 1.3.1 image...", flush=True)
    subprocess.run(
        ["python3", "-m", "unittest", "discover", "-s", "/workspace/competition/temporal_s1/tests", "-v"],
        env=env,
        cwd="/workspace",
        check=True,
    )

    local_frames = Path("/tmp/temporal_s1_frames")
    local_frames.mkdir(parents=True, exist_ok=True)
    if use_cached_frames:
        subprocess.run(
            ["tar", "-xf", "/cache/datasets/timer1/frames_fps1.0_max32_s280_v2.tar", "-C", str(local_frames)],
            check=True,
        )

    out_json = Path("/tmp/judge_eval_3seed_report.json")
    cmd = [
        "python3",
        "/workspace/competition/temporal_s1/eval_temporal_s1.py",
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
    subprocess.run(cmd, env=env, cwd="/workspace", check=True)

    report = json.loads(out_json.read_text(encoding="utf-8"))
    report["token_free_verified"] = True
    report["judge_image"] = HALO_JUDGE_IMAGE
    report["verify_elapsed_s"] = round(time.perf_counter() - t0, 1)
    print(
        "[Judge Verify PASSED in Halo 1.3.1]",
        json.dumps(
            {
                "judge_image": HALO_JUDGE_IMAGE,
                "system1_3seed_summary": report["system1"]["summary"],
                "base_matched_f1_0.5": report["base_generative"]["metrics"]["event_micro"]["iou_0.5"]["f1"],
                "system1_matched_f1_0.5": report["system1_matched_to_base"]["event_micro"]["iou_0.5"]["f1"],
                "system1_matched_brier": report["system1_matched_to_base"]["calibration"]["presence_brier"],
                "system1_matched_p50_ms": report["system1_matched_to_base"]["operational"]["latency_p50_ms"],
                "general_check_base": report["general_check"]["base"]["overall_accuracy"],
                "general_check_tuned": report["general_check"]["tuned"]["overall_accuracy"],
                "general_check_delta": report["general_check"]["delta_overall"],
                "elapsed_s": report["verify_elapsed_s"],
            },
            indent=2,
        ),
        flush=True,
    )
    return json.dumps(report, indent=2)


@app.local_entrypoint()
def main(use_cached_frames: bool = True) -> None:
    report_str = run_token_free_judge_eval.remote(use_cached_frames=use_cached_frames)
    out_path = Path(__file__).resolve().parent / "judge_eval_3seed_report.json"
    out_path.write_text(report_str, encoding="utf-8")
    print(f"Saved token-free 3-seed Halo 1.3.1 judge report locally to {out_path}")
