#!/usr/bin/env bash
# Lightweight runtime patch (<90s, no container rebuild/restart) for Halo 1.3.0 Docker images
# when upstream PR #435 (release/1.3.1: transformers>=5.26.0 + kernels) is not yet baked in.
set -euo pipefail

python3 - <<'PY'
import importlib.util
from packaging.version import Version
import subprocess, sys

needed = []
try:
    import transformers
    if Version(transformers.__version__) < Version("5.26.0"):
        needed.append("transformers>=5.26.0")
except Exception:
    needed.append("transformers>=5.26.0")

for mod, pkg in [
    ("kernels", "kernels"),
    ("xgrammar", "xgrammar"),
    ("qwen_vl_utils", "qwen-vl-utils>=0.0.14"),
    ("av", "av"),
    ("peft", "peft"),
    ("einops", "einops"),
]:
    if importlib.util.find_spec(mod) is None:
        needed.append(pkg)

if not needed:
    print("[patch_halo_image] All Qwen4-35B-A3B Temporal S1 runtime dependencies already present.")
    sys.exit(0)

print(f"[patch_halo_image] Installing missing runtime packages: {needed}")
subprocess.check_call([sys.executable, "-m", "pip", "install", "--no-cache-dir", *needed])
print("[patch_halo_image] Runtime patch complete.")
PY
