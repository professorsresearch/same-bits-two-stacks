"""env_capture.py — environment snapshot for a run, allowlisted + redacted.

Measurement protocol (METHODOLOGY.md): the same GGUF files are measured on
both stacks (CUDA baseline locally, ROCm on the rented MI300X later); the
timing methodology is identical on both — llama-bench's own timing over
10 repetitions x 3 processes for throughput, full-test-set llama-perplexity
for quality — so the environment record is what lets a reader judge what a
number was measured ON. Only allowlisted variables are captured; anything
matching TOKEN/KEY/SECRET, hostnames, IPs and home paths are never written.
"""
from __future__ import annotations

import os
import platform
import re
import subprocess
import sys
from datetime import datetime, timezone

ALLOW_PREFIXES = ("GGML_", "CUDA_", "HIP_", "HSA_", "ROC", "HIPBLASLT_", "LLAMA_")
BLOCKED_OVERRIDES = ("HSA_OVERRIDE_GFX_VERSION", "CUDA_LAUNCH_BLOCKING")
REDACT = re.compile(r"TOKEN|KEY|SECRET|PASSWORD", re.IGNORECASE)


def _run(cmd: list[str]) -> str | None:
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=20)
        return out.stdout.strip() if out.returncode == 0 else None
    except Exception:
        return None


def gpu_snapshot() -> dict:
    """Best-effort GPU identity + thermals via the vendor CLI; nulls if absent."""
    snap = {"tool": None, "name": None, "vram_mib": None,
            "temp_c": None, "power_w": None, "clocks_mhz": None, "driver": None}
    q = "name,memory.total,temperature.gpu,power.draw,clocks.sm,driver_version"
    out = _run(["nvidia-smi", f"--query-gpu={q}", "--format=csv,noheader,nounits"])
    if out:
        parts = [p.strip() for p in out.splitlines()[0].split(",")]
        if len(parts) == 6:
            snap.update(tool="nvidia-smi", name=parts[0], driver=parts[5])
            for key, val in (("vram_mib", parts[1]), ("temp_c", parts[2]),
                             ("power_w", parts[3]), ("clocks_mhz", parts[4])):
                try:
                    snap[key] = float(val)
                except ValueError:
                    pass
        return snap
    out = _run(["amd-smi", "static", "--json"]) or _run(["rocm-smi", "--showproductname"])
    if out:
        snap["tool"] = "amd-smi/rocm-smi"
        snap["name"] = out[:200]
    return snap


def capture() -> dict:
    env = {}
    for k, v in sorted(os.environ.items()):
        if k.startswith(ALLOW_PREFIXES) and not REDACT.search(k):
            env[k] = v
    return {
        "t_utc": datetime.now(timezone.utc).isoformat(),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "cpu": platform.processor() or platform.machine(),
        "kernel": platform.release(),
        "env_allowlisted": env,
        "gpu": gpu_snapshot(),
    }


def blocked_overrides_present() -> list[str]:
    return [k for k in BLOCKED_OVERRIDES if os.environ.get(k)]
