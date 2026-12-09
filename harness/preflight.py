"""preflight.py — refuse to measure on an unverified setup.

Checks (METHODOLOGY.md): every GGUF's SHA-256 matches checksums/gguf.sha256;
the dataset hash matches bench.toml; no behaviour-changing env override is
set; the llama.cpp tools exist; official runs require a clean git tree.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as cfgmod  # noqa: E402
import env_capture  # noqa: E402


def _expected_gguf_hashes() -> dict[str, str]:
    path = cfgmod.REPO_ROOT / "checksums" / "gguf.sha256"
    expected = {}
    if path.is_file():
        for line in path.read_text().splitlines():
            parts = line.split()
            if len(parts) == 2:
                expected[Path(parts[1]).name] = parts[0]
    return expected


def git_dirty() -> bool:
    try:
        out = subprocess.run(["git", "status", "--porcelain"],
                             cwd=cfgmod.REPO_ROOT, capture_output=True, text=True, timeout=20)
        return bool(out.stdout.strip())
    except Exception:
        return True  # cannot prove clean -> treat as dirty


def harness_commit() -> str | None:
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"],
                             cwd=cfgmod.REPO_ROOT, capture_output=True, text=True, timeout=20)
        return out.stdout.strip() or None
    except Exception:
        return None


def run_preflight(config: dict, official: bool) -> list[str]:
    """Return a list of problems; empty means go."""
    problems = []

    blocked = env_capture.blocked_overrides_present()
    if blocked:
        problems.append(f"blocked env override(s) set: {', '.join(blocked)}")

    expected = _expected_gguf_hashes()
    gdir = cfgmod.gguf_dir()
    for name in config["model"]["files"]:
        f = gdir / name
        if not f.is_file():
            problems.append(f"missing GGUF: {f}")
            continue
        if name not in expected:
            problems.append(f"no pinned hash for {name} in checksums/gguf.sha256 "
                            "(run scripts/make_gguf.sh on the build machine)")
            continue
        actual = cfgmod.sha256_file(f)
        if actual != expected[name]:
            problems.append(f"GGUF hash mismatch for {name}: {actual} != {expected[name]}")

    ds = cfgmod.dataset_path()
    if not ds.is_file():
        problems.append(f"missing dataset: {ds} (run scripts/fetch_data.sh)")
    elif cfgmod.sha256_file(ds) != config["dataset"]["sha256"]:
        problems.append("dataset hash mismatch vs bench.toml")

    for tool in ("llama-bench", "llama-perplexity"):
        if cfgmod.find_llama_bin(tool) is None:
            problems.append(f"llama.cpp tool not found: {tool} "
                            "(set LLAMA_BIN_DIR or build the pinned commit)")

    if official and git_dirty():
        problems.append("official run refused: git working tree is not clean")

    return problems
