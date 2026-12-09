"""config.py — load bench.toml, expose pins, compute the config hash.

The SHA-256 of bench.toml's exact bytes is stamped on every result record;
rows with differing config hashes are never pooled by the report step.
Standard library only.
"""
from __future__ import annotations

import hashlib
import tomllib
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = REPO_ROOT / "bench.toml"


def load_config(path: Path = CONFIG_PATH) -> dict:
    with open(path, "rb") as f:
        return tomllib.load(f)


def config_sha256(path: Path = CONFIG_PATH) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def gguf_dir() -> Path:
    return REPO_ROOT / "models" / "gguf"


def dataset_path() -> Path:
    return REPO_ROOT / "data" / "wiki.test.raw"


def find_llama_bin(name: str) -> Path | None:
    """Locate a llama.cpp tool: $LLAMA_BIN_DIR, the repo-local build, or PATH."""
    import os
    import shutil

    candidates = []
    if os.environ.get("LLAMA_BIN_DIR"):
        candidates.append(Path(os.environ["LLAMA_BIN_DIR"]) / name)
    candidates.append(REPO_ROOT / "llama.cpp" / "build" / "bin" / name)
    found = shutil.which(name)
    if found:
        candidates.append(Path(found))
    for c in candidates:
        if c.is_file() and os.access(c, os.X_OK):
            return c
    return None
