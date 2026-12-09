"""run_ppl.py — perplexity via llama-perplexity, same protocol on both stacks.

MEASUREMENT PROTOCOL (METHODOLOGY.md §6 — identical on CUDA and ROCm):
  * Same GGUF file, same dataset bytes (SHA-256 pinned in bench.toml and
    verified in preflight), same tokenizer (embedded in the GGUF).
  * llama.cpp's own convention: 512-token context window, non-overlapping
    512-token chunks, only the second half of each chunk scored (the tool's
    pre-existing approach, ppl_stride left at its default of 0).
  * Official runs score EVERY chunk of the WikiText-2 test set; the quick
    subset is the first 40 chunks, pre-registered, and is a subset of the
    official runs — never a different sample.
  * Reported: the tool's "Final estimate: PPL = x +/- y", plus token count
    and chunk count parsed from the run log. Rows whose token/chunk counts
    differ across stacks are refused comparison by the report step.
"""
from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as cfgmod  # noqa: E402

PPL_RE = re.compile(r"Final estimate: PPL = ([0-9.]+) \+/- ([0-9.]+)")
CHUNKS_RE = re.compile(r"computing over (\d+) chunks, n_ctx=(\d+)")
TOKENS_RE = re.compile(r"(\d+) tokens")


def parse_ppl_output(text: str) -> dict | None:
    m = PPL_RE.search(text)
    if not m:
        return None
    out = {"ppl": float(m.group(1)), "ppl_err": float(m.group(2))}
    c = CHUNKS_RE.search(text)
    if c:
        out["n_chunks"] = int(c.group(1))
    return out


def run_ppl(config: dict, run_dir: Path, base_record: dict,
            quick: bool = False) -> list[dict]:
    binary = cfgmod.find_llama_bin("llama-perplexity")
    ppl_cfg = config["perplexity"]
    chunks = ppl_cfg["quick_chunks"] if quick else ppl_cfg["chunks"]
    raw_dir = run_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    records: list[dict] = []

    for name in config["model"]["files"]:
        gguf = cfgmod.gguf_dir() / name
        cmd = [
            str(binary), "-m", str(gguf), "-f", str(cfgmod.dataset_path()),
            "-c", str(ppl_cfg["context"]),
            "-b", str(config["run"]["batch"]), "-ub", str(config["run"]["ubatch"]),
            "-t", str(config["run"]["threads"]),
            "-ngl", str(config["run"]["n_gpu_layers"]),
            "-fa", config["run"]["flash_attn"],
            "--chunks", str(chunks),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        tag = f"ppl-{Path(name).stem}"
        (raw_dir / f"{tag}.stdout").write_text(proc.stdout)
        (raw_dir / f"{tag}.stderr").write_text(proc.stderr)
        rec = dict(base_record)
        rec.update({
            "test": {"type": "ppl", "context": ppl_cfg["context"],
                     "stride": ppl_cfg["stride"], "chunks_requested": chunks,
                     "batch": config["run"]["batch"], "ubatch": config["run"]["ubatch"],
                     "flash_attn": config["run"]["flash_attn"],
                     "n_gpu_layers": config["run"]["n_gpu_layers"],
                     "threads": config["run"]["threads"]},
            "model_file": name,
            "dataset_sha256": config["dataset"]["sha256"],
            "status": "ok" if proc.returncode == 0 else "failed",
        })
        parsed = parse_ppl_output(proc.stdout + proc.stderr) if proc.returncode == 0 else None
        if parsed:
            rec["result"] = parsed
        elif proc.returncode == 0:
            rec["status"] = "failed"
            rec["error"] = "llama-perplexity output had no Final estimate line"
        else:
            rec["error"] = proc.stderr[-2000:]
        records.append(rec)
    return records
