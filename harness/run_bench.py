"""run_bench.py — throughput via llama-bench, same protocol on both stacks.

MEASUREMENT PROTOCOL (from METHODOLOGY.md §§4-5 — identical on CUDA and ROCm):
  * Same GGUF files everywhere (SHA-256 verified in preflight). llama-bench
    uses synthetic tokens, so speed does not depend on prompt text: there are
    no prompts to cherry-pick and no per-stack prompt differences to hide.
  * Generation settings are explicit, never defaults: all layers on GPU
    (-ngl 99), split mode none (one GPU), flash attention OFF, KV cache
    f16/f16, batch 2048 / micro-batch 512, 8 CPU threads, no sampling in any
    measured path.
  * Timing is llama-bench's own: model load and tokenization excluded; the
    tool's built-in warmup stays on, plus one discarded warmup process per
    session (run_all does it). Tests: pp512 (prefill, 512-token prompt),
    tg128 at context depth 0 and at depth 2048 (decode, 128 tokens).
  * Repetitions: 10 per process x 3 separate processes = 30 samples/cell.
    Between processes, cool down >=60 s or until the GPU is within 3 C of
    its session-start temperature (5 min cap). Model-file order rotates each
    round so no file always runs on a hot GPU.
  * Reported statistic: median of all 30 samples + IQR, min-max, n; mean and
    stddev are kept in the JSON. Cells with CV > 5% are flagged, not hidden.
"""
from __future__ import annotations

import json
import statistics
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as cfgmod  # noqa: E402
import env_capture  # noqa: E402


def _bench_cmd(binary: Path, gguf: Path, config: dict, test: dict) -> list[str]:
    run = config["run"]
    return [
        str(binary), "-m", str(gguf),
        "-p", str(test["prompt"]), "-n", str(test["gen"]), "-d", str(test["depth"]),
        "-b", str(run["batch"]), "-ub", str(run["ubatch"]),
        "-ctk", run["cache_type_k"], "-ctv", run["cache_type_v"],
        "-t", str(run["threads"]), "-ngl", str(run["n_gpu_layers"]),
        "-sm", run["split_mode"], "-fa", run["flash_attn"],
        "-r", str(config["throughput"]["repetitions"]),
        "-o", "json",
    ]


def _cooldown(config: dict, session_temp: float | None) -> None:
    tp = config["throughput"]
    deadline = time.time() + tp["cooldown_max_s"]
    floor = time.time() + tp["cooldown_s"]
    while time.time() < deadline:
        if time.time() >= floor:
            now = env_capture.gpu_snapshot().get("temp_c")
            if session_temp is None or now is None or abs(now - session_temp) <= tp["cooldown_temp_delta_c"]:
                return
        time.sleep(5)


def summarize(samples: list[float]) -> dict:
    samples = sorted(samples)
    n = len(samples)
    q = statistics.quantiles(samples, n=4, method="inclusive") if n >= 4 else [samples[0], samples[-1]]
    mean = statistics.fmean(samples)
    std = statistics.stdev(samples) if n > 1 else 0.0
    return {
        "samples_ts": samples, "n": n,
        "median_ts": statistics.median(samples),
        "iqr_ts": [q[0], q[2]] if len(q) >= 3 else [samples[0], samples[-1]],
        "min_ts": samples[0], "max_ts": samples[-1],
        "mean_ts": mean, "stddev_ts": std,
        "cv": (std / mean) if mean else 0.0,
    }


def run_bench(config: dict, run_dir: Path, base_record: dict,
              quick: bool = False) -> list[dict]:
    """Run all throughput cells; return result records (also raw logs on disk)."""
    binary = cfgmod.find_llama_bin("llama-bench")
    tp = config["throughput"]
    processes = 1 if quick else tp["processes"]
    files = list(config["model"]["files"])
    raw_dir = run_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    session_temp = env_capture.gpu_snapshot().get("temp_c")
    records: list[dict] = []

    for rnd in range(processes):
        order = files[rnd % len(files):] + files[:rnd % len(files)]  # rotate
        for name in order:
            gguf = cfgmod.gguf_dir() / name
            for test in tp["tests"]:
                cmd = _bench_cmd(binary, gguf, config, test)
                tag = f"bench-r{rnd}-{Path(name).stem}-{test['kind']}{test['prompt'] or test['gen']}d{test['depth']}"
                proc = subprocess.run(cmd, capture_output=True, text=True)
                (raw_dir / f"{tag}.stdout").write_text(proc.stdout)
                (raw_dir / f"{tag}.stderr").write_text(proc.stderr)
                rec = dict(base_record)
                rec.update({
                    "test": {"type": test["kind"], "prompt": test["prompt"],
                             "gen": test["gen"], "depth": test["depth"],
                             "batch": config["run"]["batch"], "ubatch": config["run"]["ubatch"],
                             "flash_attn": config["run"]["flash_attn"],
                             "n_gpu_layers": config["run"]["n_gpu_layers"],
                             "threads": config["run"]["threads"]},
                    "model_file": name,
                    "status": "ok" if proc.returncode == 0 else "failed",
                })
                if proc.returncode == 0:
                    try:
                        rows = json.loads(proc.stdout)
                        row = rows[0] if isinstance(rows, list) else rows
                        samples = row.get("samples_ts") or [row["avg_ts"]]
                        rec["result"] = summarize([float(s) for s in samples])
                        rec["llama_bench_row"] = {k: row.get(k) for k in
                                                  ("build_commit", "model_type", "model_size",
                                                   "model_n_params", "gpu_info", "backends")}
                    except Exception as exc:  # parse failure is a failed record, never silent
                        rec["status"] = "failed"
                        rec["error"] = f"llama-bench JSON parse: {exc}"
                else:
                    rec["error"] = proc.stderr[-2000:]
                records.append(rec)
        if rnd < processes - 1:
            _cooldown(config, session_temp)
    return records
