"""run_all.py — orchestrate one run: preflight -> warmup -> bench -> ppl.

Writes results/<stack>-<gpu>/<run_id>/ with env.json, results.jsonl, raw/,
and COMPLETE last (its absence marks the run incomplete; the report step
excludes incomplete runs and says so). Official runs require a clean git
tree and are refused otherwise. --quick runs the pre-registered Tier B
subset and is never official.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as cfgmod  # noqa: E402
import env_capture  # noqa: E402
import preflight  # noqa: E402
import run_bench  # noqa: E402
import run_ppl  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stack", required=True, choices=["cuda", "rocm"])
    ap.add_argument("--gpu", required=True, help="gpu label, e.g. rtx3080 / mi300x")
    ap.add_argument("--quick", action="store_true", help="Tier B subset; never official")
    args = ap.parse_args()

    config = cfgmod.load_config()
    official = not args.quick

    problems = preflight.run_preflight(config, official=official)
    if problems:
        print("PREFLIGHT FAILED:", file=sys.stderr)
        for p in problems:
            print(f"  - {p}", file=sys.stderr)
        return 1

    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_dir = cfgmod.REPO_ROOT / "results" / f"{args.stack}-{args.gpu}" / run_id
    run_dir.mkdir(parents=True, exist_ok=False)

    model_hashes = {name: cfgmod.sha256_file(cfgmod.gguf_dir() / name)
                    for name in config["model"]["files"]}
    base = {
        "schema_version": 1,
        "run_id": run_id,
        "official": official,
        "quick": args.quick,
        "harness_commit": preflight.harness_commit(),
        "config_sha256": cfgmod.config_sha256(),
        "llama_cpp_commit": config["llama_cpp"]["commit"],
        "stack": args.stack,
        "gpu_label": args.gpu,
        "model": {"hf_repo": config["model"]["hf_repo"],
                  "hf_revision": config["model"]["hf_revision"],
                  "gguf_sha256": model_hashes},
    }

    env = {"start": env_capture.capture(), "end": None}
    (run_dir / "env.json").write_text(json.dumps(env, indent=2))

    # One discarded warmup process on the headline file (protocol §5).
    bench_bin = cfgmod.find_llama_bin("llama-bench")
    warm = subprocess.run(
        [str(bench_bin), "-m", str(cfgmod.gguf_dir() / config["model"]["headline"]),
         "-p", "512", "-n", "0", "-ngl", str(config["run"]["n_gpu_layers"]),
         "-fa", config["run"]["flash_attn"], "-r", "1", "-o", "json"],
        capture_output=True, text=True)
    (run_dir / "raw").mkdir(exist_ok=True)
    (run_dir / "raw" / "warmup.stdout").write_text(warm.stdout)
    (run_dir / "raw" / "warmup.stderr").write_text(warm.stderr)

    records = []
    records += run_bench.run_bench(config, run_dir, base, quick=args.quick)
    records += run_ppl.run_ppl(config, run_dir, base, quick=args.quick)

    with open(run_dir / "results.jsonl", "w") as f:
        for rec in records:
            rec = dict(rec)
            rec["t_end_utc"] = datetime.now(timezone.utc).isoformat()
            f.write(json.dumps(rec) + "\n")

    env["end"] = env_capture.capture()
    (run_dir / "env.json").write_text(json.dumps(env, indent=2))

    complete = {
        "run_id": run_id,
        "records": len(records),
        "results_sha256": cfgmod.sha256_file(run_dir / "results.jsonl"),
        "env_sha256": cfgmod.sha256_file(run_dir / "env.json"),
    }
    (run_dir / "COMPLETE").write_text(json.dumps(complete, indent=2))
    failed = [r for r in records if r.get("status") != "ok"]
    print(f"run {run_id}: {len(records)} records, {len(failed)} failed -> {run_dir}")
    return 0 if not failed else 2


if __name__ == "__main__":
    raise SystemExit(main())
