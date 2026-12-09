# Droplet runbook — ROCm sessions on AMD Developer Cloud

Copy-paste session plan. Budget discipline comes from the house's AMD deep
dive: budget the $100 credit at ~$2.59/hr (≈38 h) until the live console
proves otherwise; a **powered-off instance still bills — only destroying it
stops the meter**; pull all results off the box before the clock ends.

Hard caps (METHODOLOGY.md §9): ≤25 droplet hours total for the challenge;
stop spending at 12 hours without a valid core ROCm result; last planned
session ends **Dec 12 EOD EST**; emergency reruns only until **Dec 13 12:00
EST**; after that, no ROCm runs.

## Session checklist

1. **Log the start time** (EST + UTC) in the session log the moment the
   droplet is created.
2. **Capture the environment first:** exact GPU model, `rocminfo` chip
   target (must match the image's GPU_TARGETS — gfx942 for MI300X class;
   abort and rebuild the image with the right target if not), host driver
   version, ROCm version. Record all of it; it lands in `env.json`.
3. **Build or pull the image** (`docker/Dockerfile.rocm`, digest-pinned).
   If the host driver is incompatible with the image's ROCm, swap to a
   compatible `rocm/pytorch` digest and note the change as a dated
   methodology amendment. Cap debugging at 1 hour per session.
4. **Copy the GGUF files in** (from the build machine, byte-identical) and
   run preflight: SHA-256 of every GGUF must match `checksums/gguf.sha256`;
   dataset hash must match `bench.toml`. Any mismatch = stop.
5. **Smoke test:** `scripts/quick.sh rocm <gpu-label>` — check the quick
   perplexity subset against the CUDA quick subset (same chunks). A gap
   beyond the 0.1% relative tolerance is a finding: investigate (flash
   attention state, environment, rerun) and publish, never hide.
6. **Full core runs:** `python3 harness/run_all.py --stack rocm --gpu <gpu-label>`
   with a clean git tree. Rotate file order per the protocol; respect the
   cooldown rule.
7. **Copy everything off** (results folder, raw logs, session log) to the
   build machine and verify hashes after transfer.
8. **DESTROY the droplet** (do not just power it off). Log the destroy time.
9. Commit the results to the repo from the build machine; run `make report`.

## If it breaks

- HIP build/runtime failure at the pinned commit: document it with logs in
  `results/rocm-failed/` — a reproducible "here is what broke at commit X"
  is a legitimate outcome, written factually.
- Qwen3-specific NaN/garbage under HIP while the fallback runs clean:
  the pre-registered fallback (Qwen2.5-1.5B) becomes the headline model on
  **both** stacks (METHODOLOGY.md §2). No model switch after Dec 12.
- No valid core ROCm run by Dec 12 EOD EST: the kill rule fires — ship the
  CUDA-only methodology package and say so on its face.
