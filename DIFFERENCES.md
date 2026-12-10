# DIFFERENCES: what is NOT identical between the two stacks

Same source does not mean the same instructions run. Every known cross-stack
difference is listed here, and a summary of this table belongs above the
results in the README, not in an appendix. Version cells are filled from
each run's `env.json` when results exist; the structure is fixed in advance.

| Layer | CUDA side | ROCm side | Consequence for the write-up |
|---|---|---|---|
| Hardware | RTX 3080 12 GB, consumer card | Instinct-class datacenter GPU (exact model recorded per run) | Absolute tokens/sec mostly reflect hardware. Never a stack verdict. |
| Compiler and runtime | nvcc + CUDA runtime (version in env.json) | hipcc (clang) + HIP runtime (version in env.json) | Recorded in every result. |
| Math library (prompt processing) | cuBLAS | rocBLAS / hipBLASLt | Prefill speed partly measures each vendor's math library. |
| Code actually executed | 32-thread warps, NVIDIA-specific branches | 64-thread wavefronts, CDNA-specific matrix/attention branches | Same source, different instructions. |
| Floating-point rounding | Same on both | Same on both | Perplexity may differ in the last digits. Judged against the pre-set 0.1% relative tolerance (METHODOLOGY.md §6); beyond it is a published finding. |
| Host, OS, driver, container | Local workstation (OS recorded per run; if Windows, the CUDA side runs in a Linux container/WSL2 and says which) | Cloud VM, provider-chosen driver | Recorded per run; sessions with differing environments are never pooled. |
| Power and clock management | Consumer boost behaviour | Datacenter power management | Recorded, but **energy efficiency is never compared**: the two vendors' power readings do not mean the same thing. |

## What IS identical

- The model files, byte for byte (SHA-256 verified before every run).
- The llama.cpp source commit, the harness, `bench.toml`, and every setting
  in METHODOLOGY.md §4.
- The tokenizer (embedded in the GGUF) and the dataset bytes (hash-verified).
- The measurement tools and their versions on both sides.
