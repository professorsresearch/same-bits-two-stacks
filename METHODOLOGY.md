# METHODOLOGY: Same Bits, Two Stacks

**Sealed in writing: 2026-12-08, before any ROCm measurement existed.**

> **Dated seal note (printed, not hidden).** The build plan proposed tagging
> this methodology in git on **Dec 7, 2026**, before any ROCm data existed.
> That date was **missed**: no tag was made on Dec 7. The method below is
> instead sealed on **Dec 12, 2026** as part of the evidence freeze, still
> **before any ROCm run exists**, and this document was written on Dec 8, 2026 and first published
> in this repository on Dec 9, 2026. A late-but-pre-data seal, honestly labelled, is the record; no
> backdated claim is made. Any change to this document after the seal is a
> dated amendment with its own hash, and the submission summary says so.

This document is the method. `bench.toml` is its machine-readable twin; the
SHA-256 of `bench.toml` is stamped on every result record, and the two must
never disagree.

## 1. What is being measured, and what is not

The subject is one open model, quantized once to 4-bit GGUF files, run
through one unchanged harness on two stacks. The comparisons that mean
something:

1. The same file's perplexity on both stacks (quality parity on identical bits).
2. Within each stack: 4-bit vs the FP16 reference (quality cost, speed gain).
3. Absolute throughput, always labelled with its GPU.

The two GPUs are a consumer RTX 3080 and an Instinct-class datacenter GPU.
Absolute speed differences mostly measure hardware. **No stack verdict is
drawn from them, ever.**

## 2. Model and files

- Model: **Qwen3-4B-Base** (`Qwen/Qwen3-4B-Base`), Apache-2.0, pinned to
  Hugging Face revision `906bfd4b4dc7f14ee4320094d8b41684abff8539`. No access
  approval is needed to download it.
- The publisher's BF16 weights are converted to an **F16 GGUF** reference with
  llama.cpp's own converter at the pinned commit. The BF16→F16 cast is
  disclosed here: the reference is F16, not BF16.
- From that one F16 file, on CPU, exactly two quantized files are made:
  **Q4_K_M** (headline) and **Q4_0** (secondary). Quantization happens
  **once**. The same files, verified by SHA-256 before every run, are loaded
  on both stacks. No file is ever re-quantized on a run machine.
- **No importance matrix (imatrix)** in the core runs: building one needs a
  GPU calibration pass that would differ by stack and risks contaminating
  the calibration set with test text.
- "4-bit" is disclosed precisely: Q4_K_M keeps some tensors at 6-bit and both
  formats store per-block scales. The measured bits-per-weight (file size ×
  8 ÷ parameter count) is reported for every file.
- Fallback model, pre-registered: **Qwen2.5-1.5B** (Apache-2.0), switched to
  only on the triggers in the build scope (license failure; F16 reference
  cannot run fully on the 3080 at the frozen settings; 4-bit output broken on
  CUDA; Qwen3 files crash or NaN under HIP while the fallback runs clean).
  A switch applies to **both** stacks. **No model switch after Dec 12.**

## 3. Engine

- llama.cpp at pinned commit `5bc3f57a4c96b5dc1e3537404643a969db190c2e`
  (tag b13065), built Release, twice from the same source: CUDA backend
  (sm_86) and HIP backend (target gfx942 unless the run machine's `rocminfo`
  says otherwise: the pre-run check aborts on a target mismatch).
- Two Dockerfiles share one build script and differ only in base image and
  backend flag. Base images are pinned by digest, never by tag alone.
- The tokenizer is the one stored inside each GGUF file, the same on both
  stacks by construction.

## 4. Settings fixed on both stacks

Every setting is set explicitly; none is left to a default.

| Setting | Value |
|---|---|
| GPU offload | All layers (`-ngl 99`); the run aborts unless the log confirms full offload |
| Devices | Exactly one GPU visible; split mode `none` |
| Flash attention | **Off** in core runs. "On" is a Tier 2 row, run on both stacks, never mixed with off |
| KV cache | f16 / f16 |
| Batch / micro-batch | 2048 / 512 |
| CPU threads | 8 (fixed; recorded per run) |
| Sampling | None in measured paths. Demo text: greedy, seed from `bench.toml` |
| Official runs | Refused unless the git working tree is clean |

**Environment capture:** only allowlisted variables (`GGML_*`, `CUDA_*`,
`HIP_*`, `HSA_*`, `ROC*`, `HIPBLASLT_*`) are recorded; anything matching
TOKEN, KEY or SECRET is redacted, as are hostnames, IPs and home paths. A run
aborts if a behaviour-changing override is set (e.g.
`HSA_OVERRIDE_GFX_VERSION`, `CUDA_LAUNCH_BLOCKING`).

## 5. Throughput protocol

Two metrics, never blended:

- **Prefill `pp512`:** prompt tokens/sec for a 512-token prompt, one
  sequence, empty context.
- **Decode `tg128`:** tokens generated/sec for 128 new tokens, one sequence,
  at context depth **0** and at depth **2048** (via llama-bench's
  `--n-depth`; verified present at the pinned commit).

Method: llama-bench's synthetic tokens (speed does not depend on the text, so
there are no prompts to cherry-pick); model loading and tokenization are
excluded by the tool; the tool's built-in warmup stays on, plus one discarded
warmup run at each session start. **Repetitions: 10 per process, 3 separate
processes per model file, 30 samples per cell.** Between processes: at least
60 s, or until the GPU is within 3 °C of its session-start temperature,
5-minute maximum. Model-file order rotates between rounds so no file always
runs on a hot GPU. Reported: **median** of all 30 samples, IQR, min–max, n;
mean and standard deviation are kept in the JSON. A cell whose coefficient of
variation exceeds **5%** is flagged in the table, never quietly kept.

## 6. Perplexity protocol

- Data: WikiText-2 raw v1 **test** split, `wiki.test.raw`, SHA-256
  `7952b062817620ac99b47296dc945942b55068d0e85baf1f95f300c7ad1480ef`
  (provenance in `bench.toml`; the dataset is never committed, CC BY-SA).
  The hash is verified before every run.
- Tokenization by llama.cpp using the GGUF-embedded tokenizer. The harness
  records token count and chunk count; rows whose counts differ across
  stacks are refused comparison.
- Method: 512-token context window, non-overlapping 512-token chunks
  (stride 512), only the second half of each chunk scored, llama.cpp's own
  convention. Official numbers use **every chunk** of the test set.
- Reported: perplexity ± the tool's estimate, token count, chunk count;
  ΔPPL within each stack (Q4 − F16, same GPU); ΔPPL across stacks (same file).
- **Expectation set in advance:** identical files should score the same
  perplexity on both stacks apart from floating-point rounding. Tolerance:
  **0.1% relative** (proposed in the 2026-12-02 scope; owner confirmation
  outstanding at seal time; see the note in `bench.toml`). Anything beyond
  tolerance is investigated and **published as a finding**, not hidden.
- These numbers are **not comparable** with perplexity published from other
  tools (different chunking, stride and start-of-text handling).

## 7. Determinism checks

- Quantize twice on the build machine and confirm identical hashes before
  the files are first used (result recorded in `checksums/`).
- Run the F16 perplexity twice on the first stack; same-stack variation, if
  any, bounds what cross-stack comparison can claim.

## 8. Results format and the report's refusal rules

One folder per run: `results/<stack>-<gpu>/<run_id>/` containing `env.json`
(start and end snapshots), `results.jsonl` (one record per measurement, per
`schema/results.schema.json`), `raw/` (unmodified tool stdout/stderr plus
llama-bench JSON), and `COMPLETE`, written **last**, holding the expected
record count and file hashes. A missing `COMPLETE` means an incomplete run.

The report step (`make report`):

- validates every record against the schema;
- excludes incomplete, smoke and debug runs, listing each with its reason;
- **refuses** to table rows whose config hash, llama.cpp commit, model-file
  hash or dataset hash differ, and never pools sessions with differing
  environments;
- emits `RESULTS.md` and `results.csv`. CI regenerates both from the
  committed raw records and fails on any diff.

## 9. Kill rule and gates

- **Kill rule:** if there is no valid core ROCm run by **Dec 12, 2026 end of
  day EST**, we ship a **CUDA-only methodology package** and says so
  on its face. ROCm numbers are never estimated, scaled from CUDA, or
  borrowed.
- Partial ROCm results (e.g. Q4_K_M only) ship **marked partial**, with no
  extrapolation. No ROCm runs after **Dec 13, 12:00 EST**.
- Droplet discipline: a powered-off instance still bills; only destroying it
  stops the meter. Every session ends with results copied off and the
  droplet **destroyed**, with start/stop times logged.

## 10. Tier 2 (only if time allows; cut from the top)

KL-divergence Q4 vs F16 · PyTorch cross-check · parallel-sequence throughput
(1/4/16) · flash-attention-on rows · perplexity at a 2048-token window ·
`pp2048`. **Never cut:** the F16 reference, Q4_K_M, `pp512`, `tg128@d0`,
512-context perplexity, environment capture, the report checks.

## 11. What would make us change this document

A change after the seal bumps the methodology version, is committed as a
dated amendment stating what changed and why, and, if it affects measured
settings, both stacks are re-run, or the deviation is listed in the
submission summary. Silent edits are the one failure this document exists to
prevent.
