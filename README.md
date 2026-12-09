# Same Bits, Two Stacks: A Reproducible 4-Bit LLM Inference Benchmark on ROCm and CUDA

**Project title (submission form):** Same Bits, Two Stacks: A Reproducible 4-Bit LLM Inference Benchmark on ROCm and CUDA

An MIT-licensed benchmark repository that runs one 4-bit quantized open LLM
through one unchanged harness on an AMD Instinct GPU under ROCm and on an
NVIDIA RTX 3080 under CUDA, and publishes the raw logs behind every number.

> **Status: build in progress — no results yet.**
> The harness, methodology and CUDA baseline package are built. Every results
> section below is marked **PENDING** and will be filled only from frozen,
> committed raw run records. No number in this repository is estimated,
> scaled from another platform, or borrowed from anyone else's benchmark.

## The framing (read this before any table)

The two GPUs are different classes of hardware — a consumer card and a
datacenter accelerator — so absolute throughput gaps mostly reflect the
hardware, **not** ROCm versus CUDA, and are never presented as a vendor
ranking. The like-for-like results are:

1. **Quality parity on identical bits** — whether the same 4-bit file scores
   the same perplexity on both stacks.
2. **Each stack's own 4-bit trade-off** — what 4-bit costs and gains against
   the FP16 reference, measured on that stack's own GPU.
3. **Absolute throughput**, always labelled with the GPU that produced it.

Every results row names the GPU and the stack together (e.g. "ROCm ·
MI300X"). Known cross-stack differences are listed in
[DIFFERENCES.md](DIFFERENCES.md), above the results, not in an appendix.

## Architecture

- **Model:** Qwen3-4B-Base (Apache-2.0), Hugging Face revision
  `906bfd4b4dc7f14ee4320094d8b41684abff8539`, converted once to an FP16 GGUF
  reference and quantized **once, on CPU**, to Q4_K_M (headline) and Q4_0
  (secondary) with llama.cpp. Both platforms load byte-identical files,
  verified by SHA-256 before every run. "4-bit" is reported honestly:
  Q4_K_M keeps some tensors at 6-bit, and the measured bits-per-weight of
  every file is published with its results.
- **Engine:** llama.cpp at pinned commit
  `5bc3f57a4c96b5dc1e3537404643a969db190c2e` (tag b13065), compiled twice
  from the same source: HIP backend for ROCm, CUDA backend (sm_86) for the
  RTX 3080. Two Dockerfiles share one build script and differ only in base
  image and backend flag; both base images are pinned by digest.
- **Harness:** a small Python harness (standard library where possible) reads
  one config file, `bench.toml`, whose SHA-256 is stamped on every result.
  It captures the environment (GPU, driver, toolkit, container digest,
  clocks, temperatures — allowlisted and redacted) before and after each run.
- **Throughput** comes from `llama-bench`: prefill of a 512-token prompt and
  decode of 128 tokens at context depths 0 and 2048, single sequence, all
  layers on GPU, flash attention off, 10 repetitions in each of 3 separate
  processes, reported as median with interquartile range.
- **Quality** comes from `llama-perplexity`: perplexity over the full
  WikiText-2 raw test set at a 512-token context (non-overlapping chunks,
  second half of each chunk scored), tokenized by the tokenizer embedded in
  the GGUF. Our perplexity cannot be compared with numbers from other tools
  or settings; the chunking and token handling differ.
- **Results discipline:** one folder per run with raw tool output, a
  `COMPLETE` marker written last, and machine-readable JSONL records. The
  tables in this README are regenerated from the committed raw records
  (`make report`); the report step refuses incomplete runs and refuses to
  pool rows whose config, engine, model-file or dataset hashes differ.

The methodology was sealed in writing in [METHODOLOGY.md](METHODOLOGY.md)
before any ROCm measurement existed. See that file for the dated seal note,
including the one schedule miss it prints on its face.

## Results

**PENDING — no runs have been frozen yet.**

| Stack · GPU | File | Perplexity (WikiText-2 test, ctx 512) | Prefill pp512 (tok/s) | Decode tg128 @d0 (tok/s) | Decode tg128 @d2048 (tok/s) |
|---|---|---|---|---|---|
| CUDA · RTX 3080 | F16 / Q4_K_M / Q4_0 | PENDING | PENDING | PENDING | PENDING |
| ROCm · (Instinct model recorded at run time) | F16 / Q4_K_M / Q4_0 | PENDING | PENDING | PENDING | PENDING |

When results land they will appear here only as output of `make report` over
committed raw records in `results/`, each row carrying its run ID.

## Reproduce

- **Tier A — rebuild the tables (any machine, no GPU):** `make report`
  regenerates `RESULTS.md` and `results.csv` from the committed raw records;
  CI runs the same check and fails on any diff. Proves every published number
  traces to a committed log.
- **Tier B — quick rerun (one supported NVIDIA or AMD GPU + Docker):**
  `scripts/quick.sh` runs a pre-registered subset (first 40 perplexity
  chunks — a subset that is also part of the official runs — plus a shortened
  throughput pass). Its perplexity should match ours within the pre-set
  tolerance on any GPU; its throughput will reflect your hardware.
- **Tier C — full rerun:** the complete protocol in METHODOLOGY.md, on a
  3080-class GPU for CUDA and an Instinct GPU for ROCm.

Setup: `scripts/fetch_model.sh` (pinned-revision weights),
`scripts/fetch_data.sh` (hash-verified dataset), `scripts/make_gguf.sh`
(convert + quantize once, writes checksums). The ROCm session plan, including
droplet teardown, is `scripts/droplet_runbook.md`.

## Layout

```
bench.toml            every parameter and pin; its hash is stamped on every result
METHODOLOGY.md        the sealed method (read it before citing any number)
DIFFERENCES.md        every known cross-stack difference + recorded versions
RESULTS.md            GENERATED by make report; never hand-edited
docker/               two Dockerfiles, one shared build script, digest-pinned bases
scripts/              fetch / quantize / quick-run / droplet runbook
harness/              config, preflight, env capture, bench + perplexity runners, report
schema/               the JSON Schema every result record is validated against
checksums/            SHA-256 of the base weights and dataset (GGUF hashes appended by make_gguf.sh)
results/              one folder per run: env.json, results.jsonl, raw/, COMPLETE
tests/                harness unit tests (synthetic fixtures; parser tests grow with real logs)
third_party/          license texts for the model and dataset
```

## Licenses

Code: MIT (see [LICENSE](LICENSE)) — code only. The model is Apache-2.0, the
dataset is CC BY-SA 3.0, llama.cpp is MIT; see [THIRD_PARTY.md](THIRD_PARTY.md).
The dataset and model files are **not** committed to this repository.

## Event

Built for the AMD × Lablab.ai Slingshot ROCm & GenAI Challenge, Model
Optimization track ("Quantized 4-Bit Inference on Open-Source LLMs with
ROCm"), by Berserk Collects LLC. Registration ticket TICKET-A160FD89.
