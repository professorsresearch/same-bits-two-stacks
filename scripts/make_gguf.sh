#!/usr/bin/env bash
# Quantize ONCE, on CPU: BF16 weights -> F16 GGUF reference -> Q4_K_M + Q4_0.
# Run this on one build machine only. The outputs are copied (never re-made)
# to every run machine, and their SHA-256 is verified before every run.
#
# Needs: a llama.cpp checkout at the pinned commit with llama-quantize built,
# and a Python env with torch/numpy/safetensors for convert_hf_to_gguf.py
# (the script uses $CONVERT_PYTHON if set, else python3).
set -euo pipefail
cd "$(dirname "$0")/.."

LLAMA_DIR="${LLAMA_DIR:-llama.cpp}"
PY="${CONVERT_PYTHON:-python3}"
SRC="models/qwen3-4b-base"
OUT="models/gguf"
mkdir -p "$OUT"

[ -d "$SRC" ] || { echo "weights missing — run scripts/fetch_model.sh first" >&2; exit 1; }
[ -x "$LLAMA_DIR/build/bin/llama-quantize" ] || { echo "llama-quantize not built in $LLAMA_DIR/build/bin" >&2; exit 1; }

# 1) Convert once: BF16 -> F16 GGUF (the BF16->F16 cast is disclosed in METHODOLOGY.md §2).
if [ ! -f "$OUT/qwen3-4b-base-f16.gguf" ]; then
  "$PY" "$LLAMA_DIR/convert_hf_to_gguf.py" "$SRC" \
    --outfile "$OUT/qwen3-4b-base-f16.gguf" --outtype f16
fi

# 2) Quantize once, on CPU (default device for llama-quantize is CPU).
for spec in "Q4_K_M qwen3-4b-base-q4_k_m.gguf" "Q4_0 qwen3-4b-base-q4_0.gguf"; do
  set -- $spec
  if [ ! -f "$OUT/$2" ]; then
    "$LLAMA_DIR/build/bin/llama-quantize" "$OUT/qwen3-4b-base-f16.gguf" "$OUT/$2" "$1"
  fi
done

# 3) Record the hashes. These lines are what preflight verifies on every machine.
(cd "$OUT" && sha256sum *.gguf > ../../checksums/gguf.sha256)
cat checksums/gguf.sha256
echo "GGUF set complete. Copy models/gguf/ and checksums/gguf.sha256 to run machines byte-identically."
