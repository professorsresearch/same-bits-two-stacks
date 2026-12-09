#!/usr/bin/env bash
# Download the pinned base weights. No Hugging Face account or token needed:
# Qwen3-4B-Base is public under Apache-2.0. Lands in models/qwen3-4b-base/
# (gitignored). Verifies every shard against the hub's published SHA-256.
set -euo pipefail
cd "$(dirname "$0")/.."

REV="906bfd4b4dc7f14ee4320094d8b41684abff8539"   # keep in sync with bench.toml
BASE="https://huggingface.co/Qwen/Qwen3-4B-Base/resolve/$REV"
OUT="models/qwen3-4b-base"
mkdir -p "$OUT"

FILES="model-00001-of-00003.safetensors model-00002-of-00003.safetensors model-00003-of-00003.safetensors model.safetensors.index.json config.json generation_config.json tokenizer.json tokenizer_config.json vocab.json merges.txt LICENSE README.md"
for f in $FILES; do
  echo "== $f"
  curl -L -C - --retry 5 --retry-delay 10 -o "$OUT/$f" "$BASE/$f"
done

# LFS SHA-256 values published by the hub for this revision (tree API, 2026-12-08).
cat > "$OUT/expected.sha256" <<'EOF'
4c807e2503d68ae373d508689d00a41f4b33f33c2536da97ab81a20caddc1241  model-00001-of-00003.safetensors
f4707585548b2fc75a6b1d732e8465c62040a8699903c32850781beeb9b27826  model-00002-of-00003.safetensors
c7b1aa8fb672de2e00423c99876926022e50b18d4f0d140670788510a27f9965  model-00003-of-00003.safetensors
EOF
(cd "$OUT" && sha256sum -c expected.sha256)
echo "weights OK: Qwen/Qwen3-4B-Base @ $REV"
