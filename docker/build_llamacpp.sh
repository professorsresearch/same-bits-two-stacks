#!/usr/bin/env bash
# Shared llama.cpp build for both stacks. The ONLY differences between the
# CUDA and ROCm images are the base image and BACKEND (passed as env/arg).
# Usage: build_llamacpp.sh <cuda|hip>
set -euo pipefail

BACKEND="${1:?usage: build_llamacpp.sh <cuda|hip>}"
LLAMA_COMMIT="5bc3f57a4c96b5dc1e3537404643a969db190c2e"  # b13065; keep in sync with bench.toml
SRC=/opt/llama.cpp

if [ ! -d "$SRC/.git" ]; then
  git clone --filter=blob:none https://github.com/ggml-org/llama.cpp "$SRC"
fi
cd "$SRC"
git fetch --depth 1 origin "$LLAMA_COMMIT" || true
git checkout "$LLAMA_COMMIT"

case "$BACKEND" in
  cuda)
    CUDA_ARCH="${CUDA_ARCH:-86}"
    cmake -B build -DCMAKE_BUILD_TYPE=Release \
      -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES="$CUDA_ARCH" -DLLAMA_CURL=OFF
    ;;
  hip)
    GPU_TARGETS="${GPU_TARGETS:-gfx942}"
    export ROCM_PATH="${ROCM_PATH:-/opt/rocm}"
    export PATH="$ROCM_PATH/bin:$PATH"
    cmake -B build -DCMAKE_BUILD_TYPE=Release \
      -DGGML_HIP=ON -DGPU_TARGETS="$GPU_TARGETS" -DLLAMA_CURL=OFF
    ;;
  *) echo "unknown backend: $BACKEND" >&2; exit 2 ;;
esac

cmake --build build --target llama-bench llama-perplexity llama-quantize -j "$(nproc)"
echo "built llama.cpp $LLAMA_COMMIT ($BACKEND) -> $SRC/build/bin"
