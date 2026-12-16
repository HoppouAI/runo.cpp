#!/usr/bin/env bash
# linux cuda build: scripts/build-cuda.sh [build dir] [archs], cuda 12.x keeps volta (sm_70)
set -euo pipefail
cd "$(dirname "$0")/.."
BUILD="${1:-build-cuda}"
ARCHS="${2:-70-real;75-real;80-real;86-real;89-real}"
NVCC="${CUDACXX:-$(command -v nvcc || echo /usr/local/cuda/bin/nvcc)}"
cmake -S . -B "$BUILD" -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=OFF -DGGML_CUDA=ON \
    -DCMAKE_CUDA_COMPILER="$NVCC" -DCMAKE_CUDA_ARCHITECTURES="$ARCHS"
cmake --build "$BUILD" --parallel "$(nproc)" --target runo-server
echo BUILD OK
