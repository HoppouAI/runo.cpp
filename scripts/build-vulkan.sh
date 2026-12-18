#!/usr/bin/env bash
# linux vulkan build: scripts/build-vulkan.sh [build dir], needs vulkan headers and glslc (the lunarg sdk has both)
set -euo pipefail
cd "$(dirname "$0")/.."
BUILD="${1:-build-vulkan}"
# static libstdc++ and no openmp so the binary only needs glibc and the vulkan loader
cmake -S . -B "$BUILD" -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=OFF -DGGML_OPENMP=OFF -DGGML_VULKAN=ON \
    -DGGML_AVX=ON -DGGML_AVX2=ON -DGGML_FMA=ON -DGGML_F16C=ON \
    -DCMAKE_EXE_LINKER_FLAGS="-static-libstdc++ -static-libgcc"
cmake --build "$BUILD" --parallel "$(nproc)" --target runo-server
echo BUILD OK
