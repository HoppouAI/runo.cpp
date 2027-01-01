#!/usr/bin/env bash
# linux cuda release: scripts/package-cuda.sh [build dir] [archs], needs patchelf, packs the cuda libs next to the server
set -euo pipefail
cd "$(dirname "$0")/.."
BUILD="${1:-build-cuda-release}"
ARCHS="${2:-70-real;86-real}"
CUDA="${CUDA_HOME:-/usr/local/cuda}"
cmake -S . -B "$BUILD" -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=OFF -DGGML_OPENMP=OFF -DGGML_CUDA=ON \
    -DGGML_AVX=ON -DGGML_AVX2=ON -DGGML_FMA=ON -DGGML_F16C=ON \
    -DCMAKE_CUDA_COMPILER="$CUDA/bin/nvcc" -DCMAKE_CUDA_ARCHITECTURES="$ARCHS" \
    -DCMAKE_EXE_LINKER_FLAGS="-static-libstdc++ -static-libgcc"
cmake --build "$BUILD" --parallel "${JOBS:-$(nproc)}" --target runo-server
PKG="$BUILD/package"
rm -rf "$PKG" && mkdir -p "$PKG"
cp -r "$BUILD/bin/runo-server" LICENSE NOTICE licenses "$PKG/"
cp "$CUDA/EULA.txt" "$PKG/licenses/NVIDIA-CUDA.EULA.txt"
for lib in libcudart.so.12 libcublas.so.12 libcublasLt.so.12; do cp -L "$CUDA/targets/x86_64-linux/lib/$lib" "$PKG/"; done
patchelf --set-rpath '$ORIGIN' "$PKG/runo-server"
VERSION="$("$CUDA/bin/nvcc" --version | sed -n 's/.*release \([0-9]*\.[0-9]*\).*/\1/p')"
[ -n "$VERSION" ] || { echo "no cuda version from nvcc"; exit 1; }
echo "$VERSION" > "$PKG/cuda-version.txt"
tar -C "$PKG" -czf "$BUILD/runo-server-linux-cuda.tar.gz" .
# the same without the cuda libs, for people who have them from an earlier release
tar -C "$PKG" --exclude='libcu*.so*' -czf "$BUILD/runo-server-linux-cuda-update-$VERSION.tar.gz" .
echo "PACKAGE OK $BUILD/runo-server-linux-cuda.tar.gz"
