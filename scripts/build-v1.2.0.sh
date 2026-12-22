#!/usr/bin/env bash
set -euo pipefail

# Build Muse-Glimmer-1.5-30B-YURI-1M v1.2.0 engine (Strata bf17265 + native GSQ-RCO GGUF + KVQSA v2 1M + Lossless DFlash-2 + WMMA Engram)
# Usage: ./scripts/build-v1.2.0.sh [/path/to/Strata-checkout]

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
TARGET="${1:-$ROOT/Strata-yuri-v1.2.0}"

if [ ! -d "$TARGET/.git" ]; then
  git clone --branch muse-glimmer15-sm86 https://github.com/alesha-pro/Strata.git "$TARGET"
fi

git -C "$TARGET" checkout -B yuri-v1.2.0 bf172658fe448c9697a03ee63ec41270eeee2924
git -C "$TARGET" apply "$ROOT/patches/yuri-glimmer15-sm86-v1.2.0.patch"
cp "$ROOT/patches/qsa_sm86.cuh" "$ROOT/patches/qsa_sm86.cu" "$TARGET/engine/src/glimmer15/glimmer/kernels/"
cp "$ROOT/patches/yeng1_sidecar.hpp" "$TARGET/engine/src/glimmer15/glimmer/weights/"

SRC="$TARGET/engine/src/glimmer15"
cmake -S "$SRC" -B "$SRC/build" \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=86 \
  -DGLIMMER_GGUF=ON
cmake --build "$SRC/build" -j"$(nproc)"
ctest --test-dir "$SRC/build" --output-on-failure

echo "Built v1.2.0 runner: $SRC/build/glimmer_runner"
