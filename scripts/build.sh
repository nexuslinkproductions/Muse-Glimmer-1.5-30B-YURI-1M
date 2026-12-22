#!/usr/bin/env bash
# Apply the clean-room MIT engine patches to strata-glimmer15-sm86 @ 84fd125,
# build the sm_86 CUDA runner, and verify ctest passes 2/2.
set -euo pipefail

STRATA_DIR="${1:-./strata-glimmer15-sm86}"
PATCH_DIR="$(cd "$(dirname "$0")/../patches" && pwd)"

if [ ! -d "$STRATA_DIR/.git" ]; then
  echo "Usage: $0 /path/to/strata-glimmer15-sm86 (checked out at commit 84fd125)" >&2
  exit 1
fi

git -C "$STRATA_DIR" checkout 84fd125
git -C "$STRATA_DIR" apply "$PATCH_DIR/yuri-glimmer15-sm86.patch"
cp "$PATCH_DIR/qsa_sm86.cuh" "$STRATA_DIR/engine/src/glimmer15/glimmer/kernels/"
cp "$PATCH_DIR/qsa_sm86.cu"  "$STRATA_DIR/engine/src/glimmer15/glimmer/kernels/"
mkdir -p "$STRATA_DIR/../common"
cp "$PATCH_DIR/yeng1_sidecar.hpp" "$STRATA_DIR/../common/yeng1_sidecar.hpp"

cmake -S "$STRATA_DIR/engine/src/glimmer15" \
      -B "$STRATA_DIR/engine/src/glimmer15/build" \
      -DCMAKE_BUILD_TYPE=Release
cmake --build "$STRATA_DIR/engine/src/glimmer15/build" --target runner test_requests -j"$(nproc)"
ctest --test-dir "$STRATA_DIR/engine/src/glimmer15/build" --output-on-failure
echo "[done] Built $STRATA_DIR/engine/src/glimmer15/build/glimmer_runner"
