#!/usr/bin/env bash
set -euo pipefail

# Turnkey v1.2.0 GGUF 1M Pure-VRAM Server (ZERO --cvec flags, ZERO packed-int4 download!)
# IQ2_XS + DFlash-2 + KVQSA v2 = 14.34 GiB at full 1,048,576 context (fits 16 GB GPUs!)
# IQ3_XXS + DFlash-2 + KVQSA v2 + WMMA Engram = 15.96 GiB at full 1,048,576 context (24 GB GPUs)

PORT="${1:-18080}"
STRATA_DIR="${STRATA_DIR:?Set STRATA_DIR to your built Strata-yuri-v1.2.0/engine/src/glimmer15 path}"
TOKENIZER_DIR="${TOKENIZER_DIR:?Set TOKENIZER_DIR to directory containing packed-int4/tokenizer.json}"
GGUF_PATH="${GGUF_PATH:?Set GGUF_PATH to Muse-Glimmer-1.5-30B-YURI-1M-IQ3_XXS.gguf (or IQ2_XS.gguf)}"
DRAFT_GGUF="${DRAFT_GGUF:?Set DRAFT_GGUF to dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf}"
QSA_DIR="${QSA_DIR:?Set QSA_DIR to directory containing qsa_glimmer_13l.bin}"
CAPACITY="${GLIMMER_CAPACITY:-1048576}"

EXTRA=()
if [ -n "${ENGRAM_TABLE:-}" ] && [ -n "${ENGRAM_ADAPTER:-}" ]; then
  EXTRA+=(--ds41-engram "$ENGRAM_TABLE" --ds41-engram-proj "$ENGRAM_ADAPTER" --ds41-engram-alpha "${GLIMMER_ENGRAM_ALPHA:-0.08}")
fi

exec python3 "$STRATA_DIR/glimmer_serve.py" serve \
  --runner "$STRATA_DIR/build/glimmer_runner" \
  --model-dir "$TOKENIZER_DIR" \
  --gguf "$GGUF_PATH" \
  --draft-gguf "$DRAFT_GGUF" \
  --capacity "$CAPACITY" \
  --qsa-dir "$QSA_DIR" \
  --vision-device cpu \
  --max-tokens 131072 \
  --reasoning-effort high \
  --host 127.0.0.1 --port "$PORT" \
  "${EXTRA[@]}"
