#!/usr/bin/env bash
# Launch YURI Muse Glimmer 1.5 30B with desktop-safe VRAM auto-fit (512K floor to 1M pure VRAM).
set -euo pipefail

PORT="${1:-18080}"
STRATA_DIR="${STRATA_DIR:-./strata-glimmer15-sm86}"
MODEL_DIR="${MODEL_DIR:-./models/yuri-muse-glimmer-30b-strata}"
ART_DIR="${ART_DIR:-./artifacts}"
RUNNER="${RUNNER:-$STRATA_DIR/engine/src/glimmer15/build/glimmer_runner}"
REFUSAL_CVEC="${REFUSAL_CVEC:-$MODEL_DIR/Muse-Glimmer-1.5-30B-refusal-direction.gguf}"
PYTHON_BIN="${PYTHON_BIN:-python3}"

export CUDA_MODULE_LOADING=EAGER
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
export GLIMMER_SUFFIX="${GLIMMER_SUFFIX:-1}"
export GLIMMER_SUFFIX32="${GLIMMER_SUFFIX32:-1}"
export GLIMMER_SUFFIX_MIN="${GLIMMER_SUFFIX_MIN:-6}"
export GLIMMER_SUFFIX32_MIN_MATCH="${GLIMMER_SUFFIX32_MIN_MATCH:-10}"
export GLIMMER_QSA_SCORE_ROWS="${GLIMMER_QSA_SCORE_ROWS:-2}"
export GLIMMER_SPEC_SAMPLE="${GLIMMER_SPEC_SAMPLE:-1}"
export GLIMMER_PP_NOSPLIT="${GLIMMER_PP_NOSPLIT:-1}"
export GLIMMER_MAX_HISTORY="${GLIMMER_MAX_HISTORY:-65536}"

FREE_MIB="$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null | head -n1 | tr -d ' ' || echo 22000)"
if [ -n "${GLIMMER_CAPACITY:-}" ]; then
  CAP="$GLIMMER_CAPACITY"
elif [ "${FREE_MIB:-0}" -ge 21900 ]; then
  CAP=1048576
else
  # ~17300 MiB static (weights + compact partials/scratch + CUDA ctx + ~92 MiB Engram + guard); ~4.22 MiB per 1024 ctx tokens.
  CAP="$(python3 -c "f=int('${FREE_MIB}'); avail=max(0, f-17300); c=int((avail*1024/4.22)//65536)*65536; print(max(524288, min(1048576, c)))")"
fi
echo "[yuri-muse-glimmer] free_vram=${FREE_MIB}MiB -> capacity=${CAP}" >&2

EXTRA_CVEC=()
if [ -f "$REFUSAL_CVEC" ]; then
  EXTRA_CVEC=(--cvec "$REFUSAL_CVEC" --cvec-scale 1.0 --cvec-layers 1:51)
fi

exec "$PYTHON_BIN" "$STRATA_DIR/engine/src/glimmer15/glimmer_serve.py" \
  --model-dir "$MODEL_DIR" \
  --runner "$RUNNER" \
  --gpus 1 \
  --capacity "$CAP" \
  --qsa-dir "$ART_DIR/qsa_glimmer_13l.bin" \
  --qsa-topk 2048 \
  --qsa-pin-recent 4096 \
  --qsa-dense-thresh 16384 \
  --ds41-engram "$ART_DIR/yuri_ds41_l1_k524k_d256_q4.yeng1" \
  --ds41-engram-proj "$ART_DIR/glimmer_l1_engram_adapter.yengp1" \
  --ds41-engram-alpha "${GLIMMER_ENGRAM_ALPHA:-0.08}" \
  --reasoning-effort "${GLIMMER_REASONING_EFFORT:-high}" \
  --vision-device cpu \
  --max-tokens 131072 \
  --model-id yuri-muse-glimmer-30b \
  "${EXTRA_CVEC[@]}" \
  --steer-cvec "$ART_DIR/yuri-muse-glimmer-v2-strata.gguf" \
  --steer-scale 0.035 \
  --steer-layers 26:42 \
  --host 127.0.0.1 \
  --port "$PORT"
