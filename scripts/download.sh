#!/usr/bin/env bash
# Download YURI Muse Glimmer 1.5 Release 1 custom sidecars from Hugging Face
# and verify SHA256 checksums. Upstream Muse-Glimmer-1.5-30B packed-int4 base
# weights are fetched separately into $MODEL_DIR.
set -euo pipefail

HF_REPO="${HF_REPO:-nexuslink/YURI-Muse-Glimmer-1.5-30B-SM86-1M-Engram}"
OUT_DIR="${OUT_DIR:-./artifacts}"
mkdir -p "$OUT_DIR"

FILES=(
  "yuri-muse-glimmer-v2-strata.gguf"
  "qsa_glimmer_13l.bin"
  "yuri_ds41_l1_k524k_d256_q4.yeng1"
  "glimmer_l1_engram_adapter.yengp1"
  "SHA256SUMS"
)

BASE_URL="https://huggingface.co/${HF_REPO}/resolve/main"
for f in "${FILES[@]}"; do
  echo "[download] $f"
  if command -v aria2c >/dev/null 2>&1; then
    aria2c -c -x 8 -s 8 --dir "$OUT_DIR" -o "$f" "${BASE_URL}/${f}"
  else
    curl -fL --retry 3 -C - "${BASE_URL}/${f}" -o "${OUT_DIR}/${f}"
  fi
done

echo "[verify] Checking SHA256 checksums"
(cd "$OUT_DIR" && sha256sum -c --ignore-missing SHA256SUMS)
echo "[done] Artifacts ready in $OUT_DIR"
