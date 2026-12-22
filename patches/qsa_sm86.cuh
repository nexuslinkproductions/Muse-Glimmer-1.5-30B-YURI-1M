#pragma once
#include "attn_prep.cuh"
#include <cstdint>

namespace glimmer::target {

constexpr int QSA_NL = 13;    // global NoPE layers: 3, 7, 11, ..., 51 (gl = layer / 4)
constexpr int QSA_H = 6656;
constexpr int QSA_QH = 4;
constexpr int QSA_D = 128;
constexpr int QSA_R = 4;      // 4-token block pooling ratio

struct QsaLayerWeights {
    const int8_t *wq = nullptr;  // [512, 6656] row-major INT8
    const float *sq = nullptr;   // [512] FP32 per-row scale
    const int8_t *wk = nullptr;  // [128, 6656] row-major INT8
    const float *sk = nullptr;   // [128] FP32 per-row scale
    const float *qn = nullptr;   // [128] FP32 unshifted RMSNorm weight
    const float *kn = nullptr;   // [128] FP32 unshifted RMSNorm weight
};

struct QsaConfig {
    bool enabled = false;
    int top_k = 2048;            // multiple of 4 (e.g. 2048 -> 512 selected blocks)
    int pin_recent = 4096;       // multiple of 4 (e.g. 4096 -> 1024 pinned blocks; hits fused_gate<=32 splits)
    int dense_thresh = 16384;    // exact dense attention when bucket <= dense_thresh
    int score_rows = 2;          // anchor rows per 16-row slab (2 default, 16 exact full slab)
    QsaLayerWeights layers[QSA_NL];
};

// Zero kv_idx allocation (saves 3,328 MiB at 1M!). Only committed 4-token pooled blocks
// in KV32 (260 MiB at 1M) + 6.5 KiB open_sum + shadow_k staging for rollback-safe commit().
struct QsaState {
    KV32 *kv_blk[QSA_NL] = {};   // each [max_blocks, 4] KV32 (80 B/block)
    float *open_sum = nullptr;   // [QSA_NL * QSA_D] committed partial sum of open 4-tok block
    half *shadow_k = nullptr;    // [QSA_NL * max_batch * QSA_D] shadow raw indexer keys
    float *q_buf = nullptr;      // [max_batch * QSA_QH * QSA_D] normed indexer queries
    float *score_buf = nullptr;  // [max_blocks] reusable per-slab score scratch (1 MiB at 1M)
    int *blk_ids = nullptr;      // [max_slabs * blk_stride] selected + pinned block IDs
    int *blk_cnt = nullptr;      // [max_slabs] active block count, or -1 for dense fallback
    int max_blocks = 0;
    int max_batch = 0;
    int max_slabs = 0;
    int blk_stride = 0;
};

void qsa_project_k(const QsaLayerWeights &w, const QsaState &st, int gl, int m,
                   const B *x, const Quant &z, cudaStream_t stream);

void qsa_select(const QsaConfig &cfg, const QsaState &st, int gl, int m, int bucket,
                const int *pos, const B *x, const Quant &z, cudaStream_t stream);

// Flush finalized 4-token blocks from shadow_k into kv_blk ONLY on commit (never rollback).
// Must be called BEFORE finish(w.state, ...) updates *pos.
void qsa_commit_flush(const QsaConfig &cfg, const QsaState &st, int m_max,
                      const int *old_pos, int k_host, const int *device_k,
                      cudaStream_t stream);

inline int splits_sparse(int max_virt_tok, int chunk) {
    return (max_virt_tok + chunk - 1) / chunk;
}

}  // namespace glimmer::target
