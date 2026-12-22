#include "qsa_sm86.cuh"
#include <math_constants.h>
#include <stdexcept>

namespace glimmer::target {
namespace {

__device__ __forceinline__ void qsa_pack_kv32(KV32 &dst, float x) {
    float lo = x, hi = x;
    #pragma unroll
    for (int d = 16; d; d >>= 1) {
        lo = fminf(lo, __shfl_xor_sync(~0u, lo, d));
        hi = fmaxf(hi, __shfl_xor_sync(~0u, hi, d));
    }
    half s = __float2half_rn(fmaxf((hi > lo ? hi - lo : fabsf(hi)) * (1.f / 15.f), 0x1p-24f));
    half o = __float2half_rn(__fdiv_rn(lo, float(s)));
    int a = min(15, max(0, __float2int_rn(__fdiv_rn(x, float(s)) - float(o))));
    int b = __shfl_xor_sync(~0u, a, 1);
    int l = threadIdx.x & 31;
    if (!(l & 1)) dst.bits[l / 2] = static_cast<unsigned char>(a | (b << 4));
    if (!l) {
        dst.scale = s;
        dst.offset = o;
    }
}

// Fast INT8xINT8 dp4a projection reusing live L2-hot w.z.a / w.z.scale (1 inst per 4 MACs!).
static_assert(QSA_H % 16 == 0 && (QSA_H / 16) % 32 == 0, "QSA_H must be multiple of 512");
template <int MT, int Warps, bool IsKey, bool FullTile>
__global__ __launch_bounds__(Warps * 32) void k_qsa_proj_dp4a(
    const int8_t *__restrict__ w,
    const float *__restrict__ w_sc,
    const signed char *__restrict__ x_a,
    const half *__restrict__ x_sc,
    int out_dim,
    int m,
    half *__restrict__ k_out,
    float *__restrict__ q_out) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int o = blockIdx.x * Warps + warp;
    if (o >= out_dim) return;
    const int r0 = blockIdx.y * MT;
    const int rmax = FullTile ? MT : min(MT, m - r0);
    const int4 *w16 = reinterpret_cast<const int4 *>(w + size_t(o) * QSA_H);
    const float ws = w_sc[o];
    int acc[MT];
    #pragma unroll
    for (int r = 0; r < MT; ++r) acc[r] = 0;
    constexpr int kVec16 = QSA_H / 16;
    for (int k = lane; k < kVec16; k += 32) {
        const int4 wv = w16[k];
        #pragma unroll
        for (int r = 0; r < MT; ++r) {
            if constexpr (FullTile) {
                const int4 xv = reinterpret_cast<const int4 *>(x_a + size_t(r0 + r) * QSA_H)[k];
                acc[r] = __dp4a(wv.x, xv.x, acc[r]);
                acc[r] = __dp4a(wv.y, xv.y, acc[r]);
                acc[r] = __dp4a(wv.z, xv.z, acc[r]);
                acc[r] = __dp4a(wv.w, xv.w, acc[r]);
            } else {
                if (r < rmax) {
                    const int4 xv = reinterpret_cast<const int4 *>(x_a + size_t(r0 + r) * QSA_H)[k];
                    acc[r] = __dp4a(wv.x, xv.x, acc[r]);
                    acc[r] = __dp4a(wv.y, xv.y, acc[r]);
                    acc[r] = __dp4a(wv.z, xv.z, acc[r]);
                    acc[r] = __dp4a(wv.w, xv.w, acc[r]);
                }
            }
        }
    }
    #pragma unroll
    for (int r = 0; r < MT; ++r) {
        if constexpr (FullTile) {
            int v = acc[r];
            #pragma unroll
            for (int d = 16; d; d >>= 1) v += __shfl_xor_sync(~0u, v, d);
            if (!lane) {
                const float y = float(v) * ws * float(x_sc[r0 + r]);
                if constexpr (IsKey) {
                    k_out[size_t(r0 + r) * QSA_D + o] = __float2half_rn(y);
                } else {
                    q_out[size_t(r0 + r) * (QSA_QH * QSA_D) + o] = y;
                }
            }
        } else {
            if (r < rmax) {
                int v = acc[r];
                #pragma unroll
                for (int d = 16; d; d >>= 1) v += __shfl_xor_sync(~0u, v, d);
                if (!lane) {
                    const float y = float(v) * ws * float(x_sc[r0 + r]);
                    if constexpr (IsKey) {
                        k_out[size_t(r0 + r) * QSA_D + o] = __float2half_rn(y);
                    } else {
                        q_out[size_t(r0 + r) * (QSA_QH * QSA_D) + o] = y;
                    }
                }
            }
        }
    }
}

// BF16 fallback when w.z is absent (a16 / mix modes).
template <int MT, bool IsKey>
__global__ __launch_bounds__(128) void k_qsa_proj_rows(
    const int8_t *__restrict__ w,
    const float *__restrict__ sc,
    const B *__restrict__ x,
    int out_dim,
    int m,
    half *__restrict__ k_out,
    float *__restrict__ q_out) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int o = blockIdx.x * 4 + warp;
    if (o >= out_dim) return;
    const int r0 = blockIdx.y * MT;
    const int rmax = min(MT, m - r0);
    const char4 *w4 = reinterpret_cast<const char4 *>(w + size_t(o) * QSA_H);
    const float scale = sc[o];
    float acc[MT];
    #pragma unroll
    for (int r = 0; r < MT; ++r) acc[r] = 0.f;
    constexpr int kVec = QSA_H / 4;
    for (int k = lane; k < kVec; k += 32) {
        const char4 wv = w4[k];
        const float wx = float(wv.x), wy = float(wv.y), wz = float(wv.z), ww = float(wv.w);
        #pragma unroll
        for (int r = 0; r < MT; ++r) {
            if (r < rmax) {
                const uint2 xv = reinterpret_cast<const uint2 *>(x + size_t(r0 + r) * QSA_H)[k];
                const __nv_bfloat162 *b2 = reinterpret_cast<const __nv_bfloat162 *>(&xv);
                const float2 f0 = __bfloat1622float2(b2[0]);
                const float2 f1 = __bfloat1622float2(b2[1]);
                acc[r] = fmaf(wx, f0.x, fmaf(wy, f0.y, fmaf(wz, f1.x, fmaf(ww, f1.y, acc[r]))));
            }
        }
    }
    #pragma unroll
    for (int r = 0; r < MT; ++r) {
        if (r < rmax) {
            float v = acc[r];
            #pragma unroll
            for (int d = 16; d; d >>= 1) v += __shfl_xor_sync(~0u, v, d);
            if (!lane) {
                const float y = v * scale;
                if constexpr (IsKey) {
                    k_out[size_t(r0 + r) * QSA_D + o] = __float2half_rn(y);
                } else {
                    q_out[size_t(r0 + r) * (QSA_QH * QSA_D) + o] = y;
                }
            }
        }
    }
}

__global__ __launch_bounds__(128) void k_qsa_norm_q(float *__restrict__ q_buf,
                                                    const float *__restrict__ qn) {
    const int row = blockIdx.x;
    const int h = blockIdx.y;
    const int d = threadIdx.x;
    const int lane = d & 31;
    const int warp = d >> 5;
    float *ptr = q_buf + (size_t(row) * QSA_QH + h) * QSA_D;
    const float v = ptr[d];
    float sq = v * v;
    #pragma unroll
    for (int o = 16; o; o >>= 1) sq += __shfl_xor_sync(~0u, sq, o);
    __shared__ float sh[4];
    if (!lane) sh[warp] = sq;
    __syncthreads();
    const float total = (sh[0] + sh[1]) + (sh[2] + sh[3]);
    const float inv = rsqrtf(total * (1.f / float(QSA_D)) + 1e-5f);
    ptr[d] = v * inv * qn[d];
}

__global__ __launch_bounds__(128) void k_qsa_commit_flush(
    const QsaState st,
    const QsaConfig cfg,
    const int *__restrict__ old_pos_ptr,
    int k_host,
    const int *__restrict__ device_k,
    const int *__restrict__ error_ptr) {
    if (error_ptr && *error_ptr) return;
    const int gl = blockIdx.x;
    const int d = threadIdx.x;
    const int lane = d & 31;
    const int warp = d >> 5;
    const int old_pos = *old_pos_ptr;
    const int accepted = (device_k ? *device_k : k_host) + 1;
    if (accepted <= 0) return;

    const half *sk = st.shadow_k + size_t(gl) * st.max_batch * QSA_D;
    const float *kn = cfg.layers[gl].kn;
    KV32 *dst_blk = st.kv_blk[gl];
    float s = st.open_sum[gl * QSA_D + d];
    __shared__ float sh[4];

    for (int r = 0; r < accepted; ++r) {
        s += __half2float(sk[size_t(r) * QSA_D + d]);
        const int p = old_pos + r;
        if (((p + 1) & 3) == 0) {
            const float mean = s * 0.25f;
            float sq = mean * mean;
            #pragma unroll
            for (int o = 16; o; o >>= 1) sq += __shfl_xor_sync(~0u, sq, o);
            if (!lane) sh[warp] = sq;
            __syncthreads();
            const float total = (sh[0] + sh[1]) + (sh[2] + sh[3]);
            const float inv = rsqrtf(total * (1.f / float(QSA_D)) + 1e-5f);
            const float val = mean * inv * kn[d];
            const int blk = p >> 2;
            if (blk < st.max_blocks) {
                qsa_pack_kv32(dst_blk[size_t(blk) * 4 + warp], val);
            }
            s = 0.f;
            __syncthreads();
        }
    }
    st.open_sum[gl * QSA_D + d] = s;
}

// Fast 2-anchor-row shared-memory Q scorer (8x fewer FLOPs, 0 global Q reads inside loop, low regs!).
__global__ __launch_bounds__(256) void k_qsa_score_slab_anchor2(
    const float *__restrict__ q_buf,
    const KV32 *__restrict__ kv_blk,
    float *__restrict__ scores,
    const int *__restrict__ pos_ptr,
    int z,
    int m,
    int n_sel,
    int n_pin) {
    const int r0 = z * 16;
    const int rmax = min(16, m - r0);
    const int pos = *pos_ptr;
    const int own_first = (pos + r0) >> 2;
    const int n_comm = pos >> 2;
    const int score_end = min(own_first - n_pin, n_comm);
    if (score_end <= n_sel) return;

    __shared__ float sq[2][QSA_QH * QSA_D];
    const int row_a = r0;
    const int row_b = r0 + rmax - 1;
    const bool two = (row_b != row_a);
    for (int i = threadIdx.x; i < QSA_QH * QSA_D; i += blockDim.x) {
        sq[0][i] = q_buf[size_t(row_a) * (QSA_QH * QSA_D) + i];
        sq[1][i] = two ? q_buf[size_t(row_b) * (QSA_QH * QSA_D) + i] : 0.f;
    }
    __syncthreads();

    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= score_end) return;

    float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
    float b0 = 0.f, b1 = 0.f, b2 = 0.f, b3 = 0.f;
    const KV32 *base = kv_blk + size_t(j) * 4;
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        const KV32 c = base[g];
        const float sc = __half2float(c.scale);
        const float off = __half2float(c.offset);
        const unsigned *words = reinterpret_cast<const unsigned *>(c.bits);
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            unsigned pk = words[w];
            #pragma unroll
            for (int b = 0; b < 4; ++b) {
                const float k0 = (float(pk & 15u) + off) * sc;
                const float k1 = (float((pk >> 4) & 15u) + off) * sc;
                pk >>= 8;
                const int d = g * 32 + w * 8 + b * 2;
                a0 = fmaf(sq[0][0 * QSA_D + d], k0, fmaf(sq[0][0 * QSA_D + d + 1], k1, a0));
                a1 = fmaf(sq[0][1 * QSA_D + d], k0, fmaf(sq[0][1 * QSA_D + d + 1], k1, a1));
                a2 = fmaf(sq[0][2 * QSA_D + d], k0, fmaf(sq[0][2 * QSA_D + d + 1], k1, a2));
                a3 = fmaf(sq[0][3 * QSA_D + d], k0, fmaf(sq[0][3 * QSA_D + d + 1], k1, a3));
                if (two) {
                    b0 = fmaf(sq[1][0 * QSA_D + d], k0, fmaf(sq[1][0 * QSA_D + d + 1], k1, b0));
                    b1 = fmaf(sq[1][1 * QSA_D + d], k0, fmaf(sq[1][1 * QSA_D + d + 1], k1, b1));
                    b2 = fmaf(sq[1][2 * QSA_D + d], k0, fmaf(sq[1][2 * QSA_D + d + 1], k1, b2));
                    b3 = fmaf(sq[1][3 * QSA_D + d], k0, fmaf(sq[1][3 * QSA_D + d + 1], k1, b3));
                }
            }
        }
    }
    const float inv_sqrt_d = rsqrtf(float(QSA_D));
    const float sa = (fmaxf(a0, 0.f) + fmaxf(a1, 0.f) + fmaxf(a2, 0.f) + fmaxf(a3, 0.f)) * inv_sqrt_d;
    const float sb = two ? (fmaxf(b0, 0.f) + fmaxf(b1, 0.f) + fmaxf(b2, 0.f) + fmaxf(b3, 0.f)) * inv_sqrt_d : 0.f;
    scores[j] = fmaxf(sa, sb);
}

// Exact 16-row slab scorer (selectable via GLIMMER_QSA_SCORE_ROWS=16).
__global__ __launch_bounds__(256) void k_qsa_score_slab_exact(
    const float *__restrict__ q_buf,
    const KV32 *__restrict__ kv_blk,
    float *__restrict__ scores,
    const int *__restrict__ pos_ptr,
    int z,
    int m,
    int n_sel,
    int n_pin) {
    const int r0 = z * 16;
    const int rmax = min(16, m - r0);
    const int pos = *pos_ptr;
    const int own_first = (pos + r0) >> 2;
    const int n_comm = pos >> 2;
    const int score_end = min(own_first - n_pin, n_comm);
    if (score_end <= n_sel) return;

    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= score_end) return;

    float d0[16] = {}, d1[16] = {}, d2[16] = {}, d3[16] = {};
    const KV32 *base = kv_blk + size_t(j) * 4;
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        const KV32 c = base[g];
        const float sc = __half2float(c.scale);
        const float off = __half2float(c.offset);
        #pragma unroll
        for (int b = 0; b < 16; ++b) {
            const unsigned char byte = c.bits[b];
            const float k0 = (float(byte & 15) + off) * sc;
            const float k1 = (float(byte >> 4) + off) * sc;
            const int idx0 = g * 32 + b * 2;
            #pragma unroll
            for (int r = 0; r < 16; ++r) {
                if (r < rmax) {
                    const float *qr = q_buf + size_t(r0 + r) * (QSA_QH * QSA_D) + idx0;
                    d0[r] = fmaf(qr[0 * QSA_D], k0, fmaf(qr[0 * QSA_D + 1], k1, d0[r]));
                    d1[r] = fmaf(qr[1 * QSA_D], k0, fmaf(qr[1 * QSA_D + 1], k1, d1[r]));
                    d2[r] = fmaf(qr[2 * QSA_D], k0, fmaf(qr[2 * QSA_D + 1], k1, d2[r]));
                    d3[r] = fmaf(qr[3 * QSA_D], k0, fmaf(qr[3 * QSA_D + 1], k1, d3[r]));
                }
            }
        }
    }
    const float inv_sqrt_d = rsqrtf(float(QSA_D));
    float best = 0.f;
    #pragma unroll
    for (int r = 0; r < 16; ++r) {
        if (r < rmax) {
            const float s = (fmaxf(d0[r], 0.f) + fmaxf(d1[r], 0.f) + fmaxf(d2[r], 0.f) + fmaxf(d3[r], 0.f)) * inv_sqrt_d;
            best = fmaxf(best, s);
        }
    }
    scores[j] = best;
}

constexpr int QSA_SEL_THREADS = 1024;
__global__ __launch_bounds__(QSA_SEL_THREADS) void k_qsa_select_slab(
    const float *__restrict__ scores,
    int *__restrict__ blk_ids,
    int *__restrict__ blk_cnt,
    int blk_stride,
    const int *__restrict__ pos_ptr,
    int z,
    int m,
    int n_sel,
    int n_pin) {
    const int tid = threadIdx.x;
    const int r0 = z * 16;
    const int rmax = min(16, m - r0);
    const int pos = *pos_ptr;
    const int own_first = (pos + r0) >> 2;
    const int own_last = (pos + r0 + rmax - 1) >> 2;
    const int n_comm = pos >> 2;
    const int score_end = min(own_first - n_pin, n_comm);
    if (score_end <= n_sel) {
        if (tid == 0) blk_cnt[z] = -1;
        return;
    }

    const unsigned *key = reinterpret_cast<const unsigned *>(scores);
    __shared__ unsigned hist[256];
    __shared__ unsigned prefix_s, want_s;
    unsigned prefix = 0u, mask = 0u, want = static_cast<unsigned>(n_sel);

    for (int shift = 24; shift >= 0; shift -= 8) {
        for (int b = tid; b < 256; b += QSA_SEL_THREADS) hist[b] = 0u;
        __syncthreads();
        for (int j0 = 0; j0 < score_end; j0 += QSA_SEL_THREADS) {
            const int j = j0 + tid;
            const unsigned k = j < score_end ? key[j] : 0u;
            const bool in = (j < score_end) && ((k & mask) == prefix);
            const unsigned bin = in ? ((k >> shift) & 255u) : 256u;
            const unsigned peers = __match_any_sync(0xffffffffu, bin);
            if (in && (tid & 31) == __ffs(peers) - 1) atomicAdd(&hist[bin], unsigned(__popc(peers)));
        }
        __syncthreads();
        if (tid < 32) {
            const int lane = tid, hi = 255 - 8 * lane;
            unsigned own = 0u;
            #pragma unroll
            for (int i = 0; i < 8; ++i) own += hist[hi - i];
            unsigned before = own;
            #pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
                const unsigned v = __shfl_up_sync(0xffffffffu, before, o);
                if (lane >= o) before += v;
            }
            before -= own;
            const unsigned hit = __ballot_sync(0xffffffffu, before + own >= want);
            const int first = hit ? (__ffs(hit) - 1) : 31;
            if (lane == first) {
                unsigned acc = before;
                int b = hi - 7;
                for (int i = 0; i < 8; ++i) {
                    const int bb = hi - i;
                    if (bb == 0 || acc + hist[bb] >= want) {
                        b = bb;
                        break;
                    }
                    acc += hist[bb];
                }
                prefix_s = prefix | (unsigned(b) << shift);
                want_s = want - acc;
            }
        }
        __syncthreads();
        prefix = prefix_s;
        want = want_s;
        mask |= (255u << shift);
        __syncthreads();
    }

    const unsigned thr = prefix;
    const int chunk = (score_end + QSA_SEL_THREADS - 1) / QSA_SEL_THREADS;
    const int j0 = min(score_end, tid * chunk);
    const int j1 = min(score_end, j0 + chunk);
    int n_gt = 0, n_eq = 0;
    for (int j = j0; j < j1; ++j) {
        const unsigned k = key[j];
        n_gt += (k > thr);
        n_eq += (k == thr);
    }
    __shared__ int s_gt[QSA_SEL_THREADS], s_eq[QSA_SEL_THREADS];
    s_gt[tid] = n_gt;
    s_eq[tid] = n_eq;
    __syncthreads();
    for (int o = 1; o < QSA_SEL_THREADS; o <<= 1) {
        const int a = tid >= o ? s_gt[tid - o] : 0;
        const int e = tid >= o ? s_eq[tid - o] : 0;
        __syncthreads();
        s_gt[tid] += a;
        s_eq[tid] += e;
        __syncthreads();
    }
    const int gt_before = s_gt[tid] - n_gt;
    const int eq_before0 = s_eq[tid] - n_eq;

    int *row = blk_ids + size_t(z) * blk_stride;
    int eq_used = eq_before0;
    int out_pos = gt_before + min(eq_before0, int(want));
    for (int j = j0; j < j1; ++j) {
        const unsigned k = key[j];
        bool take = (k > thr);
        if (k == thr) take = (eq_used++ < int(want));
        if (take && out_pos < n_sel) row[out_pos++] = j;
    }
    __syncthreads();

    const int n_tail_blks = own_last - score_end + 1;
    const int total = min(blk_stride, n_sel + n_tail_blks);
    for (int t = tid; t < total - n_sel; t += QSA_SEL_THREADS) {
        row[n_sel + t] = score_end + t;
    }
    if (tid == 0) blk_cnt[z] = total;
}

}  // namespace

void qsa_project_k(const QsaLayerWeights &w, const QsaState &st, int gl, int m,
                   const B *x, const Quant &z, cudaStream_t stream) {
    if (m <= 0 || gl < 0 || gl >= QSA_NL) return;
    half *dst = st.shadow_k + size_t(gl) * st.max_batch * QSA_D;
    const bool use_dp4a = (z.a != nullptr && z.scale != nullptr && z.phase == 0);
    if (use_dp4a) {
        if (m == 16 || m == 32) {
            dim3 grid(QSA_D / 2, m / 4);
            k_qsa_proj_dp4a<4, 2, true, true><<<grid, 64, 0, stream>>>(w.wk, w.sk, z.a, z.scale, QSA_D, m, dst, nullptr);
        } else if ((m & 7) == 0 && m >= 8) {
            dim3 grid(QSA_D / 4, m / 8);
            k_qsa_proj_dp4a<8, 4, true, true><<<grid, 128, 0, stream>>>(w.wk, w.sk, z.a, z.scale, QSA_D, m, dst, nullptr);
        } else {
            dim3 grid(QSA_D / 2, (m + 3) / 4);
            k_qsa_proj_dp4a<4, 2, true, false><<<grid, 64, 0, stream>>>(w.wk, w.sk, z.a, z.scale, QSA_D, m, dst, nullptr);
        }
    } else if (m <= 16) {
        dim3 grid(QSA_D / 4, 1);
        k_qsa_proj_rows<16, true><<<grid, 128, 0, stream>>>(w.wk, w.sk, x, QSA_D, m, dst, nullptr);
    } else {
        dim3 grid(QSA_D / 4, (m + 7) / 8);
        k_qsa_proj_rows<8, true><<<grid, 128, 0, stream>>>(w.wk, w.sk, x, QSA_D, m, dst, nullptr);
    }
}

void qsa_select(const QsaConfig &cfg, const QsaState &st, int gl, int m, int bucket,
                const int *pos, const B *x, const Quant &z, cudaStream_t stream) {
    if (!cfg.enabled || m <= 0 || gl < 0 || gl >= QSA_NL) return;
    const auto &w = cfg.layers[gl];
    const bool use_dp4a = (z.a != nullptr && z.scale != nullptr && z.phase == 0);
    if (use_dp4a) {
        if ((m & 3) == 0 && m <= 32) {
            dim3 grid((QSA_QH * QSA_D) / 4, m / 4);
            k_qsa_proj_dp4a<4, 4, false, true><<<grid, 128, 0, stream>>>(w.wq, w.sq, z.a, z.scale, QSA_QH * QSA_D, m, nullptr, st.q_buf);
        } else if ((m & 7) == 0 && m >= 8) {
            dim3 grid((QSA_QH * QSA_D) / 4, m / 8);
            k_qsa_proj_dp4a<8, 4, false, true><<<grid, 128, 0, stream>>>(w.wq, w.sq, z.a, z.scale, QSA_QH * QSA_D, m, nullptr, st.q_buf);
        } else {
            dim3 grid((QSA_QH * QSA_D) / 4, (m + 3) / 4);
            k_qsa_proj_dp4a<4, 4, false, false><<<grid, 128, 0, stream>>>(w.wq, w.sq, z.a, z.scale, QSA_QH * QSA_D, m, nullptr, st.q_buf);
        }
    } else if (m <= 16) {
        dim3 grid((QSA_QH * QSA_D) / 4, 1);
        k_qsa_proj_rows<16, false><<<grid, 128, 0, stream>>>(w.wq, w.sq, x, QSA_QH * QSA_D, m, nullptr, st.q_buf);
    } else {
        dim3 grid((QSA_QH * QSA_D) / 4, (m + 7) / 8);
        k_qsa_proj_rows<8, false><<<grid, 128, 0, stream>>>(w.wq, w.sq, x, QSA_QH * QSA_D, m, nullptr, st.q_buf);
    }
    k_qsa_norm_q<<<dim3(m, QSA_QH), QSA_D, 0, stream>>>(st.q_buf, w.qn);
    const int n_sel = cfg.top_k >> 2;
    const int n_pin = cfg.pin_recent >> 2;
    const int n_slabs = (m + 15) / 16;
    const int max_active_blks = min(st.max_blocks, (bucket + 3) / 4);
    const int score_blocks = max(1, (max_active_blks + 255) / 256);
    const bool exact_16 = (cfg.score_rows >= 16);
    for (int z_slab = 0; z_slab < n_slabs; ++z_slab) {
        if (exact_16) {
            k_qsa_score_slab_exact<<<score_blocks, 256, 0, stream>>>(
                st.q_buf, st.kv_blk[gl], st.score_buf, pos, z_slab, m, n_sel, n_pin);
        } else {
            k_qsa_score_slab_anchor2<<<score_blocks, 256, 0, stream>>>(
                st.q_buf, st.kv_blk[gl], st.score_buf, pos, z_slab, m, n_sel, n_pin);
        }
        k_qsa_select_slab<<<1, QSA_SEL_THREADS, 0, stream>>>(
            st.score_buf, st.blk_ids, st.blk_cnt, st.blk_stride, pos, z_slab, m, n_sel, n_pin);
    }
}

void qsa_commit_flush(const QsaConfig &cfg, const QsaState &st, int m_max,
                      const int *old_pos, int k_host, const int *device_k,
                      cudaStream_t stream) {
    (void)m_max;
    if (!cfg.enabled || !st.open_sum) return;
    k_qsa_commit_flush<<<QSA_NL, 128, 0, stream>>>(st, cfg, old_pos, k_host, device_k, nullptr);
}

}  // namespace glimmer::target
