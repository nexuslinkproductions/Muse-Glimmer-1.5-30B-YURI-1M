# Architecture, VRAM Budget, and Kernel Rooflines

Technical breakdown of how **YURI Muse Glimmer 1.5 30B (Release 1)** fits a dense 52-layer transformer (`hidden=6656`, `ffn=19968`) plus a 5-layer DFlash-2 assistant, a 13-layer KVQSA v2 block selector, and a distilled DeepSeek-V4.1 Layer-1 Neural Engram inside a single 24 GB NVIDIA GeForce RTX 3090 (`sm_86`, 350 W stock, 0 OC) at up to **1,048,576 tokens of pure-VRAM context**.

## 1. Pure-VRAM 1M Context Budget

Muse Glimmer 1.5 uses a 3:1 hybrid attention ratio: 39 local sliding-window layers (`W=2048`, ring buffer `2176` slots in BF16) and 13 global full-attention layers (`layers 3, 7, ..., 51`, NoPE, 2 KV heads of dim 128, stored in 4-bit asymmetric `KV32` blocks of 20 bytes per 32 elements = 80 bytes per head per token = 160 bytes per token per global layer).

| Component | Allocation at 1M (`capacity=1048576`) | Notes |
|---|---:|---|
| Dense 52-layer INT4 target + 5-layer DFlash-2 draft weights | ~15.4 GiB | Packed N8/K32 W4A8 + BF16 norms/embeddings |
| 39 local SWA KV rings (`2176` slots, BF16) | 83 MiB | Fixed O(1) ring regardless of context |
| 13 global KV32 caches (`13 * 2 * 1,048,576 * 160 B`) | 4,160 MiB | 4,160 bytes/token total across 13 layers |
| 13-layer KVQSA v2 pooled block index (`kv_blk`, 4-tok blocks, KV32) | 260 MiB | Zero unpooled `kv_idx` (saves 3,328 MiB at 1M) |
| KVQSA v2 INT8 projection weights (`qsa_glimmer_13l.bin`) | 53 MiB | `13 * (512 + 128) * 6656` INT8 + FP32 scales |
| DS-V4.1 Layer-1 Engram GPU projection (`YENGP1` v2, FP16) | 92 MiB | `Q_k`, `S_k^T`, `W_v^T` + prefill scratch; 1.87 GB Q4 table stays mmap'd in host RAM |
| Compact tiled attention partials (`gtile=128`), TP1 scratch (`32 MiB`), activations | ~350 MiB | Reduced by ~528 MiB vs initial 1M staging |
| **Total `cudaMalloc` device bytes (1M, Engram ON)** | **~20.4 GiB** | Fits under 24,576 MiB with desktop headroom via auto-fit |

Vision encoding runs via `--vision-device cpu`, keeping `0` MiB of vision tower weights in VRAM during text inference while maintaining `9/10` (`0.9833` mean similarity) on OCR-10.

## 2. KVQSA v2 (`int4` `dp4a` + Deterministic Top-K)

Global attention layers switch from exact dense attention (`bucket <= 16,384`) to block-sparse attention (`top_k=2048` = 512 selected 4-token blocks + `pin_recent=4096` = 1,024 recent pinned blocks).

- **Zero-copy `dp4a` indexer projection:** reuses the already L2-hot INT8-quantized pre-attention activation (`w.z.a` / `w.z.scale`) directly via `__dp4a` instead of re-reading BF16 hidden states.
- **2-anchor shared-memory slab scoring (`k_qsa_score_slab_anchor2`):** loads 4-bit `KV32` blocks as 32-bit `uint32` words (4x fewer load instructions) and scores first + last query rows of each 16-row slab against `sq[2][512]` in shared memory.
- **Deterministic 4-pass radix top-K (`k_qsa_select_slab`):** operates over `score_buf` (`1.0 MiB` at 1M, fully L2-resident on RTX 3090's 6 MiB L2) with deterministic ascending-index tie breaking so attention sinks at block 0 are never dropped on repetitive contexts.
- **Rollback-safe commit (`qsa_commit_flush`):** pools finalized 4-token blocks into `kv_blk` strictly inside `Engine::commit()`, never during speculative `shadow()` rollback.
- **Isolated decode overhead:** `+0.055 ms/round` across all 13 global layers.

## 3. Lossless DFlash-2 Speculative Sampling (`temperature > 0`)

Upstream `strata-glimmer15` forces `mode="serial"` whenever `temperature > 0`, dropping `temp=1.0` decode to `41.95 tok/s`. Our implementation preserves the exact target sampling distribution while decoding up to 16 tokens per round:

1. **GPU 256-bin histogram top-K (`k_sample_stats_and_cands`):** For bounded `top_k <= 256` (e.g. `top_k=20`), a single 1024-thread CTA per row histograms `peak - logit` across `[0, 12]` in 256 bins with warp-aggregated `__match_any_sync` atomics, finds a tight threshold guaranteeing `top_k <= count <= 256`, and exports at most 256 `(id, logit)` pairs in one `cudaMemcpyAsync` + single stream sync. This eliminates FP64 `exp()`, 1.6M atomic contention, and 808 KB/row D2H + CPU `nth_element(202048)` fallbacks.
2. **Exact accept/reject + residual resampling (`Options::verify_or_sample_cands`):** Evaluates the exact filtered probability `p(d)` of each DFlash-2 draft token `d` under `temperature`, `top_k`, `top_p`, and `min_p`; accepts with probability `p(d)` and otherwise draws from the exact residual `(p - delta_d) / (1 - p(d))`.
3. **Statistical proof:** `tests/test_requests.cpp` runs 200,000 draws across 3 draft positions (`0, 3, 55`) and verifies `< 0.004` max L-infinity error against the analytical filtered distribution (`ctest` 2/2).

## 4. Suffix-32 4-Warp Kernel (`prefill32_n64`) + Rattle O3 Energy Gate

- **4-warp `M=32 x N=64` kernel (`prefill32_n64<I, 3>`):** Replaces the 1-warp `M=32 x N=32` `prefill<I, 3, 32>` kernel (`125` registers, 33% occupancy) with a 4-warp CTA (`66` registers INT8 / `94` registers BF16, `0` spills, 2x weight reuse across `M=32`). Cuts `Suffix-32` round latency by ~24% and pushes code-edit bursts above `480 tok/s`.
- **Rattle O3 Lyapunov speculative energy gate:** Tracks exponential mismatch energy `E_t = 0.7 * E_{t-1} + 0.3 * (1 - accepted / drafted)` and vetoes low-payoff suffix probes during mismatch ascent (`E > 0.72` with short match/available span or consecutive low-accept streak cooldown).

## 5. Distilled DeepSeek-V4.1 Layer-1 Neural Engram (`sm_86` WMMA)

- **Table (`YENG1` v3):** 12.58M rows (`d=256`, Q4 symmetric, `q4_cos_mean=0.99473`, `1.87 GB` mmap-backed in host RAM) distilled from DeepSeek-V4.1 Layer-1 Engram tables, bridged across `90,190` shared tokenizers entries.
- **Adapter (`YENGP1` v2):** Contrastively trained rank-64 gate (`Q_k`, `S_k`) and value projection (`W_v`) achieving `104.3x` gate contrast (`g_pos_mean=0.7927` vs `g_shuf_mean=0.0076`, `g_zero=0.0`). Every column of `W_v` is double Gram-Schmidt orthogonalized against refusal `direction.1` (`max |cos| = 1.53e-8`).
- **Tensor-Core prefill kernel (`k_engram_wmma_gemm`):** Pure-CUDA `sm_86` `wmma::mma_sync` FP16-to-FP32 (`56` regs, `0` spills, `0` cuBLAS workspace) computes `s = E * S_k^T` and `v = E * W_v^T` directly on Tensor Cores during prefill, with `0.000 ms` overhead during decode (`alpha=0` in decode graphs; Layer-1 residual injection happens strictly on prompt prefill).

## 6. Direct-Store TP1 Prefill (`GLIMMER_PP_NOSPLIT=1`)

At `M=512` (`512/64 * N/64 >= 832` CTAs on 82 SMs), split-K (`split=4` on `qkvg`/`o`/`down` and `split=8` on draft `fc`) adds unnecessary global FP32 partial writes and reduction passes. `GLIMMER_PP_NOSPLIT=1` dispatches `split=1` with direct-store `Quad` (`qkvg`) and BF16 `draft fc` on TP1, raising `16K`+ prefill throughput while cutting TP1 scratch from `132 MiB` to `32 MiB`.
