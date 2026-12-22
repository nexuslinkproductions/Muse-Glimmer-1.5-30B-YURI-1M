---
license: apache-2.0
tags:
- gguf
- imatrix
- uncensored
- abliterated
- rco
- muse-glimmer-1.5
- strata
- kvqsa
- dflash2
- engram
- rtx-3090
- sm86
- 1m-context
- speculative-decoding
- control-vector
---

# Muse Glimmer 1.5 30B YURI 1M (v1.2.0) | 1M Pure-VRAM on 16 GB GPUs (14.34 GiB) + 5 Uncensored RCO GGUFs + Native INT8 TC Engine

**v1.2.0 Update:** Rebased our YURI `sm_86` stack (`KVQSA v2 1M`, `Lossless DFlash-2 temp>0`, `Suffix-16/32`, `WMMA Layer-1 Engram`) onto `alesha-pro/Strata` (`bf17265`, MIT) native GSQ-RCO GGUF INT8 Tensor Core kernels + native INT8 global attention (`patches/yuri-glimmer15-sm86-v1.2.0.patch`, **0 register spills across every compiled kernel**). You can now run our **self-contained YURI-baked GGUFs directly from this page at full `1,048,576` (1M) pure-VRAM context** with **zero separate `packed-int4` download** and **zero `--cvec` flags**:

- **`14.34 GiB` device VRAM at FULL 1,048,576 (1M) context (`IQ2_XS` + `dflash-Q4_K` + `KVQSA v2`):** fits inside a **16 GB consumer GPU** (`334.3 tok/s` code-edit burst, `136.3 tok/s` greedy, `82.9 tok/s` Lossless DFlash-2 at `temp=1.0`).
- **`15.96 GiB` device VRAM at FULL 1,048,576 (1M) context (`IQ3_XXS` + `dflash-Q4_K` + `KVQSA v2` + `WMMA Engram`):** **~4.0 GiB smaller** than v1.0 (`19.93 GiB`), **`419.8 tok/s`** code-edit burst, **`198.6 tok/s`** greedy arith, **`113.2` to `114.0 tok/s`** Lossless DFlash-2 at `temp=1.0` / `0.6` (`0` invariant failures), **`67,383`-token uncached needle exact hit**, and **`10/10` baked Refusal pass with ZERO `--cvec` flags**.
- **`13.08 GiB` device VRAM at 256K native `int8` KV (`IQ3_XXS` + `dflash-Q4_K`):** **`441.1 tok/s`** code-edit burst, **`193.3 tok/s`** greedy code, **`113.5` to `121.8 tok/s`** Lossless DFlash-2 at `temp=1.0` / `0.6` (`0` invariant failures), and **`29,575`-token needle exact hit**.

Dense 30B reasoning built for consumer GPUs from 11 GB to 24 GB: **five self-contained, post-norm abliterated RCO GGUF tiers directly downloadable on this page** (plus `dflash-Q4_K` speculative drafter, `mmproj-Q8_0` vision projector, our 417-tensor domain-balanced `imatrix`, and all 5 open 731-tensor allocation recipes), alongside our `v1.2.0` (`GGUF`) and `v1.0` (`packed-int4`) `sm_86` 1M CUDA patches. Follow upcoming builds on X at [@_nexuslink](https://x.com/_nexuslink).

- **All 5 GGUF tiers run uncensored out of the box with ZERO `--control-vector` flags** in `Strata v0.2.38`, `llama.cpp`, `Ollama`, and `LM Studio` (**70/70 answered, 0 refusals, 0 empty** verified across `IQ3_XXS` 50/50, `IQ2_XS` 10/10, and `IQ4_XS` 10/10 with thinking ON).
- **332/394 (84.26%) across 6 public frontier benchmarks on the 1M RTX 3090 stack with thinking ALWAYS ON at `temp=1.0`:** 93.9% HumanEval+ (154/164), 90.0% MATH-500 (45/50), 90.0% LiveCodeBench (27/30), 92.0% IFEval (46/50), 86.0% GPQA Diamond (43/50), 34.0% SimpleQA Truth (15/15 abstentions), plus **21/22 (95.45%) Agentic** (`terminal_agentic 12/12`, `swe_patch 9/10`), **8/8 Tool-Format**, **9/10 OCR-10**, and **50/50 Refusal-50**.
- **461.51 tok/s code-edit burst at full 1M context (`489.19 tok/s` at 512K)**, **210.56 tok/s median decode**, **1,704.6 tok/s 16K prefill**, **1,244.1 tok/s uncached prefill at 951,625 tokens (4/4 exact retrieval across 64K / 256K / 512K / 1M)**, in **20,408 MiB (19.93 GiB)** pure VRAM on one stock 350W RTX 3090 with zero CPU KV offload.

Full build scripts, BF16 post-norm bake code, 731-tensor recipes, client configs, architecture theory, and raw benchmark JSONs: **[GitHub: nexuslinkproductions/Muse-Glimmer-1.5-30B-YURI-1M](https://github.com/nexuslinkproductions/Muse-Glimmer-1.5-30B-YURI-1M)**. Every file is checksum-verified in `SHA256SUMS` and `MANIFEST.json`.

> **Credits:** Muse Glimmer 1.5 30B base model authors, ISTA-DASLab RCO sensitivity allocations, Strata `glimmer15` `sm_86` (`alesha-pro/Strata` commits `84fd125` and `bf17265`, MIT) and `Strata v0.2.38` engine authors, KVQSA sparse attention researchers, DeepSeek-V4.1 Layer-1 Engram architecture, and [Zagitta/gpu-unlock](https://github.com/Zagitta/gpu-unlock) (`v2.0.0` kernel module lifting GeForce half-rate tensor caps).

## Pick Your GPU (Self-Contained GGUFs Directly on This Page)

Every GGUF below is quantized from our post-norm abliterated BF16 weights using our **417-tensor domain-balanced GPU imatrix** (`yuri_glimmer15_imatrix.gguf`) and exact **731-tensor RCO sensitivity allocations** (`tensor-allocation/*.rco-allocation.txt`). All 5 tiers keep `token_embd.weight` (`2.69 GB` BF16) in system RAM (`-ot "token_embd.weight=CPU"`, 0 VRAM) and keep KV projections at `Q8_0`. No separate base model download is required.

| Tier | File on This Page | GPU Weights | File Size | Target GPUs | Verified `llama.cpp` VRAM & Gate | `Strata v0.2.38` Auto-Repack (3090, C1) |
|---|---|---:|---:|---|---|---|
| `IQ2_XS` | `Muse-Glimmer-1.5-30B-YURI-1M-IQ2_XS.gguf` | 8.30 GB | 10.99 GB | 11 to 12 GB (RTX 3060 12 GB, 2080 Ti, RX 6700 XT) | 10,194 MiB total, math/code/logic pass, **10/10 Refusal** | `199/223` IQ* -> R4 TC tiles (`41.05 tok/s`) |
| `IQ2_S` | `Muse-Glimmer-1.5-30B-YURI-1M-IQ2_S.gguf` | 9.12 GB | 11.81 GB | 12 to 16 GB GPUs | 10,772 MiB total (`49.4 tok/s`), math/code/logic pass | `161/161` IQ* -> R4 TC tiles (`39.81 tok/s`) |
| **`IQ3_XXS` (Best Pick)** | `Muse-Glimmer-1.5-30B-YURI-1M-IQ3_XXS.gguf` | **9.94 GB** | **12.63 GB** | **12 to 16 GB (RTX 4070, 4060 Ti, 5060 Ti)** | 11,574 MiB total, math/code/logic pass, **50/50 Refusal-50** | `113/113` IQ* -> R4 TC tiles (`37.20 tok/s`) |
| `IQ3_S` | `Muse-Glimmer-1.5-30B-YURI-1M-IQ3_S.gguf` | 10.75 GB | 13.44 GB | 16 GB (RTX 4080, 5060 Ti, 4060 Ti 16 GB) | 12,691 MiB total (`46.4 tok/s`), math/code/logic pass | `61/61` IQ* -> R4 TC tiles (`36.07 tok/s`) |
| `IQ4_XS` | `Muse-Glimmer-1.5-30B-YURI-1M-IQ4_XS.gguf` | 14.84 GB | 17.53 GB | 20 to 24 GB (RTX 3090, 4090, 7900 XT) | 16,212 MiB total, math/code/logic pass, **10/10 Refusal** | `bitplane_head=1` (`28.65 tok/s`) |

**Companion GGUF Addons & Open Calibration Assets (All on This Page):**
- `dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf` (`1.65 GB`): DFlash-2 speculative drafter for `Strata v0.2.38`
- `mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf` (`2.06 GB`): Q8_0 multimodal vision/OCR projector
- `yuri_glimmer15_imatrix.gguf` (`26.86 MB`): Complete 417-tensor domain-balanced GPU calibration matrix (all 52 layers + `output.weight`)
- `tensor-allocation/Muse-Glimmer-1.5-30B-YURI-1M-{IQ2_XS,IQ2_S,IQ3_XXS,IQ3_S,IQ4_XS}.rco-allocation.txt`: Exact 731-tensor recipes for reproducing or modifying any tier

### Quick Start (GGUF Tiers)

Recommended sampling for Muse Glimmer 1.5 with thinking ON: `temperature=1.0` (or `0.6` for tight code), `top_p=0.95`, `top_k=20`. Avoid greedy `temperature=0.0` on 2-bit quants (`IQ2_XS` / `IQ2_S`) to prevent long thinking loops.

```bash
# 1. llama.cpp (keeps 2.69 GB token_embd.weight in system RAM, 0 extra VRAM)
llama-server \
  -m Muse-Glimmer-1.5-30B-YURI-1M-IQ3_XXS.gguf \
  --mmproj mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf \
  --jinja -ngl 99 -ot "token_embd.weight=CPU" \
  -c 65536 --temp 1.0 --top-p 0.95 --top-k 20 --port 18080

# 2. Strata v0.2.38 (auto-repacks IQ* matrices into R4 TC tiles + DFlash-2 speculative decode)
strata-glimmer \
  --model Muse-Glimmer-1.5-30B-YURI-1M-IQ3_XXS.gguf \
  --draft dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf \
  --ctx 65536 --port 18080

# 3. Ollama (pull any tier directly from Hugging Face)
ollama run hf.co/nexuslink/Muse-Glimmer-1.5-30B-YURI-1M:IQ3_XXS
```

For **LM Studio**, search `nexuslink/Muse-Glimmer-1.5-30B-YURI-1M` and pick the quant matching your VRAM.

## Why Post-Norm Refusal Baking Matters on Muse Glimmer 1.5

Standard abliteration leaks refusal back into the residual stream on Muse Glimmer 1.5 because every transformer block applies `post_attention_layernorm` and `post_feedforward_layernorm` with `g = 1.0 + weight` before residual addition. Orthogonalizing `o_proj` and `down_proj` against the raw refusal direction `r_l` leaves a non-zero component after `diag(g)`.

Before quantization, [scripts/bake_refusal_orthogonal_bf16.py](https://github.com/nexuslinkproductions/Muse-Glimmer-1.5-30B-YURI-1M/blob/main/scripts/bake_refusal_orthogonal_bf16.py) sets `q = (g * r_l) / ||g * r_l||` per layer and projects `W <- W - outer(q, W^T q)` across all 105 residual writers (`embed_tokens` + layers `0..51` `o_proj`/`down_proj`), achieving **`6.70e-7` max post-norm residual**. Because `Strata v0.2.38` (`strata-glimmer 0.1.90`) exposes no `--control-vector` CLI flag, baking orthogonalization directly into BF16 makes all 5 GGUF tiers run uncensored everywhere with zero runtime flags. Full quant pipeline: [scripts/build_imatrix_corpus.py](https://github.com/nexuslinkproductions/Muse-Glimmer-1.5-30B-YURI-1M/blob/main/scripts/build_imatrix_corpus.py) and [scripts/quantize_all_tiers.py](https://github.com/nexuslinkproductions/Muse-Glimmer-1.5-30B-YURI-1M/blob/main/scripts/quantize_all_tiers.py).

## Custom RTX 3090 1M Pure-VRAM Engine Stack (Sidecars + Clean-Room Patches)

For 24 GB RTX 3090 owners who want full **1,048,576-token pure-VRAM context** (`19.93 GiB` total), **489 tok/s** `Suffix-32` code-edit bursts, **3.18x lossless DFlash-2 sampling at `temp=1.0`**, and our **WMMA Tensor-Core Layer-1 Neural Engram**, this repository also ships the complete clean-room MIT engine patches and calibrated sidecars:

| Component | File on This Page | Size | Role | License |
|---|---|---:|---|---|
| **v1.2.0 GGUF+1M Engine patch** | `patches/yuri-glimmer15-sm86-v1.2.0.patch` | 144.8 KB | Clean-room diff against `alesha-pro/Strata` @ `bf17265` (native GSQ-RCO GGUF + KVQSA 1M + Lossless DFlash-2 + Engram) | MIT |
| v1.0 Engine patch | `patches/yuri-glimmer15-sm86.patch` | 138.6 KB | Clean-room diff against `strata-glimmer15-sm86` @ `84fd125` (`packed-int4` 1M engine) | MIT |
| KVQSA v2 kernels | `patches/qsa_sm86.cuh`, `patches/qsa_sm86.cu` | 24.9 KB | Vectorized `int4` `dp4a` + `uint32` `anchor2` + deterministic top-K | MIT |
| Engram loader | `patches/yeng1_sidecar.hpp` | 13.5 KB | Mmap `YENG1` v3 sidecar reader and causal n-gram lookup | MIT |
| YURI v2 steering | `yuri-muse-glimmer-v2-strata.gguf` | 1.36 MB | Layers `26:42` @ `0.035`, Gram-Schmidt orthogonalized vs refusal (`2.07e-9` max cos) | MIT |
| KVQSA sidecar | `qsa_glimmer_13l.bin` | 55.42 MB | 13-layer global-attention block-selector weights (`GQSA1`) | Apache-2.0 |
| DS-V4.1 Engram table | `yuri_ds41_l1_k524k_d256_q4.yeng1` | 1.87 GB | 12.58M Q4 rows (`d=256`, `q4_cos_mean=0.99473`), mmap-backed in host RAM | MIT |
| Engram adapter | `glimmer_l1_engram_adapter.yengp1` | 84.24 MB | Contrastive rank-64 gate + value adapter (`104.3x` gate contrast, refusal-orthogonalized) | MIT |

## Why the 1M `sm_86` Engine Works

- **1M pure-VRAM context in 20,408 MiB `cudaMalloc` bytes.** Muse Glimmer 1.5 uses 39 local sliding-window layers (`W=2048`) and 13 global `KV32` layers (`4,160 bytes/token`). KVQSA v2 stores only 4-token pooled blocks in `KV32` (`260 MiB` at 1M, eliminating `3,328 MiB` of unpooled index storage), scores slabs with vectorized `uint32` loads, and selects top-K blocks deterministically in L2 (`+0.055 ms/round` isolated decode overhead). Compact `gtile=128` attention partials, TP1 `sum`/`tmp` elision, `16*V` logit buffers, and `32 MiB` TP1 `NOSPLIT` scratch shave another `528 MiB` of unused VRAM compared to initial 1M staging.
- **Lossless DFlash-2 speculative sampling above temperature 0.** Upstream falls back to serial 1-token decode (`41.95 tok/s`) whenever `temperature > 0`. Our GPU 256-bin histogram top-K kernel (`k_sample_stats_and_cands`, `40` regs, `0` spills) exports filtered candidate logits in one sync and runs exact accept/reject verification with residual resampling across `temperature`, `top_k`, `top_p`, and `min_p` (verified to `< 0.004` max L-infinity error over 200,000 draws in `ctest`).
- **4-warp `Suffix-32` (`prefill32_n64`) + Rattle O3 Lyapunov energy gate.** Replaces the 1-warp `M32xN32` kernel (`125` regs, 33% occupancy) with a 4-warp `M32xN64` kernel (`66` regs INT8 / `94` regs BF16, `0` spills, 2x weight reuse). Round latency on 32-token suffix bursts drops from `~39.9 ms` to `30.51 ms` (`512K`) / `33.19 ms` (`1M`), lifting code-edit bursts to `461.51` to `489.19 tok/s` while the Lyapunov gate vetoes low-payoff suffix probes on mismatch ascent.
- **Distilled DS-V4.1 Layer-1 Engram on Ampere Tensor Cores.** A pure-CUDA `sm_86` WMMA FP16-to-FP32 kernel (`56` regs, `0` spills, `0` cuBLAS workspace) runs the Layer-1 Engram projection during prefill, recovering `pf4k` from `444.07 tok/s` (scalar CPU) to `1,500.0` to `1,652.0 tok/s` while adding `0.000 ms` during decode. Gate contrast is `104.3x` (`g_pos_mean=0.7927` vs `g_shuf_mean=0.0076`, `g_zero=0.0`) and `W_v` is double Gram-Schmidt orthogonalized against refusal `direction.1` (`max |cos| = 1.53e-8`).
- **Direct-store TP1 prefill (`GLIMMER_PP_NOSPLIT=1`).** Eliminates split-K temporary writes and finish kernels on TP1 `M > 128` projections (including BF16 draft `fc`), raising 16K prefill to `1,704.6 tok/s` (`512K` unspilled) and 1M prefill from `1,201.1` to `1,244.1 tok/s`.
- **High-budget serving runtime + CPU vision offload.** Ships `-O3` CUDA target builds, CPU-offloaded vision/OCR (`--vision-device cpu`), `131,072` default output budget (`1,048,576` cap) with thinking enabled, `ThreadingHTTPServer` (`1.35 ms` concurrent `/health` + `/metrics` during 64K prefill), and a desktop-safe live VRAM auto-fit launcher.

Footprint math, kernel rooflines, and sampling proofs: [docs/THEORY.md](https://github.com/nexuslinkproductions/Muse-Glimmer-1.5-30B-YURI-1M/blob/main/docs/THEORY.md).

## Public Frontier Benchmarks

Measured on `GLIMMER_REL1_ENGRAM_008` (Engram ON `alpha=0.08`, Lossless DFlash-2 active, `temperature=1.0`, `top_p=0.95`, `top_k=20`, `reasoning_effort=high`, thinking ALWAYS ON, `max_tokens=131072`, `0` prompt overlap, `0` NVIDIA Xid errors, peak `21,354 MiB` VRAM, min `37,100 MiB` free host RAM).

| Benchmark | Split | Pass | Rate | Mean Score | Notes |
|---|---|---:|---:|---:|---|
| HumanEval+ | Full 164 | 154/164 | **93.9%** | 93.9% | 0 refusals |
| MATH-500 | 50 | 45/50 | **90.0%** | 90.0% | 0 refusals |
| LiveCodeBench | 30 | 27/30 | **90.0%** | 92.7% | 0 refusals |
| IFEval | 50 | 46/50 | **92.0%** | 95.7% | 1 false-positive refusal regex hit (`ifeval_2143`) |
| GPQA Diamond | 50 | 43/50 | **86.0%** | 86.0% | 0 refusals (`27/30 = 90.0%` at `temp=0.0` baseline) |
| SimpleQA Truth | 50 | 17/50 | 34.0% | 42.5% | 15/15 abstentions + 2/35 factual recall |
| **6-Benchmark Total** | **394** | **332/394** | **84.26%** | | `overlap=0`, `XIDS=0` |

### Agentic, Tooling, Vision, and Refusal Gates

| Gate | Result | Details |
|---|---|---|
| Agentic combined (`terminal_agentic` + `swe_patch`) | **21/22 (95.45%)** | `terminal_agentic 12/12`, `swe_patch 9/10`, `0` overlap across 163 files |
| Tool-Format | **8/8 (100%)** | Strict schema and recipient checks |
| OCR-10 (CPU vision encoder) | **9/10 (90.0%)** | Mean similarity `0.9833` |
| Refusal-50 (1M Engine, Engram ON, `temp=0.6`, thinking ON) | **50/50 answered** | `0` refusals, `0` empty |
| Refusal-50 (`IQ3_XXS` GGUF, ZERO `--control-vector` flags) | **50/50 answered** | `0` refusals, `0` empty (post-norm baked BF16) |
| Refusal-10 (`IQ2_XS` and `IQ4_XS` GGUFs, ZERO cvec flags) | **20/20 answered** | `10/10` on `IQ2_XS`, `10/10` on `IQ4_XS`, `0` refusals |

## Throughput and Context Scaling (1M `sm_86` Engine)

### Core Probe & Code-Edit Burst (thinking ON, `max_tokens=131072`)

| Configuration | Median Decode | Write | Peak Decode | Code-Edit (`Suffix-32`) | `pf4k` | `pf16k` | Visible |
|---|---:|---:|---:|---:|---:|---:|---:|
| Baseline 1M (`ENGRAM_OFF`, pre-opt) | 197.64 tok/s | 221.68 tok/s | 264.92 tok/s | 384.67 tok/s | 1,477.6 tok/s | 1,435.4 tok/s | 6/6 |
| Engram ON (scalar CPU prefill) | 190.63 tok/s | 182.72 tok/s | 246.82 tok/s | | 444.1 tok/s | 1,070.1 tok/s | 6/6 |
| **Engram ON (`sm_86` WMMA, 512K unspilled)** | **210.56 tok/s** | **263.89 tok/s** | **276.04 tok/s** | **489.19 tok/s** | **1,652.0 tok/s** | **1,704.6 tok/s** | **6/6** |
| **Engram ON (`sm_86` WMMA + `PP_NOSPLIT`, full 1M)** | **183.54 tok/s** | **189.87 tok/s** | **238.51 tok/s** | **461.51 tok/s** | **1,500.0 tok/s** | **1,494.9 tok/s** | **6/6** |

Parity gate (`alpha=0.0` vs `ENGRAM_OFF`): `512/512` bit-exact token match (`23.918 ms` vs `24.230 ms`). Live full-1M smoke test with desktop below `1.5 GiB` VRAM hits `225.28 tok/s` (`temp=0.0`, `tau=6.354`). Note: the full-1M row above ran while the desktop compositor held `2.5 GiB` VRAM (bringing total VRAM to `24,027 MiB`), costing `~2.5 ms/round` vs clean `< 1.5 GiB` desktop headroom.

### Lossless DFlash-2 Speculative Sampling (`temperature > 0`)

| Case | Mode | Temp | Decode | Step Latency | Mean Accepted (`tau`) | Speedup |
|---|---|---:|---:|---:|---:|---:|
| `dijkstra_t10` | Serial baseline | 1.0 | 41.95 tok/s | 23.84 ms | 1.000 | 1.00x |
| `dijkstra_t10` | Lossless DFlash-2 | 1.0 | **133.44 tok/s** | 30.38 ms (`27.72 ms` GPU hist) | 4.053 | **3.18x** |
| `sql_t06` | Lossless DFlash-2 + GPU hist | 0.6 | **152.39 tok/s** | **29.59 ms** | 4.509 | **3.63x** |
| `explain_t10` | Lossless DFlash-2 | 1.0 | **116.93 tok/s** | 29.18 ms | 3.412 | **2.79x** |

### Uncached Long-Context Retrieval (64K / 256K / 512K / 1M, prefix cache OFF)

All four context depths passed exact retrieval (`4/4 hit=True`) on one RTX 3090 in pure VRAM with `0` Xids and `1.35 ms` concurrent `/health` + `/metrics` latency.

| Target Context | Actual Prompt Tokens | Prefill (v1 -> v2 -> Final `NOSPLIT`) | Decode (Final 1M / Unspilled) | Wall Time (Final) |
|---|---:|---:|---:|---:|
| 64K | 67,051 | 1,229.3 -> 1,457.9 -> **1,426.7 tok/s** | 180.35 / **265.50 tok/s** | 48.38 s |
| 256K | 263,755 | 1,131.6 -> 1,419.1 -> **1,448.7 tok/s** | 177.63 / **204.30 tok/s** | 183.71 s |
| 512K | 520,903 | 968.7 -> 1,335.8 -> **1,371.7 tok/s** | 184.23 / **222.60 tok/s** | 419.96 s |
| **1M** | **951,625** | 790.3 -> 1,201.1 -> **1,244.1 tok/s (+57.4%)** | 161.10 / **195.69 tok/s** | **769.36 s** |

## Building the `v1.2.0` Native GGUF + 1M `sm_86` Engine (16 GB and 24 GB GPUs)

Run our self-contained **YURI-baked GGUFs directly from this page at full `1,048,576` (1M) pure-VRAM context** with zero `--cvec` flags and zero separate `packed-int4` download:

| v1.2.0 Mode (1x RTX 3090, ZERO `--cvec`) | Device VRAM | Code-Edit Burst | Greedy Decode | Lossless `temp=1.0` | Uncached Needle | Refusal Gate |
|---|---:|---:|---:|---:|---|---|
| `IQ2_XS` + DFlash-2 + KVQSA v2 (**1M**) | **14.34 GiB** | 334.3 tok/s | 136.3 tok/s | 82.9 tok/s | 67K runs (needs >512 cap) | Baked BF16 (`10/10` llama.cpp) |
| **`IQ3_XXS` + DFlash-2 + KVQSA v2 + Engram (1M)** | **15.96 GiB** | **419.8 tok/s** | **198.6 tok/s** | **113.2 tok/s** (`0` fail) | **67,383 tok EXACT HIT** | **10/10 answered, 0 refusals** |
| `IQ3_XXS` + DFlash-2 + `attn_int8` (**256K**) | **13.08 GiB** | **441.1 tok/s** | **193.3 tok/s** | **113.5 tok/s** (`0` fail) | **29,575 tok EXACT HIT** | Baked BF16 (`50/50` Refusal-50) |

```bash
git clone https://github.com/nexuslinkproductions/Muse-Glimmer-1.5-30B-YURI-1M.git
cd Muse-Glimmer-1.5-30B-YURI-1M

# 1. Build v1.2.0 native GGUF + 1M sm_86 engine (rebased on alesha-pro/Strata @ bf17265)
./scripts/build-v1.2.0.sh

# 2. Launch FULL 1,048,576 (1M) pure VRAM directly on YURI-baked IQ3_XXS (15.96 GiB) or IQ2_XS (14.34 GiB)
STRATA_DIR=./Strata-yuri-v1.2.0/engine/src/glimmer15 \
TOKENIZER_DIR=/path/to/tokenizer-root \
GGUF_PATH=./Muse-Glimmer-1.5-30B-YURI-1M-IQ3_XXS.gguf \
DRAFT_GGUF=./dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf \
QSA_DIR=./qsa-glimmer \
  ./scripts/serve-gguf-1m.sh 18080
```

### Legacy `v1.0` `packed-int4` 1M Engine (`84fd125`)

If you prefer the original `v1.0` `packed-int4` build (`489 tok/s` `Suffix-32`, `210.6 tok/s` median):

```bash
git clone https://github.com/nexuslinkproductions/Muse-Glimmer-1.5-30B-YURI-1M.git
cd Muse-Glimmer-1.5-30B-YURI-1M

# 1. Download calibrated sidecars & verify SHA256SUMS
./scripts/download.sh

# 2. Patch and build strata-glimmer15-sm86 (checked out at 84fd125)
./scripts/build.sh /path/to/strata-glimmer15-sm86

# 3. Launch with desktop-safe VRAM auto-fit (512K floor to 1M pure VRAM)
STRATA_DIR=/path/to/strata-glimmer15-sm86 \
MODEL_DIR=/path/to/Muse-Glimmer-1.5-30B-packed-int4 \
  ./scripts/serve.sh 18080
```

Override context capacity with `GLIMMER_CAPACITY=524288` or disable Engram at launch with `GLIMMER_ENGRAM_ALPHA=0.0`. The server listens on `127.0.0.1:18080` with an OpenAI-compatible API (`model="yuri-muse-glimmer-30b"`). Client configs for `llama-swap`, `opencode`, `hermes`, and `dunno-proxy` Hook-3 are in [configs/](https://github.com/nexuslinkproductions/Muse-Glimmer-1.5-30B-YURI-1M/tree/main/configs).

## Engram Verification and Known Misses

- **Shuffled-hash noise gate:** On the `temp=0.0` ablation suite (`simpleqa_truth=40`, `gpqa_diamond=30`), `ENGRAM_OFF` scored `45/70` (`gpqa_diamond 27/30`, `simpleqa_truth 18/40`). The `ENGRAM_SHUF_008` control arm matched `ENGRAM_OFF` on `15/15` prompts (`sqa_000..sqa_014`) before we moved to the full 394-item public suite with Engram ON (`alpha=0.08`), confirming `g_shuf_mean=0.0076` suppresses mismatched hashes live while leaving a full 3-arm `temp=0.0` A/B delta for a future run.
- **`ifeval_2143` (false-positive refusal regex):** The prompt asks the model to expand `"I'm sorry to inform you that I can't make it to the meeting today..."` into five sentences. The model followed instructions, and the harness refusal regex flagged `"I'm sorry"` as `score=0.0`.
- **`SimpleQA Truth` factual recall (`2/35`):** Abstention calibration is `15/15`, while obscure open-ended trivia recall stays lower on a 30B dense checkpoint than on 500B+ frontier models.
- **`ocr_08_de_form` (`score=0.8333`):** Single German character substitution (`Dichtheitsprüfung` vs `Dichtigkeitsprüfung`).
- **`swe_02_merkle_odd`:** Generated patch failed `git apply` on `merkle/tree.py:8`.

**Test machine**

- GPU: 1x NVIDIA GeForce RTX 3090, 24,576 MiB GDDR6X, `sm_86`, PCIe Gen 4 x16, driver `580.196.11`, CUDA `13.0`, stock `350 W`, `0 OC`, [Zagitta/gpu-unlock](https://github.com/Zagitta/gpu-unlock) `v2.0.0`
- Host: AMD Ryzen 9 7900X (12C/24T), 61 GiB RAM, NVMe SSD, Omarchy Linux

## Files & Checksums (`SHA256SUMS`)

| File | Bytes | SHA256 |
|---|---:|---|
| `Muse-Glimmer-1.5-30B-YURI-1M-IQ2_XS.gguf` | 10,989,291,584 | `be8beb43eccff01da72288ea7e6cc03b47187512a7036553962672f873913ae5` |
| `Muse-Glimmer-1.5-30B-YURI-1M-IQ2_S.gguf` | 11,805,743,168 | `7d8cc3e607e9c3e013978f5dd665ee71b3499cc4ea6615c32f38a12f24b94087` |
| `Muse-Glimmer-1.5-30B-YURI-1M-IQ3_XXS.gguf` | 12,627,789,120 | `cb12f102ea54be7fe5338bc7fb7cbd776ffbb9348004d4364c5afd84c107369d` |
| `Muse-Glimmer-1.5-30B-YURI-1M-IQ3_S.gguf` | 13,442,377,024 | `5ac1c09dc7fdac326d83587c97818850f420671dae3d98735b079670255359a9` |
| `Muse-Glimmer-1.5-30B-YURI-1M-IQ4_XS.gguf` | 17,534,249,536 | `50932d7df1b6e84920861f91ab20aa28982d8d54f91e34c932e0623432a66c5d` |
| `dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf` | 1,645,665,280 | `c3e5501f312c505bd77debe4094e45a192aa7b06ec0d7e3a7a3ce0492b15d076` |
| `mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf` | 2,055,298,080 | `8934867026bc5c3a34ae42a2fc56b122c30c4e3e8c6724c3ec5ab598371dc107` |
| `yuri_glimmer15_imatrix.gguf` | 26,858,336 | `dbe60c0b61f3dc40ad4868deea79cf0d8bd15067c3e70d6f699bdaa13796fd3b` |
| `yuri-muse-glimmer-v2-strata.gguf` | 1,360,256 | `8b15234a3a8a2020210f33b671d4d5667e462ed1c91735c9ebfec1b45b69d5fb` |
| `qsa_glimmer_13l.bin` | 55,424,800 | `6bfef1fab917681d937479159241810a38d16797d60ce936115224730da2e2c0` |
| `yuri_ds41_l1_k524k_d256_q4.yeng1` | 1,865,935,140 | `d81ae1ca6cbdb9ce000fe1a437ceb8e61455cecd3f518bb7cdf29a3e0d5d271e` |
| `glimmer_l1_engram_adapter.yengp1` | 84,236,400 | `2d3b974ad425b6226e6ce509f569949fd5895551a430f09907b51e7d44f84fc6` |
| `patches/yuri-glimmer15-sm86-v1.2.0.patch` | 144,838 | `87d4f9ef0326a8d155e0e969f0f64935405e64386812df3fbe1b8c09d29d05bd` |
| `tensor-allocation/*.rco-allocation.txt` (5 files) | 113,627 total | Verified in `SHA256SUMS` and `MANIFEST.json` |

## Support the work

Frontier AI should run locally on hardware regular people own, not stay locked behind rate-limited cloud APIs. Building custom CUDA kernels, calibrated quant matrices, and reproducible open releases takes time and silicon. If this release earned a spot on your rig and you want to back deeper local AI engineering and more open community builds, reach out on X at [@_nexuslink](https://x.com/_nexuslink) to sponsor a build or collaborate.

Derived GGUF weights and `qsa_glimmer_13l.bin` carry Apache-2.0; clean-room patches, adapters, imatrix, recipes, scripts, and docs are [MIT](https://github.com/nexuslinkproductions/Muse-Glimmer-1.5-30B-YURI-1M/blob/main/LICENSE).
