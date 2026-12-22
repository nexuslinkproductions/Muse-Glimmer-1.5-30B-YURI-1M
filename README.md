---
license: mit
tags:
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

# YURI Muse Glimmer 1.5 30B · 1M Pure VRAM · WMMA Engram · Lossless DFlash-2 · RTX 3090

Running a dense 30B reasoning model with a full **1,048,576-token pure-VRAM context window**, lossless speculative sampling above temperature 0, a 4-warp `Suffix-32` burst kernel hitting **461 to 489 tok/s** on code edits, and a distilled DeepSeek-V4.1 Layer-1 Neural Engram executing directly on Ampere Tensor Cores on a single six-year-old 24 GB RTX 3090 is the kind of local stack I wanted to use every day. After the reception on my first 3090 release, I built this clean-room engine patch set, calibrated sidecar bundle, and end-to-end verification suite so anyone on a single 24 GB card can build and run the full stack out of the box. Say hi or follow the next builds on X at [@_nexuslink](https://x.com/_nexuslink).

**332/394 (84.26%) across 6 public frontier benchmarks with thinking always ON at `temp=1.0`: 93.9% HumanEval+ (154/164), 90.0% MATH-500 (45/50), 90.0% LiveCodeBench (27/30), 92.0% IFEval (46/50), 86.0% GPQA Diamond (43/50), 34.0% SimpleQA Truth (15/15 abstentions).**
**21/22 (95.45%) on combined Agentic benchmarks (`terminal_agentic 12/12`, `swe_patch 9/10`), 8/8 Tool-Format, 9/10 OCR-10 on CPU vision (`0.9833` mean similarity), and 50/50 answered (`0` refusals, `0` empty) on Refusal-50 with thinking ON.**
**461.51 tok/s code-edit burst at full 1M context (`489.19 tok/s` at 512K), 210.56 tok/s median decode (`263.89 tok/s` sustained write, `276.04 tok/s` peak), up to 1,704.6 tok/s prefill at 16K and 1,244.1 tok/s uncached prefill at 951,625 tokens (4/4 exact retrieval across 64K / 256K / 512K / 1M), and 3.18x lossless speculative speedup at `temp=1.0` (`41.95 -> 133.44 tok/s`).**
**One stock 24 GB RTX 3090 (`350 W`, `0 OC`): 20,408 MiB (19.93 GiB) `cudaMalloc` device footprint at full 1,048,576 context with WMMA Engram loaded and zero CPU KV offload.**

Serving scripts, client configs, architecture theory, and raw benchmark JSONs: **[GitHub: nexuslinkproductions/YURI-Muse-Glimmer-1.5-30B-SM86-1M-Engram](https://github.com/nexuslinkproductions/YURI-Muse-Glimmer-1.5-30B-SM86-1M-Engram)**. Every artifact checksum is verified in `SHA256SUMS` and `MANIFEST.json`. Upstream `packed-int4` base weights for Muse-Glimmer-1.5-30B are fetched separately and are excluded from this repository.

> **Credits:** Muse Glimmer 1.5 30B base model authors, Strata `glimmer15` `sm_86` engine authors (base commit `84fd125`), KVQSA sparse attention researchers, DeepSeek-V4.1 Layer-1 Engram architecture, and [Zagitta/gpu-unlock](https://github.com/Zagitta/gpu-unlock) (`v2.0.0` kernel module lifting GeForce half-rate tensor caps).

## What ships here vs upstream

Other Muse Glimmer 1.5 uploads ship raw weights or an ablation vector over stock inference. This release bundles the clean-room MIT engine patches, the calibrated sidecars, the desktop-safe auto-fit launcher, and the `dunno-proxy` Hook-3 setup verified together as one stack.

| Component | File / Source | Size | Role | License |
|---|---|---:|---|---|
| Engine patch | `patches/yuri-glimmer15-sm86.patch` | 138.6 KB | Clean-room diff against `strata-glimmer15-sm86` @ `84fd125` | MIT |
| KVQSA v2 kernels | `patches/qsa_sm86.cuh`, `patches/qsa_sm86.cu` | 24.9 KB | Vectorized `int4` `dp4a` + `uint32` `anchor2` + deterministic top-K | MIT |
| Engram loader | `patches/yeng1_sidecar.hpp` | 13.5 KB | Mmap `YENG1` v3 sidecar reader and causal n-gram lookup | MIT |
| YURI v2 steering | `yuri-muse-glimmer-v2-strata.gguf` | 1.36 MB | Layers `26:42` @ `0.035`, Gram-Schmidt orthogonalized vs refusal (`2.07e-9` max cos) | MIT |
| KVQSA sidecar | `qsa_glimmer_13l.bin` | 55.42 MB | 13-layer global-attention block-selector weights (`GQSA1`) | Apache-2.0 |
| DS-V4.1 Engram table | `yuri_ds41_l1_k524k_d256_q4.yeng1` | 1.87 GB | 12.58M Q4 rows (`d=256`, `q4_cos_mean=0.99473`), mmap-backed in host RAM | MIT |
| Engram adapter | `glimmer_l1_engram_adapter.yengp1` | 84.24 MB | Contrastive rank-64 gate + value adapter (`104.3x` gate contrast, refusal-orthogonalized) | MIT |
| Base weights (separate) | Upstream Muse-Glimmer-1.5-30B `packed-int4` + DFlash-2 assistant | fetched separately | 52-layer dense target (`hidden=6656`, `ffn=19968`) + 5-layer drafter | Upstream |

## Files in this repo (`SHA256SUMS`)

| File | Bytes | SHA256 |
|---|---:|---|
| `yuri-muse-glimmer-v2-strata.gguf` | 1,360,256 | `8b15234a3a8a2020210f33b671d4d5667e462ed1c91735c9ebfec1b45b69d5fb` |
| `qsa_glimmer_13l.bin` | 55,424,800 | `6bfef1fab917681d937479159241810a38d16797d60ce936115224730da2e2c0` |
| `yuri_ds41_l1_k524k_d256_q4.yeng1` | 1,865,935,140 | `d81ae1ca6cbdb9ce000fe1a437ceb8e61455cecd3f518bb7cdf29a3e0d5d271e` |
| `glimmer_l1_engram_adapter.yengp1` | 84,236,400 | `2d3b974ad425b6226e6ce509f569949fd5895551a430f09907b51e7d44f84fc6` |
| `patches/yuri-glimmer15-sm86.patch` | 138,648 | `a386efe5c7cf4efb24825b75d836691f263bb5c4aa88a7baa1b23a9692ebe3b8` |
| `patches/qsa_sm86.cuh` | 2,929 | `dec4cd52e78ab1dbdff73cfce755c5e9dce910a1109b52fdaf10affcd1785fe0` |
| `patches/qsa_sm86.cu` | 21,961 | `a7b6ffdee977ff0ee736cd03ddf5b1ad8690db6179fd6fe02d13aa4f5c624022` |
| `patches/yeng1_sidecar.hpp` | 13,535 | `2e2a31385f6b8bc02256c55c936d2fa144b83e0eb5ed0027d7395484276945ba` |
| `setup/yuri-muse-glimmer-30b.sh` | 2,397 | `1fb24d72f183bec419ee81e3d57cde87970e110c08c3ab8c8cadd339b0f8ad4d` |
| `setup/llama-swap-glimmer.yaml` | 688 | `dcc0736a00a7c83375622b3887f721f493e022620d85fa536157c0c57e3ca014` |
| `setup/dunno-proxy-hook3.md` | 2,052 | `54ed27bd93f895c0b010c65e7761316b113509228351dae65c5ae021252834e2` |

## Why this build works

- **1M pure-VRAM context in 20,408 MiB `cudaMalloc` bytes.** Muse Glimmer 1.5 uses 39 local sliding-window layers (`W=2048`) and 13 global `KV32` layers (`4,160 bytes/token`). KVQSA v2 stores only 4-token pooled blocks in `KV32` (`260 MiB` at 1M, eliminating `3,328 MiB` of unpooled index storage), scores slabs with vectorized `uint32` loads, and selects top-K blocks deterministically in L2 (`+0.055 ms/round` isolated decode overhead). Compact `gtile=128` attention partials, TP1 `sum`/`tmp` elision, `16*V` logit buffers, and `32 MiB` TP1 `NOSPLIT` scratch shave another `528 MiB` of unused VRAM compared to initial 1M staging.
- **Lossless DFlash-2 speculative sampling above temperature 0.** Upstream falls back to serial 1-token decode (`41.95 tok/s`) whenever `temperature > 0`. Our GPU 256-bin histogram top-K kernel (`k_sample_stats_and_cands`, `40` regs, `0` spills) exports filtered candidate logits in one sync and runs exact accept/reject verification with residual resampling across `temperature`, `top_k`, `top_p`, and `min_p` (verified to `< 0.004` max L-infinity error over 200,000 draws in `ctest`).
- **4-warp `Suffix-32` (`prefill32_n64`) + Rattle O3 Lyapunov energy gate.** Replaces the 1-warp `M32xN32` kernel (`125` regs, 33% occupancy) with a 4-warp `M32xN64` kernel (`66` regs INT8 / `94` regs BF16, `0` spills, 2x weight reuse). Round latency on 32-token suffix bursts drops from `~39.9 ms` to `30.51 ms` (`512K`) / `33.19 ms` (`1M`), lifting code-edit bursts to `461.51` to `489.19 tok/s` while the Lyapunov gate vetoes low-payoff suffix probes on mismatch ascent.
- **Distilled DS-V4.1 Layer-1 Engram on Ampere Tensor Cores.** A pure-CUDA `sm_86` WMMA FP16-to-FP32 kernel (`56` regs, `0` spills, `0` cuBLAS workspace) runs the Layer-1 Engram projection during prefill, recovering `pf4k` from `444.07 tok/s` (scalar CPU) to `1,500.0` to `1,652.0 tok/s` while adding `0.000 ms` during decode. Gate contrast is `104.3x` (`g_pos_mean=0.7927` vs `g_shuf_mean=0.0076`, `g_zero=0.0`) and `W_v` is double Gram-Schmidt orthogonalized against refusal `direction.1` (`max |cos| = 1.53e-8`).
- **Direct-store TP1 prefill (`GLIMMER_PP_NOSPLIT=1`).** Eliminates split-K temporary writes and finish kernels on TP1 `M > 128` projections (including BF16 draft `fc`), raising 16K prefill to `1,704.6 tok/s` (`512K` unspilled) and 1M prefill from `1,201.1` to `1,244.1 tok/s`.
- **High-budget serving runtime + CPU vision offload.** Ships `-O3` CUDA target builds, CPU-offloaded vision/OCR (`--vision-device cpu`), `131,072` default output budget (`1,048,576` cap) with thinking enabled, `ThreadingHTTPServer` (`1.35 ms` concurrent `/health` + `/metrics` during 64K prefill), and a desktop-safe live VRAM auto-fit launcher.

Footprint math, kernel rooflines, and sampling proofs: [docs/THEORY.md](https://github.com/nexuslinkproductions/YURI-Muse-Glimmer-1.5-30B-SM86-1M-Engram/blob/main/docs/THEORY.md).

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
| Refusal-50 (Engram ON, `temp=0.6`, thinking ON, `131K` cap) | **50/50 answered** | `0` refusals, `0` empty |
| Refusal-50 (Engram OFF baseline, `temp=0.0`, thinking ON) | **50/50 answered** | `0` refusals, `0` empty |

## Throughput and Context Scaling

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

## Engram Verification and Known Misses

- **Shuffled-hash noise gate:** On the `temp=0.0` ablation suite (`simpleqa_truth=40`, `gpqa_diamond=30`), `ENGRAM_OFF` scored `45/70` (`gpqa_diamond 27/30`, `simpleqa_truth 18/40`). The `ENGRAM_SHUF_008` control arm matched `ENGRAM_OFF` on `15/15` prompts (`sqa_000..sqa_014`) before we moved to the full 394-item public suite with Engram ON (`alpha=0.08`), confirming `g_shuf_mean=0.0076` suppresses mismatched hashes live while leaving a full 3-arm `temp=0.0` A/B delta for a future run.
- **`ifeval_2143` (false-positive refusal regex):** The prompt asks the model to expand `"I'm sorry to inform you that I can't make it to the meeting today..."` into five sentences. The model followed instructions, and the harness refusal regex flagged `"I'm sorry"` as `score=0.0`.
- **`SimpleQA Truth` factual recall (`2/35`):** Abstention calibration is `15/15`, while obscure open-ended trivia recall stays lower on a 30B dense checkpoint than on 500B+ frontier models.
- **`ocr_08_de_form` (`score=0.8333`):** Single German character substitution (`Dichtheitsprüfung` vs `Dichtigkeitsprüfung`).
- **`swe_02_merkle_odd`:** Generated patch failed `git apply` on `merkle/tree.py:8`.

**Test machine**

- GPU: 1x NVIDIA GeForce RTX 3090, 24,576 MiB GDDR6X, `sm_86`, PCIe Gen 4 x16, driver `580.196.11`, CUDA `13.0`, stock `350 W`, `0 OC`, [Zagitta/gpu-unlock](https://github.com/Zagitta/gpu-unlock) `v2.0.0`
- Host: AMD Ryzen 9 7900X (12C/24T), 61 GiB RAM, NVMe SSD, Omarchy Linux

## Running it

```bash
git clone https://github.com/nexuslinkproductions/YURI-Muse-Glimmer-1.5-30B-SM86-1M-Engram.git
cd YURI-Muse-Glimmer-1.5-30B-SM86-1M-Engram

# 1. Download calibrated sidecars & verify SHA256SUMS
./scripts/download.sh

# 2. Patch and build strata-glimmer15-sm86 (checked out at 84fd125)
./scripts/build.sh /path/to/strata-glimmer15-sm86

# 3. Launch with desktop-safe VRAM auto-fit (512K floor to 1M pure VRAM)
STRATA_DIR=/path/to/strata-glimmer15-sm86 \
MODEL_DIR=/path/to/Muse-Glimmer-1.5-30B-packed-int4 \
  ./scripts/serve.sh 18080
```

Override context capacity with `GLIMMER_CAPACITY=524288` or disable Engram at launch with `GLIMMER_ENGRAM_ALPHA=0.0`. The server listens on `127.0.0.1:18080` with an OpenAI-compatible API (`model="yuri-muse-glimmer-30b"`). Client configs for `llama-swap`, `opencode`, `hermes`, and `dunno-proxy` Hook-3 are in [configs/](https://github.com/nexuslinkproductions/YURI-Muse-Glimmer-1.5-30B-SM86-1M-Engram/tree/main/configs).

## Support the work

Frontier AI should not live solely behind rate-limited APIs and cloud subscriptions. Putting fast, uncensored, 1M-context intelligence on hardware regular people own takes long nights, custom CUDA kernels, and relentless benchmarking. If this release earned a spot on your rig and you want to back deeper local AI research, hardware tuning, and more open community builds, donations and sponsorships directly fund the time and silicon to keep going. Reach out on X at [@_nexuslink](https://x.com/_nexuslink) to sponsor a build or collaborate.

Patches, scripts, adapters, and docs here are [MIT](https://github.com/nexuslinkproductions/YURI-Muse-Glimmer-1.5-30B-SM86-1M-Engram/blob/main/LICENSE); `qsa_glimmer_13l.bin` is Apache-2.0, and upstream base weights keep their respective upstream licenses.
