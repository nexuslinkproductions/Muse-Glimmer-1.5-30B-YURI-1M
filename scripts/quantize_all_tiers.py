#!/usr/bin/env python3
"""Quantize YURI-baked Muse-Glimmer-1.5-30B BF16 GGUF across all 5 hardware tiers using exact
reproducible per-tensor RCO allocation files and our YURI-calibrated imatrix.

Tiers produced:
  - IQ2_XS  (~8.3 GB GPU / ~11.0 GB file): 11-12 GB GPUs (RTX 2080 Ti, RTX 3060 12 GB, RX 6700 XT)
  - IQ2_S   (~9.1 GB GPU / ~11.8 GB file): 12-16 GB GPUs
  - IQ3_XXS (~9.9 GB GPU / ~12.6 GB file): 12-16 GB GPUs (hero tier: 99.7% BF16 task average)
  - IQ3_S   (~10.8 GB GPU / ~13.4 GB file): 16 GB GPUs (RTX 4060 Ti / 5060 Ti / 4080 16 GB)
  - IQ4_XS  (~14.6 GB GPU / ~17.3 GB file): 20-24 GB GPUs (RTX 3090 / 4090 / 7900 XT universal GGUF)
"""
import argparse
import subprocess
from pathlib import Path

LLAMA_QUANT = Path("/home/nexuslink/NEXUS_AI_CENTER/04_PROJECTS/LOCAL-AI-LAB/engines/llama.cpp-cuda-tip/build/bin/llama-quantize")


def parse_rco_allocation(src: Path) -> list[tuple[str, str]]:
    pairs = []
    for line in src.read_text().splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        name, qtype = [x.strip() for x in s.split(":", 1)]
        pairs.append((name, qtype))
    return pairs


def write_yuri_recipe_and_ttfile(tier: str, pairs: list[tuple[str, str]],
                                 recipe_out: Path, tt_out: Path, bpw_label: str) -> None:
    counts: dict[str, int] = {}
    for _, qt in pairs:
        counts[qt] = counts.get(qt, 0) + 1
    summary = ", ".join(f"{k}={v}" for k, v in sorted(counts.items()))

    rec_lines = [
        "# YURI Muse-Glimmer-1.5-30B per-tensor GGUF allocation recipe",
        f"# Release: nexuslink/Muse-Glimmer-1.5-30B-YURI-1M",
        f"# GGUF: Muse-Glimmer-1.5-30B-YURI-1M-{tier}.gguf",
        f"# Target bpw (non-embedding weights): {bpw_label}",
        f"# Tensor count: {len(pairs)}",
        f"# Quant-type counts: {summary}",
        "# Derived from ISTA-DASLab GSQ-RCO sensitivity allocations (Apache-2.0) + YURI refusal-orthogonalized BF16 + YURI imatrix",
        "# Format: <GGUF tensor name>: <GGML quantization/storage type>",
        "#",
    ]
    tt_lines = []
    for name, qtype in pairs:
        rec_lines.append(f"{name}: {qtype}")
        # Exact-anchored regex for llama-quantize --tensor-type-file
        esc = name.replace(".", r"\.")
        tt_lines.append(f"^{esc}$={qtype.lower()}")

    recipe_out.parent.mkdir(parents=True, exist_ok=True)
    recipe_out.write_text("\n".join(rec_lines) + "\n")
    tt_out.parent.mkdir(parents=True, exist_ok=True)
    tt_out.write_text("\n".join(tt_lines) + "\n")


def build_iq4_xs_pairs(template_pairs: list[tuple[str, str]]) -> list[tuple[str, str]]:
    """Build a 20-24 GB GPU mixed IQ4_XS recipe keeping embeddings BF16 (RAM), KV Q8_0,
    output Q6_K, and residual writers (attn_output, ffn_down) at Q4_K."""
    out = []
    for name, qtype in template_pairs:
        if name == "token_embd.weight":
            out.append((name, "BF16"))
        elif name == "output.weight":
            out.append((name, "Q6_K"))
        elif qtype == "F32":
            out.append((name, "F32"))
        elif name.endswith(".attn_k.weight") or name.endswith(".attn_v.weight"):
            out.append((name, "Q8_0"))
        elif name.endswith(".attn_output.weight") or name.endswith(".ffn_down.weight"):
            out.append((name, "Q4_K"))
        else:
            out.append((name, "IQ4_XS"))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bf16-gguf", type=Path, required=True)
    ap.add_argument("--imatrix", type=Path, required=True)
    ap.add_argument("--ista-recipes-dir", type=Path, required=True)
    ap.add_argument("--out-gguf-dir", type=Path, required=True)
    ap.add_argument("--out-recipes-dir", type=Path, required=True)
    ap.add_argument("--threads", type=int, default=24)
    ap.add_argument("--tiers", nargs="+", default=["IQ2_XS", "IQ2_S", "IQ3_XXS", "IQ3_S", "IQ4_XS"])
    args = ap.parse_args()

    bpw_map = {
        "IQ2_XS": "2.50",
        "IQ2_S": "2.75",
        "IQ3_XXS": "3.00",
        "IQ3_S": "3.24",
        "IQ4_XS": "4.36",
    }
    args.out_gguf_dir.mkdir(parents=True, exist_ok=True)
    args.out_recipes_dir.mkdir(parents=True, exist_ok=True)
    tt_dir = args.out_gguf_dir / "tt_files"
    tt_dir.mkdir(parents=True, exist_ok=True)

    template_pairs = parse_rco_allocation(
        args.ista_recipes_dir / "Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS.rco-allocation.txt"
    )

    for tier in args.tiers:
        if tier == "IQ4_XS":
            pairs = build_iq4_xs_pairs(template_pairs)
        else:
            src = args.ista_recipes_dir / f"Muse-Glimmer-1.5-30B-GSQ-RCO-{tier}.rco-allocation.txt"
            pairs = parse_rco_allocation(src)

        recipe_out = args.out_recipes_dir / f"Muse-Glimmer-1.5-30B-YURI-1M-{tier}.rco-allocation.txt"
        tt_out = tt_dir / f"{tier}.tt"
        write_yuri_recipe_and_ttfile(tier, pairs, recipe_out, tt_out, bpw_map[tier])

        gguf_out = args.out_gguf_dir / f"Muse-Glimmer-1.5-30B-YURI-1M-{tier}.gguf"
        cmd = [
            str(LLAMA_QUANT),
            "--imatrix", str(args.imatrix),
            "--tensor-type-file", str(tt_out),
            "--override-kv", "general.name=str:Muse-Glimmer-1.5-30B-YURI-1M",
            str(args.bf16_gguf),
            str(gguf_out),
            tier,
            str(args.threads),
        ]
        print(f"\n=== QUANTIZING {tier} -> {gguf_out.name} ===", flush=True)
        subprocess.run(cmd, check=True)
        sz_gb = gguf_out.stat().st_size / 1e9
        print(f"=== DONE {gguf_out.name}: {sz_gb:.2f} GB ===", flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
