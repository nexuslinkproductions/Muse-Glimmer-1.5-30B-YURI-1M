#!/usr/bin/env python3
"""Bake post-norm-aware Gram-Schmidt refusal orthogonalization directly into Muse-Glimmer-1.5-30B BF16 shards.

Exact mathematical proof for Muse Glimmer 1.5 (which applies post_attention_layernorm and
post_feedforward_layernorm with scale g = 1.0 + weight before residual addition):
  Given unit refusal direction r_l in R^6656 and RMSNorm scale g = 1.0 + w_post:
    Let a = g * r_l, q = a / ||a||_2.
    Set W_new = W - outer(q, W^T @ q).
  Then for ANY hidden activation h:
    r_l^T @ RMSNorm(W_new @ h, g) = (1 / rms(W_new @ h)) * (r_l * g)^T (W_new @ h)
                                  = (||a|| / rms) * q^T (W @ h - q (q^T W @ h))
                                  = 0  (identically to machine precision).
Streams one safetensors shard at a time so peak RAM stays under 8 GiB.
"""
import argparse
import json
import struct
from pathlib import Path
import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import save_file


def load_gguf_directions(path: Path) -> dict[int, np.ndarray]:
    """Read direction.{1..51} float32 vectors from a standard GGUF control vector file."""
    with open(path, "rb") as f:
        assert f.read(4) == b"GGUF", f"{path} is not a GGUF file"
        ver, n_tensors, n_kv = struct.unpack("<IQQ", f.read(20))

        def rstr():
            n = struct.unpack("<Q", f.read(8))[0]
            return f.read(n).decode("utf-8", "replace")

        def rval(t):
            fmts = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}
            if t in fmts:
                return struct.unpack(fmts[t], f.read(struct.calcsize(fmts[t])))[0]
            if t == 8:
                return rstr()
            if t == 9:
                et, cnt = struct.unpack("<IQ", f.read(12))
                return [rval(et) for _ in range(cnt)]
            raise ValueError(f"Unsupported GGUF kv type {t}")

        align = 32
        for _ in range(n_kv):
            k = rstr()
            vt = struct.unpack("<I", f.read(4))[0]
            v = rval(vt)
            if k == "general.alignment":
                align = int(v)

        infos = []
        for _ in range(n_tensors):
            name = rstr()
            nd = struct.unpack("<I", f.read(4))[0]
            dims = struct.unpack(f"<{nd}Q", f.read(8 * nd))
            ttype, off = struct.unpack("<IQ", f.read(12))
            infos.append((name, dims, ttype, off))

        pos = f.tell()
        data_base = ((pos + align - 1) // align) * align
        dirs: dict[int, np.ndarray] = {}
        for name, dims, ttype, off in infos:
            if not name.startswith("direction."):
                continue
            assert ttype == 0, f"Expected F32 tensor for {name}, got type {ttype}"
            layer_idx = int(name.split(".")[1])
            n_el = 1
            for d in dims:
                n_el *= d
            f.seek(data_base + off)
            vec = np.frombuffer(f.read(4 * n_el), dtype=np.float32).copy()
            norm = float(np.linalg.norm(vec))
            assert norm > 1e-8, f"Zero norm direction at layer {layer_idx}"
            dirs[layer_idx] = vec / norm
    return dirs


def orthogonalize_rows_postnorm(W_bf16: torch.Tensor, g_post: torch.Tensor, r_unit: torch.Tensor, scale: float = 1.0) -> tuple[torch.Tensor, float]:
    """Project out weighted direction q = (g * r) / ||g * r|| from output rows of W [out_dim, in_dim]."""
    W = W_bf16.to(torch.float32)
    a = g_post.to(torch.float32) * r_unit.to(torch.float32)
    q = a / torch.linalg.vector_norm(a).clamp_min(1e-12)
    # W_new = W - scale * outer(q, W^T @ q)
    proj = torch.mv(W.t(), q)  # [in_dim]
    W_new = W - (scale * torch.outer(q, proj))
    # Verify exact post-norm orthogonality: max |(g * r)^T @ W_new| / ||g * r||
    resid = float(torch.linalg.vector_norm(torch.mv(W_new.t(), q)).item())
    return W_new.to(torch.bfloat16), resid


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", type=Path, required=True, help="BF16 Muse-Glimmer-1.5-30B directory (modified in place or to --out-dir)")
    ap.add_argument("--cvec", type=Path, required=True, help="Refusal direction GGUF (direction.1..51)")
    ap.add_argument("--first-layer", type=int, default=1)
    ap.add_argument("--last-layer", type=int, default=51)
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--orth-embed", action="store_true", help="Also orthogonalize token_embd against mean refusal direction")
    args = ap.parse_args()

    dirs = load_gguf_directions(args.cvec)
    print(f"Loaded {len(dirs)} refusal directions from {args.cvec.name} (applying layers {args.first_layer}:{args.last_layer}, scale={args.scale})")

    idx_path = args.model_dir / "model.safetensors.index.json"
    index = json.loads(idx_path.read_text())
    wmap: dict[str, str] = index["weight_map"]

    # Pre-load all 52 post_attention_layernorm & post_feedforward_layernorm weights (tiny: <2 MB total)
    post_attn_g: dict[int, torch.Tensor] = {}
    post_ffn_g: dict[int, torch.Tensor] = {}
    shards_by_file: dict[str, list[str]] = {}
    for k, fn in wmap.items():
        shards_by_file.setdefault(fn, []).append(k)

    for fn, keys in sorted(shards_by_file.items()):
        need_norm = [k for k in keys if "post_attention_layernorm.weight" in k or "post_feedforward_layernorm.weight" in k]
        if not need_norm:
            continue
        with safe_open(args.model_dir / fn, framework="pt", device="cpu") as sf:
            for k in need_norm:
                parts = k.split(".")
                lid = int(parts[parts.index("layers") + 1])
                g = sf.get_tensor(k).to(torch.float32) + 1.0  # Muse Glimmer norm_shift = +1.0!
                if "post_attention_layernorm" in k:
                    post_attn_g[lid] = g
                else:
                    post_ffn_g[lid] = g

    print(f"Loaded post_attention norms: {len(post_attn_g)}, post_feedforward norms: {len(post_ffn_g)}")

    # Use layer-1 refusal direction for embed_tokens and layer-0 residual writers (first intervened layer)
    r1_t = torch.from_numpy(dirs[args.first_layer])

    max_resid = 0.0
    n_mod = 0
    for fn in sorted(shards_by_file.keys()):
        shard_path = args.model_dir / fn
        keys = shards_by_file[fn]
        targets = []
        for k in keys:
            if k == "model.language_model.embed_tokens.weight" and args.orth_embed:
                targets.append(k)
            elif k.startswith("model.language_model.layers.") and (k.endswith(".self_attn.o_proj.weight") or k.endswith(".mlp.down_proj.weight")):
                lid = int(k.split(".")[3])
                if (lid == 0 and args.orth_embed) or (args.first_layer <= lid <= args.last_layer and lid in dirs):
                    targets.append(k)
        if not targets:
            print(f"  [skip] {fn} (no target residual writers)")
            continue

        tensors: dict[str, torch.Tensor] = {}
        with safe_open(shard_path, framework="pt", device="cpu") as sf:
            meta = sf.metadata() or {}
            for k in sf.keys():
                tensors[k] = sf.get_tensor(k)

        for k in targets:
            if k == "model.language_model.embed_tokens.weight":
                # embed_tokens is [vocab, hidden]; RMSNorm on embed has scale=1.0
                W = tensors[k].to(torch.float32)
                proj = torch.mv(W, r1_t)  # [vocab]
                tensors[k] = (W - args.scale * torch.outer(proj, r1_t)).to(torch.bfloat16)
                n_mod += 1
                continue
            lid = int(k.split(".")[3])
            r_t = r1_t if lid == 0 else torch.from_numpy(dirs[lid])
            g_t = post_attn_g[lid] if k.endswith(".self_attn.o_proj.weight") else post_ffn_g[lid]
            W_new, resid = orthogonalize_rows_postnorm(tensors[k], g_t, r_t, args.scale)
            tensors[k] = W_new
            max_resid = max(max_resid, resid)
            n_mod += 1

        tmp_path = shard_path.with_suffix(".safetensors.tmp")
        save_file(tensors, tmp_path, metadata=meta)
        tmp_path.replace(shard_path)
        print(f"  [baked] {fn}: orthogonalized {len(targets)} matrices (max_resid={max_resid:.2e})")

    print(f"DONE: baked refusal orthogonalization into {n_mod} weight matrices (max post-norm residual={max_resid:.2e})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
