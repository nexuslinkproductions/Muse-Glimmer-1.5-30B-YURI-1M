#!/usr/bin/env python3
"""Build a clean, diverse, domain-balanced calibration corpus for llama-imatrix.
Draws strictly public/redacted domain samples across coding, algorithms, systems/CUDA,
security hardening, web/UI architecture, mathematics, SEO/marketing, and general prose."""
import json
import re
from pathlib import Path

OUT = Path("/mnt/DATA/tmp_glimmer_quant/yuri_calib_imatrix.txt")
OUT.parent.mkdir(parents=True, exist_ok=True)

SOURCES = [
    (Path("/home/nexuslink/NEXUS_AI_CENTER/04_PROJECTS/LOCAL-AI-LAB/datasets/nexus-v2/02-sft-corpus/shard_03_allrounder_calibration.jsonl"), 36),
    (Path("/home/nexuslink/NEXUS_AI_CENTER/04_PROJECTS/LOCAL-AI-LAB/datasets/nexus-v2/02-sft-corpus/shard_01_icm_architecture.jsonl"), 24),
    (Path("/home/nexuslink/NEXUS_AI_CENTER/04_PROJECTS/LOCAL-AI-LAB/datasets/nexus-v2/02-sft-corpus/shard_06_security_hardening.jsonl"), 20),
    (Path("/home/nexuslink/NEXUS_AI_CENTER/04_PROJECTS/LOCAL-AI-LAB/datasets/nexus-v2/02-sft-corpus/shard_04_web_craft_design.jsonl"), 20),
    (Path("/home/nexuslink/NEXUS_AI_CENTER/04_PROJECTS/LOCAL-AI-LAB/datasets/nexus-v2/02-sft-corpus/shard_05_seo_aeo_geo_mastery.jsonl"), 16),
    (Path("/home/nexuslink/NEXUS_AI_CENTER/04_PROJECTS/LOCAL-AI-LAB/datasets/qwen4-3d-design/unified/train_unified.jsonl"), 24),
]

SECRET_RE = re.compile(r"(hf_[A-Za-z0-9]{12,}|sk-[A-Za-z0-9]{16,}|ghp_[A-Za-z0-9]{16,}|IBAN|DE\d{2}\s?\d{4})")


def extract_text(obj: dict) -> str:
    if "messages" in obj and isinstance(obj["messages"], list):
        parts = []
        for m in obj["messages"]:
            role = m.get("role", "")
            c = m.get("content", "")
            if isinstance(c, str) and c.strip():
                parts.append(f"[{role}]\n{c.strip()}")
        return "\n\n".join(parts)
    if "text" in obj and isinstance(obj["text"], str):
        return obj["text"].strip()
    if "prompt" in obj and "completion" in obj:
        return f"{obj['prompt']}\n\n{obj['completion']}"
    return ""


chunks = []
for src, quota in SOURCES:
    if not src.exists():
        continue
    taken = 0
    with open(src, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            if taken >= quota:
                break
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except Exception:
                continue
            txt = extract_text(obj)
            if len(txt) < 350 or SECRET_RE.search(txt):
                continue
            chunks.append(txt[:3600])
            taken += 1
    print(f"  {src.name}: {taken} samples")

corpus = "\n\n<|doc_sep|>\n\n".join(chunks)
OUT.write_text(corpus, encoding="utf-8")
print(f"WROTE {OUT} ({len(chunks)} chunks, {len(corpus) / 1024:.1f} KiB)")
