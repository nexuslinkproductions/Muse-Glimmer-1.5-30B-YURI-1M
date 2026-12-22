# DUNNO Proxy + Hook-3 v2 Craft Engram Setup (`muse_glimmer`)

`dunno-proxy` runs as a zero-VRAM HTTP sidecar on `127.0.0.1:18085` forwarding to `llama-swap` on `127.0.0.1:18080`.

## What the `muse_glimmer` Profile Adds

- **Dedicated model profile (`muse_glimmer`):** auto-detected for `yuri-muse-glimmer-30b`, `muse-glimmer-30b`, `muse-glimmer`, and `glimmer`.
- **KV-prefix-safe effort locking:** keeps `reasoning_effort="high"` consistent across multi-turn agent loops so chat-template headers never mutate mid-conversation and invalidate the KV prefix cache.
- **KV-preserving 210K compaction:** trims older tool output once prompts pass `CONTEXT_COMPACT_TOKEN_LIMIT=210000` (with `DUNNO_COMPACT_MIN_YIELD_CHARS=24000`) while keeping system and opening user turns intact.
- **Anti-loop escape and sampler guards:** enables `ANTI_REPEAT_ON_STUCK=1`, `MIN_P_BV_GUARD=1`, and `BV_SAFE_TOP_K=64`.
- **Hook-3 v2 Craft Engram (`1,120` curated terms):** injects compact domain definitions (`2.06 MiB` JSON, `7,301` inverted-index entries, `32` vague-query triage rules) covering engineering, security, design systems, marketing, SEO/AEO/GEO, and typography when user prompts match curated terms.

## Environment Flags (`serve/dunno-proxy-run.sh`)

```bash
export DUNNO_BIND="127.0.0.1"
export DUNNO_PORT="18085"
export DUNNO_BACKEND="http://127.0.0.1:18080"
export DUNNO_MODEL_PROFILE="auto"
export DUNNO_MODE="minimal"

export CONTEXT_COMPACT_TOKEN_LIMIT="210000"
export DUNNO_COMPACT_MIN_YIELD_CHARS="24000"
export MIN_P_BV_GUARD="1"
export BV_SAFE_TOP_K="64"
export DISABLE_STUCK_QUORUM="1"
export ANTI_REPEAT_ON_STUCK="1"
export PRESUBMIT_SPEC_CRITIQUE="0"
export PRESUBMIT_AUDIT_ENABLE="0"
export BG_DETACH_PENALTY="0"

export CRAFT_ENGRAM_ENABLE="1"
export CRAFT_ENGRAM_PATH="/path/to/LOCAL-AI-LAB/datasets/yuri-knowledge-v2/hook3_yuri_engram.v2.json"
```

Point any OpenAI-compatible client at `http://127.0.0.1:18085/v1` with `model="yuri-muse-glimmer-30b"` to route through the proxy, or call `http://127.0.0.1:18080/v1` directly to bypass it.
