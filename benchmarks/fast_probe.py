#!/usr/bin/env python3
"""Fast deterministic probe for Muse Glimmer 1.5 30B hill-climbing (thinking ALWAYS ON)."""

from __future__ import annotations

import argparse
import json
import re
import statistics
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Tuple

PROMPTS: List[Tuple[str, str, str]] = [
    ("math_logic", "math", "A fair die is rolled until two consecutive sixes appear. Derive the exact expected number of rolls using a Markov chain system of equations and double-check with the recurrence method."),
    ("code_algo", "code", "Write a clean, bug-free Python implementation of an LRU cache supporting O(1) get, put, and peek_oldest using a doubly linked list and hash map, without OrderedDict. Include brief edge-case tests."),
    ("arch_debug", "reasoning", "A CUDA LLM server suddenly drops from 180 tok/s to 45 tok/s only after prompt length exceeds 64K tokens, while VRAM stays flat at 22.1 GiB. Rank the top four root causes and give exact commands to isolate each."),
    ("write_design", "write", "Write a crisp technical engineering note explaining how sliding-window attention paired with periodic full-attention layers shrinks KV cache memory at 1M context while preserving long-range retrieval. Keep it concrete, around 450 words."),
    ("math_nt", "math", "Prove rigorously that for every integer n >= 1, the sum of the first n odd cubes equals n^2 * (2n^2 - 1), and verify at n = 1, 2, 4."),
    ("code_sql", "code", "Write a single PostgreSQL query using window functions to find each customer's longest streak of consecutive calendar days with at least one completed order, returning customer_id, streak_len, start_date, end_date."),
]


def sample_vram_loop(stop_ev: threading.Event, samples: List[Dict[str, float]]) -> None:
    while not stop_ev.is_set():
        try:
            out = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=memory.used,power.draw,clocks.gr,clocks.mem", "--format=csv,noheader,nounits"],
                text=True,
                timeout=3.0,
            ).strip().splitlines()[0]
            parts = [float(x.strip()) for x in out.split(",")]
            samples.append({"mem_mib": parts[0], "power_w": parts[1], "gr_mhz": parts[2], "mem_mhz": parts[3]})
        except Exception:
            pass
        stop_ev.wait(0.5)


def fetch_metrics(base_url: str) -> Dict[str, float]:
    url = base_url.rstrip("/").replace("/v1", "") + "/metrics"
    try:
        txt = urllib.request.urlopen(url, timeout=5.0).read().decode("utf-8", "replace")
    except Exception:
        return {}
    out: Dict[str, float] = {}
    for line in txt.splitlines():
        if line.startswith("#") or not line.strip():
            continue
        m = re.match(r"^(llamacpp:[a-z0-9_]+)(?:\{[^}]*\})?\s+([0-9.eE+-]+)$", line)
        if m:
            out[m.group(1)] = float(m.group(2))
    return out


def chat_call(base_url: str, model_id: str, prompt: str, max_tokens: int, timeout_s: float) -> Dict[str, Any]:
    url = base_url.rstrip("/") + "/chat/completions"
    payload = {
        "model": model_id,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"enable_thinking": True},
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    first_tok_t: float | None = None
    reasoning_parts: List[str] = []
    content_parts: List[str] = []
    usage: Dict[str, Any] = {}
    timings: Dict[str, Any] = {}
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        for raw in resp:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            body = line[5:].strip()
            if body == "[DONE]":
                break
            chunk = json.loads(body)
            if chunk.get("usage"):
                usage = chunk["usage"]
            if chunk.get("timings"):
                timings = chunk["timings"]
            choices = chunk.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                rc = delta.get("reasoning_content") or delta.get("reasoning") or ""
                cc = delta.get("content") or ""
                if (rc or cc) and first_tok_t is None:
                    first_tok_t = time.perf_counter()
                if rc:
                    reasoning_parts.append(rc)
                if cc:
                    content_parts.append(cc)
    t1 = time.perf_counter()
    total_s = t1 - t0
    ttft_s = (first_tok_t - t0) if first_tok_t else total_s
    gen_s = max(t1 - (first_tok_t or t0), 1e-6)
    ctok = int(usage.get("completion_tokens") or 0)
    ptok = int(usage.get("prompt_tokens") or 0)
    dec_tps = float(timings.get("predicted_per_second") or (ctok / gen_s))
    pf_tps = float(timings.get("prompt_per_second") or (ptok / max(ttft_s, 1e-6)))
    return {
        "prompt_tokens": ptok,
        "completion_tokens": ctok,
        "ttft_ms": round(ttft_s * 1000.0, 2),
        "decode_tok_s": round(dec_tps, 2),
        "prefill_tok_s": round(pf_tps, 2),
        "wall_s": round(total_s, 3),
        "reasoning_chars": sum(len(x) for x in reasoning_parts),
        "content_chars": sum(len(x) for x in content_parts),
        "content_preview": "".join(content_parts)[:240],
        "timings": timings,
    }


def make_cold_filler(target_words: int, nonce: str) -> str:
    base = (
        "Subsystem audit record: verify memory alignment, cache line residency, "
        "page-table pinning, and bounded queue depth across pipeline stages before advancing. "
    )
    reps = max(1, int(target_words / 18))
    return (
        f"Marker nonce is {nonce}. Remember it strictly.\n"
        + (base * reps)
        + "\nReturn only the exact marker nonce and one sentence confirming you found it."
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:18080/v1")
    ap.add_argument("--model-id", required=True)
    ap.add_argument("--arm", required=True)
    ap.add_argument("--max-tokens", type=int, default=16384)
    ap.add_argument("--timeout", type=float, default=300.0)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    samples: List[Dict[str, float]] = []
    stop_ev = threading.Event()
    thr = threading.Thread(target=sample_vram_loop, args=(stop_ev, samples), daemon=True)
    thr.start()

    m_before = fetch_metrics(args.base_url)
    t_start = time.perf_counter()
    results: List[Dict[str, Any]] = []
    try:
        for name, kind, prompt in PROMPTS:
            r = chat_call(args.base_url, args.model_id, prompt, args.max_tokens, args.timeout)
            r["name"] = name
            r["kind"] = kind
            results.append(r)
            print(f"  [{args.arm}] {name:12s} dec={r['decode_tok_s']:6.2f} tok/s  ctok={r['completion_tokens']:5d}  ttft={r['ttft_ms']:6.1f} ms  vis={r['content_chars']}c", flush=True)

        # Cold 4K and 16K prefill probes (unique nonce prevents prefix reuse)
        nonce4 = f"MG4K-{int(time.time()) % 99991}"
        pf4 = chat_call(args.base_url, args.model_id, make_cold_filler(3200, nonce4), 2048, args.timeout)
        pf4["nonce_hit"] = nonce4 in pf4["content_preview"]
        nonce16 = f"MG16K-{int(time.time()) % 99991 + 7}"
        pf16 = chat_call(args.base_url, args.model_id, make_cold_filler(12800, nonce16), 2048, args.timeout)
        pf16["nonce_hit"] = nonce16 in pf16["content_preview"]
        print(f"  [{args.arm}] pf4k={pf4['prefill_tok_s']:.1f} tok/s ({pf4['prompt_tokens']}t hit={pf4['nonce_hit']})  pf16k={pf16['prefill_tok_s']:.1f} tok/s ({pf16['prompt_tokens']}t hit={pf16['nonce_hit']})", flush=True)
    finally:
        stop_ev.set()
        thr.join(timeout=2.0)

    m_after = fetch_metrics(args.base_url)
    wall_s = round(time.perf_counter() - t_start, 2)

    d_draft_tok = m_after.get("llamacpp:spec_decode_num_draft_tokens_total", 0.0) - m_before.get("llamacpp:spec_decode_num_draft_tokens_total", 0.0)
    d_acc_tok = m_after.get("llamacpp:spec_decode_num_accepted_tokens_total", 0.0) - m_before.get("llamacpp:spec_decode_num_accepted_tokens_total", 0.0)
    d_rounds = m_after.get("llamacpp:spec_decode_num_drafts_total", 0.0) - m_before.get("llamacpp:spec_decode_num_drafts_total", 0.0)
    tau_vals = [float(r["timings"]["tau"]) for r in results if r.get("timings", {}).get("tau")]
    dflash_tau_mean = round(statistics.mean(tau_vals), 3) if tau_vals else 0.0
    if d_rounds <= 0:
        t_rounds = 0
        t_acc = 0
        for r in results:
            tm = r.get("timings") or {}
            rn = int(tm.get("rounds") or 0)
            if rn > 0:
                t_rounds += rn
                ctok = int(r.get("completion_tokens") or 0)
                t_acc += max(0, (ctok - 1) - rn)
        if t_rounds > 0:
            d_rounds = float(t_rounds)
            d_draft_tok = float(t_rounds * 15)
            d_acc_tok = float(t_acc)

    dec_vals = [r["decode_tok_s"] for r in results]
    write_vals = [r["decode_tok_s"] for r in results if r["kind"] == "write"]
    ttft_vals = [r["ttft_ms"] for r in results]
    non_empty = sum(1 for r in results if r["content_chars"] > 0)
    peak_vram = max((s["mem_mib"] for s in samples), default=0.0)
    max_mem_mhz = max((s["mem_mhz"] for s in samples), default=0.0)
    peak_pw = max((s["power_w"] for s in samples), default=0.0)

    summary = {
        "arm": args.arm,
        "wall_s": wall_s,
        "decode_median_tok_s": round(statistics.median(dec_vals), 2),
        "decode_mean_tok_s": round(statistics.mean(dec_vals), 2),
        "decode_peak_tok_s": round(max(dec_vals), 2),
        "write_tok_s": round(statistics.median(write_vals), 2) if write_vals else 0.0,
        "ttft_median_ms": round(statistics.median(ttft_vals), 2),
        "pf_4k_tok_s": pf4["prefill_tok_s"],
        "pf_4k_tokens": pf4["prompt_tokens"],
        "pf_4k_nonce_hit": pf4["nonce_hit"],
        "pf_16k_tok_s": pf16["prefill_tok_s"],
        "pf_16k_tokens": pf16["prompt_tokens"],
        "pf_16k_nonce_hit": pf16["nonce_hit"],
        "dflash_accept_pct": round((d_acc_tok / d_draft_tok * 100.0) if d_draft_tok > 0 else 0.0, 2),
        "dflash_acc_per_round": round((d_acc_tok / d_rounds) if d_rounds > 0 else 0.0, 3),
        "dflash_tau_mean": dflash_tau_mean,
        "dflash_rounds": int(d_rounds),
        "non_empty_visible": f"{non_empty}/{len(results)}",
        "total_completion_tokens": sum(r["completion_tokens"] for r in results),
        "peak_vram_mib": round(peak_vram, 1),
        "peak_power_w": round(peak_pw, 1),
        "max_mem_mhz": int(max_mem_mhz),
        "prompts": results,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"SUMMARY [{args.arm}] dec_med={summary['decode_median_tok_s']} peak={summary['decode_peak_tok_s']} write={summary['write_tok_s']} pf4k={summary['pf_4k_tok_s']} pf16k={summary['pf_16k_tok_s']} acc={summary['dflash_accept_pct']}% vram_peak={summary['peak_vram_mib']} MiB vis={summary['non_empty_visible']}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
