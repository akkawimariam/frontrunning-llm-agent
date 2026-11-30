"""
sdpa_bench.py -- test attn_implementation="sdpa" vs the current "flash_attention_2"
for the verdict stage (grouped prefix cache, tier1). Loads a SECOND model instance
with sdpa (classify_tool.py itself is never edited -- this only writes into its
module-level cache the same way load_classifier() does, so classify_verdicts_batch
picks it up transparently).

Step 1 (fast): validate label agreement on 150 windows, flash-attn2 vs sdpa, both
under the SAME grouped-prefix-cache code path used in context_cache_bench.py.
Step 2 (only if step 1 passes): time sdpa on the full 236-tip x 4-range set,
directly comparable to ctxcache_time_sweep.json's cfg=1:0 flash-attn2 result (mean 17.63s).

Usage:
  python latency_sim/sdpa_bench.py --validate --n 150
  python latency_sim/sdpa_bench.py --time --recordings recent_a,range_b,range_c,range_d
"""

from __future__ import annotations
import sys as _sys, pathlib as _pl  # repository bootstrap: put paths.py and all section folders on sys.path
_sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / 'paths.py').exists())))
import paths as _paths; _paths.add_to_sys_path()

import argparse
import hashlib
import json
import statistics as st
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
import paths as _paths_cfg

DEFAULT_ADAPTER = str(_paths_cfg.ADAPTER)
MARKER = "--- WINDOW:"
TIER = 1


def load_with_attn(ct, adapter_dir, attn_impl):
    """Mirrors classify_tool.load_classifier() exactly, except attn_implementation
    and force_reload=True (always reloads fresh -- needed to switch kernels)."""
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
    from peft import PeftModel

    print(f"[sdpa_bench] loading with attn_implementation={attn_impl!r} ...")
    tokenizer = AutoTokenizer.from_pretrained(adapter_dir)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True,
    )
    base_model = AutoModelForCausalLM.from_pretrained(
        ct.BASE_MODEL_ID, quantization_config=bnb_config, device_map={"": 0},
        attn_implementation=attn_impl,
    )
    model = PeftModel.from_pretrained(base_model, adapter_dir)
    model.eval()
    import os
    if os.environ.get("RKW_BF16_BASE_CACHE", "1") != "0":
        ct._cache_dequantized_base(model)
    model.config.use_cache = True
    model.base_model.config.use_cache = True
    ct._MODEL_CACHE["tokenizer"] = tokenizer
    ct._MODEL_CACHE["model"] = model
    ct._MODEL_CACHE["adapter_dir"] = adapter_dir + f"::{attn_impl}"   # force cache miss on switch-back
    ct._VERDICT_STATE.update(prefix_text=None, prefix_ids=None, prefix_kv=None)
    return tokenizer, model


def window_id(w):
    hs = sorted((tx.get("hash") or "").lower() for tx in (w.get("transactions") or []) if isinstance(tx, dict))
    return hashlib.sha1("|".join(hs).encode()).hexdigest()[:16]


def load_windows(name):
    out = []
    with open(_paths_cfg.RECORDINGS / f"{name}.windows.jsonl", encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            out.append((d["tip"], d["window"]))
    return out


def make_grouped_verdict(ct, tok, patched_build, prefix_cache):
    import torch

    def grouped_prefix_kv(model_, tokenizer_, templated):
        idx = templated[0].find(MARKER)
        if idx < 0:
            return None, None
        prefix_text = templated[0][:idx]
        if prefix_text not in prefix_cache:
            pids = tokenizer_(prefix_text)["input_ids"]
            with torch.no_grad():
                out = model_(input_ids=torch.tensor([pids], device=model_.device), use_cache=True, logits_to_keep=1)
            prefix_cache[prefix_text] = (pids, out.past_key_values)
        return prefix_cache[prefix_text]

    ct._verdict_prefix_kv = grouped_prefix_kv

    def verdict_grouped(windows):
        groups = {}
        for i, w in enumerate(windows):
            prompt = patched_build(w, True)
            templ = ct._apply_chat_template(tok, prompt)
            idx = templ.find(MARKER)
            key = templ[:idx] if idx >= 0 else ""
            groups.setdefault(key, []).append(i)
        out = [None] * len(windows)
        for key, idxs in groups.items():
            sub = [windows[i] for i in idxs]
            res = ct.classify_verdicts_batch(sub, live_mode=True, max_rows=1, token_budget=0,
                                             use_prefix_cache=True, priority=False)
            for i, r in zip(idxs, res):
                out[i] = r
        return out, len(groups)

    return verdict_grouped


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter-dir", default=DEFAULT_ADAPTER)
    ap.add_argument("--validate", action="store_true")
    ap.add_argument("--time", action="store_true")
    ap.add_argument("--n", type=int, default=150)
    ap.add_argument("--kernel", default="flash_attention_2", choices=["flash_attention_2", "sdpa"])
    ap.add_argument("--recordings", default="recent_a,range_b,range_c,range_d")
    a = ap.parse_args()

    import torch
    import classify_tool as ct
    from prompt_builder import build_context_routed

    store = None
    orig_build = ct._build_prompt_for_window

    def patched_build(window, live_mode, rag_context_block=None, rag_tier=None,
                      request_self_flag=False, splice_at_window_marker=False):
        if rag_context_block is None:
            rag_context_block = build_context_routed(window, TIER, store=store) or None
            rag_tier, splice_at_window_marker = TIER, True
        return orig_build(window, live_mode, rag_context_block=rag_context_block, rag_tier=rag_tier,
                          request_self_flag=request_self_flag, splice_at_window_marker=splice_at_window_marker)

    ct._build_prompt_for_window = patched_build

    if a.validate:
        wins = [w for _, w in load_windows("recent_a")][: a.n]
        print(f"[validate] {len(wins)} windows, kernel={a.kernel}")
        tok, model = load_with_attn(ct, a.adapter_dir, a.kernel)
        print("GPU mem after load (GiB):", round(torch.cuda.memory_allocated() / 2**30, 2))
        cache = {}
        vg = make_grouped_verdict(ct, tok, patched_build, cache)
        # untimed warm-up (builds this run's KV cache groups) -- excluded from the timed number
        vg(wins[:8])
        torch.cuda.synchronize(); t0 = time.perf_counter()
        res, ngroups = vg(wins)
        torch.cuda.synchronize(); dt = time.perf_counter() - t0
        print(f"{a.kernel}: groups={ngroups} time={dt:.2f}s ({dt/len(wins):.4f} s/window)")
        (_paths_cfg.RESULTS / f"sdpa_validate_{a.kernel}.json").write_text(json.dumps({
            "kernel": a.kernel, "n": len(wins), "time_s": round(dt, 3),
            "labels": [r["label"] for r in res], "p_labels": [r["p_label"] for r in res]}, indent=1))

    if a.time:
        tok, model = load_with_attn(ct, a.adapter_dir, "sdpa")
        cache = {}
        vg = make_grouped_verdict(ct, tok, patched_build, cache)
        rows = []
        for name in a.recordings.split(","):
            by_tip = {}
            for t, w in load_windows(name):
                by_tip.setdefault(t, []).append(w)
            tips = sorted(by_tip)
            for t in tips[1:]:
                wins = by_tip[t]
                if not wins:
                    continue
                torch.cuda.synchronize(); t0 = time.perf_counter()
                _, ngroups = vg(wins)
                torch.cuda.synchronize(); dt = time.perf_counter() - t0
                rows.append({"recording": name, "tip": t, "n_new": len(wins), "n_groups": ngroups, "verdict_s": round(dt, 3)})
                print(f"[sdpa {name}] tip {t}: n={len(wins)} groups={ngroups} verdict={dt:.2f}s")
        vals = [r["verdict_s"] for r in rows]
        vals_sorted = sorted(vals)
        p95 = vals_sorted[int(round(0.95 * (len(vals_sorted) - 1)))]
        summ = {"n": len(vals), "mean": round(st.mean(vals), 2), "median": round(st.median(vals), 2),
                "p95": round(p95, 2), "max": round(max(vals), 2), "frac_le_12s": round(sum(v <= 12 for v in vals) / len(vals), 3),
                "s_per_window": round(sum(vals) / sum(r["n_new"] for r in rows), 4)}
        print("SUMMARY (sdpa, grouped prefix cache, max_rows=1):", summ)
        (_paths_cfg.RESULTS / "sdpa_time.json").write_text(json.dumps({"summary": summ, "per_tip": rows}, indent=1))


if __name__ == "__main__":
    main()
