"""
lora_merge_bench.py -- merge LoRA deltas into the cached bf16 base weights,
replacing each PEFT-wrapped Linear with a single plain bf16 nn.Linear (no LoRA
forward indirection). Mathematically: merged_W = W_base + scaling*(B@A),
computed in fp32 then cast to bf16 -- an approximation (bf16 rounding of the
SUM, vs the unmerged path's rounding of each matmul separately), not proven
free. Documented in classify_tool.py as deliberately avoided for this reason;
we validate with real ground truth before trusting it, same as every other
change today. Never edits classify_tool.py or any production file.

Usage:
  python latency_sim/lora_merge_bench.py --check --n 150        # logit/label diff vs unmerged, same kernel
  python latency_sim/lora_merge_bench.py --accuracy --n 200     # real ground-truth test-set accuracy, unmerged vs merged
  python latency_sim/lora_merge_bench.py --time --recordings recent_a,range_b,range_c,range_d   # real T_block if accuracy is clean
"""
from __future__ import annotations
import sys as _sys, pathlib as _pl  # repository bootstrap: put paths.py and all section folders on sys.path
_sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / 'paths.py').exists())))
import paths as _paths; _paths.add_to_sys_path()
import argparse, copy, json, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
import paths as _paths_cfg
from model_loading import load_with_attn, load_windows, DEFAULT_ADAPTER, MARKER, TIER  # noqa: E402


def merge_lora_into_base(model):
    """In-place: replace every LoRA-wrapped Linear with a plain bf16 Linear
    holding base_layer.weight + scaling*(lora_B@lora_A), computed in fp32.
    Returns the number of modules merged."""
    import torch

    n = 0
    for name, m in list(model.named_modules()):
        if not (hasattr(m, "lora_A") and hasattr(m, "lora_B") and hasattr(m, "base_layer")):
            continue
        adapter = "default"
        if adapter not in m.lora_A:
            continue
        A = m.lora_A[adapter].weight.data.float()      # (r, in)
        B = m.lora_B[adapter].weight.data.float()      # (out, r)
        scaling = m.scaling[adapter] if isinstance(m.scaling, dict) else m.scaling
        base_w = m.base_layer.weight.data.float()      # (out, in)
        merged = (base_w + scaling * (B @ A)).to(torch.bfloat16)

        lin = torch.nn.Linear(merged.shape[1], merged.shape[0],
                              bias=m.base_layer.bias is not None,
                              device=merged.device, dtype=torch.bfloat16)
        lin.weight = torch.nn.Parameter(merged, requires_grad=False)
        if m.base_layer.bias is not None:
            lin.bias = torch.nn.Parameter(m.base_layer.bias.data.to(torch.bfloat16), requires_grad=False)

        parent_name, child = name.rsplit(".", 1)
        setattr(model.get_submodule(parent_name), child, lin)
        n += 1
    import torch as _t
    _t.cuda.empty_cache()
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter-dir", default=DEFAULT_ADAPTER)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--accuracy", action="store_true")
    ap.add_argument("--time", action="store_true")
    ap.add_argument("--n", type=int, default=150)
    ap.add_argument("--recordings", default="recent_a,range_b,range_c,range_d")
    ap.add_argument("--limit-tips", type=int, default=0)
    a = ap.parse_args()

    import torch
    import classify_tool as ct
    from prompt_builder import build_context_routed

    store = None
    orig_build = ct._build_prompt_for_window

    def patched_build(window, live_mode, **kw):
        if kw.get("rag_context_block") is None:
            rag = build_context_routed(window, TIER, store=store) or None
            return orig_build(window, live_mode, rag_context_block=rag, rag_tier=TIER, splice_at_window_marker=True)
        return orig_build(window, live_mode, **kw)

    ct._build_prompt_for_window = patched_build

    if a.check:
        wins = [w for _, w in load_windows("recent_a")][: a.n]
        print(f"[check] {len(wins)} windows")

        tok, model = load_with_attn(ct, a.adapter_dir, "flash_attention_2")
        def vg(windows, prefix_cache):
            groups = {}
            for i, w in enumerate(windows):
                templ = ct._apply_chat_template(tok, patched_build(w, True))
                idx = templ.find("--- WINDOW:")
                key = templ[:idx] if idx >= 0 else ""
                groups.setdefault(key, []).append(i)
            out = [None] * len(windows)
            for key, idxs in groups.items():
                sub = [windows[i] for i in idxs]
                def prefix_fn(model_, tokenizer_, templated):
                    idx = templated[0].find("--- WINDOW:")
                    prefix_text = templated[0][:idx] if idx >= 0 else ""
                    if prefix_text not in prefix_cache:
                        pids = tokenizer_(prefix_text)["input_ids"]
                        with torch.no_grad():
                            o = model_(input_ids=torch.tensor([pids], device=model_.device), use_cache=True, logits_to_keep=1)
                        prefix_cache[prefix_text] = (pids, o.past_key_values)
                    return prefix_cache[prefix_text]
                ct._verdict_prefix_kv = prefix_fn
                res = ct.classify_verdicts_batch(sub, live_mode=True, max_rows=1, use_prefix_cache=True, priority=False)
                for i, r in zip(idxs, res):
                    out[i] = r
            return out

        cache_before = {}
        before = vg(wins, cache_before)
        n_merged = merge_lora_into_base(model)
        print(f"[check] merged {n_merged} LoRA modules")
        cache_after = {}
        after = vg(wins, cache_after)

        label_diffs = sum(1 for x, y in zip(before, after) if x["label"] != y["label"])
        p_diffs = [abs((x["p_label"] or 0) - (y["p_label"] or 0)) for x, y in zip(before, after) if x["p_label"] is not None and y["p_label"] is not None]
        print(f"[check] label diffs: {label_diffs}/{len(wins)}")
        print(f"[check] p_label max abs diff: {max(p_diffs):.5f}  mean: {sum(p_diffs)/len(p_diffs):.6f}" if p_diffs else "n/a")

    if a.accuracy:
        test = json.loads(_paths_cfg.TEST_FILE.read_text())
        import random
        rnd = random.Random(0)
        sample = rnd.sample(test, min(a.n, len(test)))
        gold = [str(w["label"]) for w in sample]

        def stripped(w):
            d = json.loads(json.dumps(w))
            for tx in d.get("transactions") or []:
                tx.pop("role", None)
            return d
        prepared = [stripped(w) for w in sample]

        tok, model = load_with_attn(ct, a.adapter_dir, "flash_attention_2")
        res_before = ct.classify_verdicts_batch(prepared, live_mode=True, max_rows=1, use_prefix_cache=False, priority=False)
        preds_before = [r["label"] for r in res_before]
        acc_before = sum(1 for g, p in zip(gold, preds_before) if g == p) / len(gold)
        print(f"[UNMERGED] accuracy: {sum(1 for g,p in zip(gold,preds_before) if g==p)}/{len(gold)} = {acc_before:.3f}")

        n_merged = merge_lora_into_base(model)
        print(f"[accuracy] merged {n_merged} LoRA modules")
        res_after = ct.classify_verdicts_batch(prepared, live_mode=True, max_rows=1, use_prefix_cache=False, priority=False)
        preds_after = [r["label"] for r in res_after]
        acc_after = sum(1 for g, p in zip(gold, preds_after) if g == p) / len(gold)
        print(f"[MERGED]   accuracy: {sum(1 for g,p in zip(gold,preds_after) if g==p)}/{len(gold)} = {acc_after:.3f}")

        diffs = [(i, gold[i], preds_before[i], preds_after[i]) for i in range(len(gold)) if preds_before[i] != preds_after[i]]
        print(f"[ACCURACY] predictions changed: {len(diffs)}/{len(gold)}")
        from collections import Counter
        print(f"[ACCURACY] label distribution in sample: {dict(Counter(gold))}")
        for i, g, b, af in diffs:
            tag = "IMPROVED" if b != g and af == g else ("REGRESSED" if b == g and af != g else "neutral")
            print(f"  window {i}: gold={g} before={b} after={af}  [{tag}]")

        (_paths_cfg.RESULTS / "lora_merge_accuracy.json").write_text(json.dumps({
            "n": len(gold), "acc_before": acc_before, "acc_after": acc_after,
            "gold": gold, "preds_before": preds_before, "preds_after": preds_after}, indent=1))

    if a.time:
        tok, model = load_with_attn(ct, a.adapter_dir, "flash_attention_2")
        n_merged = merge_lora_into_base(model)
        print(f"[time] merged {n_merged} LoRA modules")
        cache = {}

        def vg(windows):
            groups = {}
            for i, w in enumerate(windows):
                templ = ct._apply_chat_template(tok, patched_build(w, True))
                idx = templ.find("--- WINDOW:")
                key = templ[:idx] if idx >= 0 else ""
                groups.setdefault(key, []).append(i)
            out = [None] * len(windows)
            for key, idxs in groups.items():
                sub = [windows[i] for i in idxs]
                def prefix_fn(model_, tokenizer_, templated):
                    idx = templated[0].find("--- WINDOW:")
                    prefix_text = templated[0][:idx] if idx >= 0 else ""
                    if prefix_text not in cache:
                        pids = tokenizer_(prefix_text)["input_ids"]
                        with torch.no_grad():
                            o = model_(input_ids=torch.tensor([pids], device=model_.device), use_cache=True, logits_to_keep=1)
                        cache[prefix_text] = (pids, o.past_key_values)
                    return cache[prefix_text]
                ct._verdict_prefix_kv = prefix_fn
                res = ct.classify_verdicts_batch(sub, live_mode=True, max_rows=1, use_prefix_cache=True, priority=False)
                for i, r in zip(idxs, res):
                    out[i] = r
            return out

        rows = []
        for name in a.recordings.split(","):
            by_tip = {}
            for t, w in load_windows(name):
                by_tip.setdefault(t, []).append(w)
            tips = sorted(by_tip)[1:]
            if a.limit_tips:
                tips = tips[: a.limit_tips]
            for t in tips:
                wins = by_tip[t]
                if not wins:
                    continue
                torch.cuda.synchronize(); t0 = time.perf_counter()
                vg(wins)
                torch.cuda.synchronize(); dt = time.perf_counter() - t0
                rows.append({"recording": name, "tip": t, "n_new": len(wins), "verdict_s": round(dt, 3)})
                print(f"[{name}] tip {t}: n={len(wins)} verdict={dt:.2f}s")
        vals = [r["verdict_s"] for r in rows]
        vals_sorted = sorted(vals)
        p95 = vals_sorted[int(round(0.95 * (len(vals_sorted) - 1)))]
        import statistics as st
        summ = {"n": len(vals), "mean": round(st.mean(vals), 2), "median": round(st.median(vals), 2),
                "p95": round(p95, 2), "max": round(max(vals), 2),
                "frac_le_12s": round(sum(v <= 12 for v in vals) / len(vals), 3),
                "s_per_window": round(sum(vals) / sum(r["n_new"] for r in rows), 4)}
        print("SUMMARY (LoRA merged, per-context-group prefix cache, batch=1):", summ)
        (_paths_cfg.RESULTS / "lora_merge_time.json").write_text(json.dumps({"summary": summ, "per_tip": rows}, indent=1))


if __name__ == "__main__":
    main()
