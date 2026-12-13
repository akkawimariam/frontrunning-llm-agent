"""Labelled windows through the DEPLOYED path (Section 4.4.3; GPU): the fast path of agent/realtime.py on the validation or
test windows, or on any other window file.

Prompt = tier 3 with the six retained rule texts and worked examples from the training windows (max 17,920 tokens).
Model = adapter merged into the base weights, with the speed-up measures of the live pipeline (fixed opening drafted, stop
at the label, shared prefix cached, compiled model); if the fast path gives no label, an exact label-stop generation runs on
the same token ids. Options:
  --split       cache the prefix up to the worked examples (deployed setting; prompt unchanged)
  --cap K       prefix-cache cap (default 8, as deployed)
  --input FILE  window file (json list), default = validation windows
  --ids FILE    only these window_ids (json list)
  --once        refuse to overwrite an existing raw output (used for the single test run)
  --batch K     batched forward over windows with the same prefix (not used by the deployed agent)
Writes OUT_DIR/<tag>_raw.jsonl ({window_id, true, pred, path, verdict_s, n_ids}) and <tag>_run.json; score with
evaluation/deployed_path_scores.py.

paper runs: deployed_path_run.py val_deployed  work/model_outputs --split --cap 8
            deployed_path_run.py test_deployed work/model_outputs --split --cap 8 --once --input data/training_windows/test_raft.json"""
import sys as _sys, pathlib as _pl  # repository bootstrap: put paths.py and all section folders on sys.path
_sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / 'paths.py').exists())))
import paths as _paths; _paths.add_to_sys_path()
import json, os, sys, time, argparse
from pathlib import Path
os.environ["CLEAN_LOOP_RULES"] = str(_paths.RULE_TEXTS_FINAL)
os.environ["CLEAN_LOOP_EXAMPLES"] = str(_paths.RULE_EXAMPLES_EMPTY)
os.environ["GUARD_RULES"] = str(_paths.GUARD_RULES_FINAL)
ap = argparse.ArgumentParser(); ap.add_argument("tag"); ap.add_argument("out_dir")
ap.add_argument("--split", action="store_true");
ap.add_argument("--batch", type=int, default=1); ap.add_argument("--cap", type=int, default=8)
ap.add_argument("--ids"); ap.add_argument("--no-sort", action="store_true")
ap.add_argument("--input", help="window file (json list); default = validation windows")
ap.add_argument("--once", action="store_true", help="refuse to run if OUT_DIR/<tag>_raw.jsonl already exists (single test run)")
a = ap.parse_args()
out_dir = Path(a.out_dir).resolve(); out_dir.mkdir(parents=True, exist_ok=True)
a.ids = str(Path(a.ids).resolve()) if a.ids else None; a.input = str(Path(a.input).resolve()) if a.input else None
if a.once and (out_dir / f"{a.tag}_raw.jsonl").exists():
    sys.exit(f"--once: {out_dir / (a.tag + '_raw.jsonl')} already exists; not running again")
import realtime  # noqa: E402
import ref_live as RL  # noqa: E402
from model_verdict import real_verdict_fn  # noqa: E402
real_verdict_fn(RL.ADAPTER, 2, 512, lora_merge=True, lessons_placement="before_response", lessons_style="worked_example")
import classify_tool as ct, torch, numpy as np  # noqa: E402
import lesson_store as ls  # noqa: E402
from fastpath import FastVerdict, MARKER  # noqa: E402
from raft_format_prompt_routed import make_raft_format_prompt_routed  # noqa: E402
from target_format import normalize_label  # noqa: E402
model, tok = ct._MODEL_CACHE["model"], ct._MODEL_CACHE["tokenizer"]
fv = FastVerdict(ct, model, tok, RL.REF_KW, delta=0.0, max_steps=150, early_digit=True, prose_label=True, spec_templates=True,
                 fast_argmax=True, lcp_reuse=True, quote_rule=True, compile=True, max_prefixes=a.cap)
fx = {"split_examples": a.split}
fp = make_raft_format_prompt_routed(tier_override=3, store_path=str(_paths.EXAMPLE_STORE))
rows = json.load(open(a.input or _paths.VAL_FILE, encoding="utf-8"))
if a.ids:
    keep = set(json.load(open(a.ids))); rows = [w for w in rows if w["window_id"] in keep]

# ---- CPU: prompts + ids (as the live producer: one tokenizer call, truncation at 17,920) ----
t_cpu = time.time(); items = []
texts = [tok.apply_chat_template([{"role": "user", "content": fp(w, max_normal_transactions=None)}], tokenize=False,
                                 add_generation_prompt=True) for w in rows]
ids_all = tok(texts, truncation=True, max_length=17920)["input_ids"]
for w, t, ids in zip(rows, texts, ids_all):
    items.append((realtime._prefix_text(t, MARKER, fx), list(ids), w))
if not a.no_sort:                                   # live producer order with --lcp: (prefix, ids)
    items.sort(key=lambda it: (it[0], it[1]))
cpu_s = time.time() - t_cpu
print(f"[val] {len(items)} windows, prompts in {cpu_s:.0f}s, distinct prefixes {len({it[0] for it in items})}", flush=True)

# ---- compile warm-up (as in the live pipeline, before the clock) ----
_pt = items[0][0]; _pid = fv._prefix(_pt)[0]
for _n in (60, 400, 1500, 4000):
    fv.verdict(None, prepared=(_pt + MARKER, list(_pid) + [220] * _n))
fv.last_suffix.clear(); torch.cuda.synchronize()


def exact(ids):
    inp = {"input_ids": torch.tensor([ids], device=model.device)}
    inp["attention_mask"] = torch.ones_like(inp["input_ids"])
    gen = ct._generate_preemptible(model, tok, inp, 512, stop_after_label=True)
    raw = tok.decode(gen[0][len(ids):], skip_special_tokens=True).strip()
    m = ct._LABEL_DONE_RE.search(raw or "")
    return (str(ls._normalize_label(m.group(1))) if m else "parse_fail"), "exact"


out = open(out_dir / f"{a.tag}_raw.jsonl", "w", encoding="utf-8")
t0 = time.time(); n_model = 0; paths = {}
i = 0
while i < len(items):
    ptext, ids, w = items[i]
    rec = []
    if len(ids) >= 17920:
        rec.append((w, "parse_fail", "truncated", 0.0, len(ids))); i += 1
    elif a.batch > 1:
        grp = [(ptext, ids, w)]; j = i + 1
        while len(grp) < a.batch and j < len(items) and items[j][0] == ptext \
                and len(items[j][1]) < 17920:
            grp.append(items[j]); j += 1
        tb = time.time()
        rs = fv.verdict_batch([(ptext + MARKER, g[1]) for g in grp]) if len(grp) > 1 else [None]
        dt = (time.time() - tb) / len(grp)
        for (p2, ids2, w2), r2 in zip(grp, rs):
            if r2 is not None:
                rec.append((w2, str(ls._normalize_label(r2["label"])), "batched", dt, len(ids2))); continue
            tv = time.time(); r2 = fv.verdict(None, prepared=(p2 + MARKER, ids2))
            lab, path = (str(ls._normalize_label(r2["label"])), "fast") if r2 is not None else exact(ids2)
            rec.append((w2, lab, path, time.time() - tv, len(ids2)))
        i = j
    else:
        tv = time.time(); r = fv.verdict(None, prepared=(ptext + MARKER, ids))
        lab, path = (str(ls._normalize_label(r["label"])), "fast") if r is not None else exact(ids)
        rec.append((w, lab, path, time.time() - tv, len(ids))); i += 1
    for w_, lab, path, vs, n in rec:
        try:
            pred = str(normalize_label(lab))
        except Exception:
            pred = "<INVALID>"
        n_model += path != "truncated"; paths[path] = paths.get(path, 0) + 1
        out.write(json.dumps({"window_id": w_["window_id"], "true": str(normalize_label(w_.get("label"))), "pred": pred,
                              "path": path, "verdict_s": round(vs, 4), "n_ids": n}) + "\n")
    if i % 200 < len(rec):
        out.flush(); print(f"[val] {i}/{len(items)} {time.time() - t0:.0f}s mem {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB", flush=True)
out.close(); torch.cuda.synchronize(); gpu_s = time.time() - t0
res = {"tag": a.tag, "options": vars(a), "windows": len(items), "model_calls": n_model, "paths": paths, "gpu_s": round(gpu_s, 1),
       "s_per_window": gpu_s / max(1, len(items)), "cpu_prompt_s": round(cpu_s, 1),
       "distinct_prefixes": len({it[0] for it in items}), "prefix_evictions": fv.stats.get("evicted", 0),
       "fallback_reasons": fv.stats.get("fallback"), "gpu_mem_peak_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2)}
json.dump(res, open(out_dir / f"{a.tag}_run.json", "w"), indent=1)
print(json.dumps(res), flush=True)
