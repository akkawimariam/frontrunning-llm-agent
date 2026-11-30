"""eval_fast.py (OPTION 2) -- full-test accuracy through the DEPLOYED fast path, optionally with an input transform.

Prompts: exactly as the final full test (raft_format_prompt_routed tier 2 + learned RAG rules, max_normal_transactions=None,
same chat template). Model: merged v23 as deployed. Label: fast path (prefix cache + draft + greedy, no certification).
Transforms (runtime patch of prompt_format.format_transaction, never touches files; from latency_sim/dual_compression_validate_large.py):
  base  : none
  C     : token_transfers schema compaction (drop tokenType=="ERC20", isNativeTransfer==False; rawContract.address -> token)
  D     : drop tx hash
  E     : C + D
  S     : drop status when == 1
  ES    : E + S
Writes results/eval_fast_<cond>_raw.jsonl (window_id,true,pred). Score with score_fast.py.
usage: eval_fast.py <cond> [limit]"""
import sys as _sys, pathlib as _pl  # repository bootstrap: put paths.py and all section folders on sys.path
_sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / 'paths.py').exists())))
import paths as _paths; _paths.add_to_sys_path()
import json, os, sys, time
from pathlib import Path
HERE = Path(__file__).resolve().parent
os.environ["CLEAN_LOOP_RULES"] = str(_paths.RULE_TEXTS_REPLAY); os.environ["CLEAN_LOOP_EXAMPLES"] = str(_paths.RULE_EXAMPLES_EMPTY)
cond = sys.argv[1]; SUB = len(sys.argv) > 2 and sys.argv[2] == "sub"; limit = None if SUB else (int(sys.argv[2]) if len(sys.argv) > 2 else None)
os.chdir(_paths.WORK)                                                   # the final eval ran from 9- llm model training

import prompt_format as pf
from raft_format_prompt_routed import make_raft_format_prompt_routed
from target_format import normalize_label
_orig_fmt = pf.format_transaction


def compact_transfer(tr):
    tr = dict(tr)
    if tr.get("tokenType") == "ERC20":
        tr.pop("tokenType", None)
    if tr.get("isNativeTransfer") is False:
        tr.pop("isNativeTransfer", None)
    rc = tr.pop("rawContract", None)
    if isinstance(rc, dict) and "address" in rc and "token" not in tr:
        tr["token"] = rc["address"]
    return tr


import re as _re
_ADDR = _re.compile(r"0x[0-9a-fA-F]{40}(?![0-9a-fA-F])")


def shorten_addrs(obj):
    """A: every 20-byte address -> lowercase first 8 + last 4 hex ('0xc02aaa39_6cc2')."""
    if isinstance(obj, str):
        return _ADDR.sub(lambda m: "0x" + m.group(0)[2:10].lower() + "_" + m.group(0)[-4:].lower(), obj)
    if isinstance(obj, dict):
        return {k: shorten_addrs(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [shorten_addrs(v) for v in obj]
    return obj


# condition letters: C compaction, D drop hash, S drop status==1, L lowercase tx from/to, A shorten addresses
FLAGS = {"base": "", "E": "CD", "ES": "CDS"}.get(cond, cond)


def fmt(tx, *a, **k):
    c = _orig_fmt(tx, *a, **k)
    if "C" in FLAGS and isinstance(c.get("token_transfers"), list):
        c["token_transfers"] = [compact_transfer(t) if isinstance(t, dict) and "from" in t else t for t in c["token_transfers"]]
    if "D" in FLAGS:
        c.pop("hash", None)
    if "S" in FLAGS and c.get("status") == 1:
        c.pop("status", None)
    if "L" in FLAGS:
        for f in ("from", "to"):
            if isinstance(c.get(f), str):
                c[f] = c[f].lower()
    if "A" in FLAGS:
        c = shorten_addrs(c)
    return c


pf.format_transaction = fmt
fp = make_raft_format_prompt_routed(tier_override=2)
rows = json.load(open(_paths.TEST_FILE, encoding="utf-8"))[:limit]
if SUB:                                                      # screening subset: up to 80 windows per label, fixed seed
    import random, collections
    by = collections.defaultdict(list)
    for w in rows:
        by[str(normalize_label(w.get("label")))].append(w)
    rnd = random.Random(7); rows = []
    for lab in sorted(by):
        ws = by[lab][:]; rnd.shuffle(ws); rows += ws[:80]

from model_verdict import real_verdict_fn
real_verdict_fn("full_scale_output_v23_final_adapter", 2, 512, lora_merge=True)
import classify_tool as ct, torch
from fastpath import FastVerdict, LABEL_DONE
model, tok = ct._MODEL_CACHE["model"], ct._MODEL_CACHE["tokenizer"]


class EvalVerdict(FastVerdict):
    def templated(self, w):
        prompt = fp(w, max_normal_transactions=None)
        return tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True)


fv = EvalVerdict(ct, model, tok, {"live_mode": False, "routed_context_tier": 2, "lessons_placement": "before_window"},
                 delta=0.0, max_steps=150, **({"early_digit": True, "prose_label": True, "spec_templates": True,
                                                 "fast_argmax": os.environ.get("FAST_ALL") == "1", "quote_rule": os.environ.get("FAST_ALL") == "1",
                                                 "compile": os.environ.get("FAST_COMPILE") == "1"}
                                              if os.environ.get("FAST_LEVERS") == "1" else {}))
_tag = cond + ("L" if os.environ.get("FAST_LEVERS") == "1" else "") + ("A" if os.environ.get("FAST_ALL") == "1" else "") + ("C" if os.environ.get("FAST_COMPILE") == "1" else "")       # e.g. baseL = no cut, deployed levers 3/4 + drafting
out = _paths.REALTIME / (f"eval_fast_{_tag}_sub_raw.jsonl" if SUB else f"eval_fast_{_tag}_raw.jsonl")
done = set()
if out.exists():
    done = {json.loads(l)["window_id"] for l in open(out, encoding="utf-8")}
f = open(out, "a", encoding="utf-8"); t0 = time.time(); ntok = 0; nfb = 0
for i, w in enumerate(rows):
    if w.get("window_id") in done:
        continue
    if torch.cuda.memory_reserved() > 16 * 2**30:            # memory watchdog: never let the card spill to system RAM
        torch.cuda.empty_cache()
    t, ids = fv.prepare(w); ntok += len(ids)
    r = fv.verdict(w)
    if r is None:                                             # rare: no label within 150 steps -> plain greedy generate
        nfb += 1
        enc = tok([t], return_tensors="pt").to(model.device)
        with torch.no_grad():
            g = model.generate(**enc, max_new_tokens=200, do_sample=False, pad_token_id=tok.pad_token_id)
        txt = tok.decode(g[0, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        m = LABEL_DONE.search(txt); lab = m.group(1) if m else None
    else:
        lab = r["label"]
    try:
        pred = str(normalize_label(lab)) if lab is not None else "<INVALID>"
    except Exception:
        pred = "<INVALID>"
    f.write(json.dumps({"window_id": w.get("window_id"), "true": str(normalize_label(w.get("label"))), "pred": pred}) + "\n")
    if i % 200 == 0:
        f.flush(); print(f"[{cond}] {i}/{len(rows)} {time.time() - t0:.0f}s reserved {torch.cuda.memory_reserved() / 2**30:.1f} GiB", flush=True)
f.close()
print(json.dumps({"cond": cond, "windows": len(rows), "prompt_tokens_mean": round(ntok / max(1, len(rows) - len(done))),
                  "fallback_generate": nfb, "seconds": round(time.time() - t0)}), flush=True)
