"""Final scoring (CPU) of the real GPU full-test run of the final system.
usage: python final_score.py <raw_jsonl from eval_routed_tiers with final RAG rules>
System = v23 (+ final learned RAG rules, already in the raw run) -> L6/L7 log tool -> all guard rules.
Reports acc / macro-F1 / per-label recall for: v23 alone (original baseline run), final run raw, + log tool, + guard;
and McNemar exact test (paired, same 2280 windows) final system vs v23 alone and vs v23 + log tool (cycle-0 baseline)."""
import sys as _sys, pathlib as _pl  # repository bootstrap: put paths.py and all section folders on sys.path
_sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / 'paths.py').exists())))
import paths as _paths; _paths.add_to_sys_path()
import json, sys, collections, math
from pathlib import Path
HERE = _paths.RESULTS
import log_tool as l67_tool, guard_rules as guard

test = {w["window_id"]: w for w in json.load(open(_paths.TEST_FILE))}
strip = lambda w: {"transactions": [{k: v for k, v in t.items() if k != "role"} for t in w["transactions"]]}
rec = l67_tool.load_cache([_paths.TEST_RECEIPTS, _paths.VAL_RECEIPTS])


def load(p):
    return {r["window_id"]: (str(r["true"]), str(r["pred"])) for r in map(json.loads, open(p))}


base = load(_paths.V23_TEST_TIER2)
fin = load(sys.argv[1])
assert set(fin) == set(base), f"final run covers {len(fin)} windows, expected {len(base)}"
need = [t["hash"] for wid, (_, p) in fin.items() if p in ("6", "7") for t in test[wid]["transactions"]]
print("receipt fetch failed:", l67_tool.fetch(need, rec)); guard.reload_receipts()
rules = guard.load_rules()


def system(pred, wid, use_log=True, use_guard=True):
    w = test[wid]
    if use_log and pred in ("6", "7"):
        pred = l67_tool.decide(w, rec)[0] or pred
    if use_guard:
        pred = guard.apply(strip(w), pred, rules)[0]
    return pred


def score(pairs):
    labs = sorted({t for t, _ in pairs}); f1 = {}; rc = {}
    for l in labs:
        tp = sum(t == l and p == l for t, p in pairs); fp = sum(t != l and p == l for t, p in pairs); fn = sum(t == l and p != l for t, p in pairs)
        pr = tp / (tp + fp) if tp + fp else 0; r = tp / (tp + fn) if tp + fn else 0
        f1[l] = 2 * pr * r / (pr + r) if pr + r else 0; rc[l] = round(r, 3)
    return {"acc": round(sum(t == p for t, p in pairs) / len(pairs), 4), "macro_f1": round(sum(f1.values()) / len(f1), 4), "recall": rc}


def mcnemar(a, b):
    """exact two-sided McNemar on paired correctness dicts"""
    n01 = sum(1 for k in a if a[k] and not b[k]); n10 = sum(1 for k in a if b[k] and not a[k]); n = n01 + n10
    p = min(1.0, 2 * sum(math.comb(n, i) for i in range(0, min(n01, n10) + 1)) / 2 ** n) if n else 1.0
    return {"only_old_correct": n01, "only_new_correct": n10, "p_value": p}


ids = sorted(base)
variants = {
    "v23 alone (original run)": {i: base[i][1] for i in ids},
    "v23 + log tool (cycle-0 baseline)": {i: system(base[i][1], i, True, False) for i in ids},
    "final run raw (v23 + learned RAG rules)": {i: fin[i][1] for i in ids},
    "final run + log tool": {i: system(fin[i][1], i, True, False) for i in ids},
    "FINAL SYSTEM (+ log tool + guard rules)": {i: system(fin[i][1], i, True, True) for i in ids},
}
out = {}
for name, pred in variants.items():
    out[name] = score([(base[i][0], pred[i]) for i in ids]); print(f"{name:42s} {out[name]}")
corr = {name: {i: base[i][0] == pred[i] for i in ids} for name, pred in variants.items()}
F = "FINAL SYSTEM (+ log tool + guard rules)"
out["mcnemar_vs_v23"] = mcnemar(corr["v23 alone (original run)"], corr[F])
out["mcnemar_vs_cycle0"] = mcnemar(corr["v23 + log tool (cycle-0 baseline)"], corr[F])
print("McNemar final vs v23:", out["mcnemar_vs_v23"]); print("McNemar final vs cycle-0 baseline:", out["mcnemar_vs_cycle0"])
json.dump(out, open(HERE / "final_results.json", "w"), indent=1)
