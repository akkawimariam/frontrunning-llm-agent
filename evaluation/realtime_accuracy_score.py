"""score_fast.py -- same scoring as loop_v3/final_score.py (log tool + guard on the model label), but writes ONLY to
live_ref/results/score_fast_<cond>.json (never touches final_results.json).
Compares a fast-path run against the FINAL full-test run (0.9425): accuracy, macro-F1, per-label recall, paired McNemar.
usage: score_fast.py <cond> [<cond> ...]"""
import sys as _sys, pathlib as _pl  # repository bootstrap: put paths.py and all section folders on sys.path
_sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / 'paths.py').exists())))
import paths as _paths; _paths.add_to_sys_path()
import json, sys, math
from pathlib import Path
HERE = Path(__file__).resolve().parent
import log_tool as l67_tool, guard_rules as guard

test = {w["window_id"]: w for w in json.load(open(_paths.TEST_FILE))}
strip = lambda w: {"transactions": [{k: v for k, v in t.items() if k != "role"} for t in w["transactions"]]}
rec = l67_tool.load_cache([_paths.TEST_RECEIPTS, _paths.VAL_RECEIPTS])
rules = guard.load_rules()
load = lambda p: {r["window_id"]: (str(r["true"]), str(r["pred"])) for r in map(json.loads, open(p))}


def system(pred, wid):
    w = test[wid]
    if pred in ("6", "7"):
        pred = l67_tool.decide(w, rec)[0] or pred
    return guard.apply(strip(w), pred, rules)[0]


def score(pairs):
    labs = sorted({t for t, _ in pairs}); f1 = {}; rc = {}
    for l in labs:
        tp = sum(t == l and p == l for t, p in pairs); fp = sum(t != l and p == l for t, p in pairs); fn = sum(t == l and p != l for t, p in pairs)
        pr = tp / (tp + fp) if tp + fp else 0; r = tp / (tp + fn) if tp + fn else 0
        f1[l] = 2 * pr * r / (pr + r) if pr + r else 0; rc[l] = round(r, 3)
    return {"acc": round(sum(t == p for t, p in pairs) / len(pairs), 4), "macro_f1": round(sum(f1.values()) / len(f1), 4), "recall": rc}


def mcnemar(a, b):
    n01 = sum(1 for k in a if a[k] and not b[k]); n10 = sum(1 for k in a if b[k] and not a[k]); n = n01 + n10
    p = min(1.0, 2 * sum(math.comb(n, i) for i in range(0, min(n01, n10) + 1)) / 2 ** n) if n else 1.0
    return {"only_final_correct": n01, "only_new_correct": n10, "p_value": round(p, 4)}


final = load(_paths.FINAL_REPLAY_TEST_TIER2)
ids = sorted(final)
runs = {c: load(_paths.REALTIME / f"eval_fast_{c}_raw.jsonl") for c in sys.argv[1:]}
base_run = load(_paths.REALTIME / "eval_fast_base_raw.jsonl") if (_paths.REALTIME / "eval_fast_base_raw.jsonl").exists() else None
need = [t["hash"] for r in [final] + list(runs.values()) for wid, (_, p) in r.items() if p in ("6", "7") for t in test[wid]["transactions"]]
print("receipt fetch failed:", l67_tool.fetch(need, rec)); guard.reload_receipts()     # same as final_score.py
fin_sys = {i: system(final[i][1], i) for i in ids}
print("FINAL (0.9425 run) recomputed:", score([(final[i][0], fin_sys[i]) for i in ids]))
for cond in sys.argv[1:]:
    run = runs[cond]
    common = [i for i in ids if i in run]
    new_sys = {i: system(run[i][1], i) for i in common}
    sc = score([(final[i][0], new_sys[i]) for i in common])
    sc["n"] = len(common)
    sc["mcnemar_vs_final"] = mcnemar({i: final[i][0] == fin_sys[i] for i in common}, {i: final[i][0] == new_sys[i] for i in common})
    if base_run:
        b_sys = {i: system(base_run[i][1], i) for i in common}
        sc["fastbase_on_same_windows"] = score([(final[i][0], b_sys[i]) for i in common])
        sc["mcnemar_vs_fastbase"] = mcnemar({i: final[i][0] == b_sys[i] for i in common}, {i: final[i][0] == new_sys[i] for i in common})
    sc["final_on_same_windows"] = score([(final[i][0], fin_sys[i]) for i in common])["acc"]
    sc["raw_label_agreement_with_final_run"] = round(sum(run[i][1] == final[i][1] for i in common) / len(common), 4)
    json.dump(sc, open(_paths.REALTIME / f"score_fast_{cond}.json", "w"), indent=1)
    print(cond, json.dumps(sc))
