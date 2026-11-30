"""Full-test scores of the 22-rule live-loop agent vs v23 alone and the 8-rule agent (CPU, no model call).
Two bases (same 2,280 test windows, same guard code as final_score.py / lv_rules_eval.py):
  B = final-run outputs with the 6 loop-v3 RAG rule texts (loop_v3/final_fulltest_tier2_raw.jsonl, test+val receipts)
      -> the basis of the published 8-rule final agent (94.25 %, final_results.json); reproduced exactly here
  A = v23 original tier-2 outputs (results/v23_tier2_tier2_raw.jsonl, test receipts) -> the live-loop protocol basis
Reports accuracy, macro-F1, per-label precision/recall, exact McNemar tests, and attack-vs-benign detection
(attack = any label 0-7; an unparseable output counts as "no alarm").
usage: lv22_full_test_scores.py   -> writes lv22_full_test_scores.json"""
import sys as _sys, pathlib as _pl  # repository bootstrap: put paths.py and all section folders on sys.path
_sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / 'paths.py').exists())))
import paths as _paths; _paths.add_to_sys_path()
import json, sys, os, math, importlib
from pathlib import Path
HERE = _paths.RESULTS
import log_tool as l67_tool
test = {w["window_id"]: w for w in json.load(open(_paths.TEST_FILE, encoding="utf-8"))}
strip = lambda w: {"transactions": [{k: v for k, v in t.items() if k != "role"} for t in w["transactions"]]}
rec_test = l67_tool.load_cache([_paths.TEST_RECEIPTS])
rec_both = l67_tool.load_cache([_paths.TEST_RECEIPTS, _paths.VAL_RECEIPTS])
load = lambda p: {r["window_id"]: (str(r["true"]), str(r["pred"])) for r in map(json.loads, open(p, encoding="utf-8"))}
base = load(_paths.V23_TEST_TIER2); fin = load(_paths.FINAL_REPLAY_TEST_TIER2)
ids = sorted(base); ATT = ("0", "1", "2", "3", "4", "5", "6", "7")


def run(src, rulefile, rec):
    rules = []
    if rulefile:
        os.environ["GUARD_RULES"] = str(rulefile)
        import guard_rules as guard; importlib.reload(guard); rules = guard.load_rules()
    out = {}
    for i in ids:
        p = src[i][1]; w = test[i]
        if p in ("6", "7"):
            p = l67_tool.decide(w, rec)[0] or p
        if rules:
            p = guard.apply(strip(w), p, rules)[0]
        out[i] = p
    return out


def score(pred):
    pairs = [(base[i][0], pred[i]) for i in ids]; f1 = {}; rc = {}; pr_ = {}
    for l in sorted({t for t, _ in pairs}):
        tp = sum(t == l and p == l for t, p in pairs); fp = sum(t != l and p == l for t, p in pairs); fn = sum(t == l and p != l for t, p in pairs)
        pr = tp / (tp + fp) if tp + fp else 0; r = tp / (tp + fn) if tp + fn else 0
        f1[l] = 2 * pr * r / (pr + r) if pr + r else 0; rc[l] = round(r, 3); pr_[l] = round(pr, 3)
    return {"acc": round(sum(t == p for t, p in pairs) / len(pairs), 4), "correct": sum(t == p for t, p in pairs),
            "macro_f1": round(sum(f1.values()) / len(f1), 4), "recall": rc, "precision": pr_}


def detection(pred):
    A = lambda x: x in ATT
    tp = sum(A(base[i][0]) and A(pred[i]) for i in ids); fn = sum(A(base[i][0]) and not A(pred[i]) for i in ids)
    fp = sum(not A(base[i][0]) and A(pred[i]) for i in ids); tn = sum(not A(base[i][0]) and not A(pred[i]) for i in ids)
    P = tp / (tp + fp); R = tp / (tp + fn)
    return {"TP": tp, "FN": fn, "FP": fp, "TN": tn, "precision": round(P, 4), "recall": round(R, 4), "F1": round(2 * P * R / (P + R), 4),
            "false_alarm_rate": round(fp / (fp + tn), 4), "specificity": round(tn / (fp + tn), 4),
            "attacks_with_exact_label": round(sum(A(base[i][0]) and pred[i] == base[i][0] for i in ids) / (tp + fn), 4),
            "unparsed_outputs": sum(pred[i] not in ATT + ("benign",) for i in ids)}


def mcnemar(a, b):
    n01 = sum(a[k] == base[k][0] and b[k] != base[k][0] for k in ids); n10 = sum(b[k] == base[k][0] and a[k] != base[k][0] for k in ids); n = n01 + n10
    p = min(1.0, 2 * sum(math.comb(n, i) for i in range(min(n01, n10) + 1)) / 2 ** n) if n else 1.0
    return {"only_first_correct": n01, "only_second_correct": n10, "p_value": p}


v23 = {i: base[i][1] for i in ids}
P = {"B": {"log tool only": run(fin, None, rec_both), "8 rules": run(fin, _paths.GUARD_RULES_REPLAY, rec_both), "22 rules": run(fin, _paths.GUARD_RULES_FINAL, rec_both)},
     "A": {"log tool only": run(base, None, rec_test), "8 rules": run(base, _paths.GUARD_RULES_REPLAY, rec_test), "22 rules": run(base, _paths.GUARD_RULES_FINAL, rec_test)}}
out = {"bases": {"B": "final-run outputs with 6 loop-v3 RAG texts (published final-agent basis)", "A": "v23 original outputs (live-loop protocol basis)"},
       "v23 alone": {"scores": score(v23), "detection": detection(v23)}}
for b, d in P.items():
    for k, pred in d.items():
        out[f"{b} | {k}"] = {"scores": score(pred), "detection": detection(pred)}
    out[f"{b} | mcnemar 22 rules vs v23 alone"] = mcnemar(v23, d["22 rules"])
    out[f"{b} | mcnemar 22 rules vs 8 rules"] = mcnemar(d["8 rules"], d["22 rules"])
    out[f"{b} | mcnemar 8 rules vs v23 alone"] = mcnemar(v23, d["8 rules"])
json.dump(out, open(HERE / "lv22_full_test_scores.json", "w"), indent=1)
for k, v in out.items():
    print(k, json.dumps(v)[:300])
