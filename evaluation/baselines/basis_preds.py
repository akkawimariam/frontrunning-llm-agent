"""Per-window test predictions of the two comparison systems, for the paired McNemar tests.

basis A = v23 alone: field `pred` of 9- llm model training/results/v23_tier2_tier2_raw.jsonl
basis B = 22-rule agent on the published final-run outputs: exactly the "B | 22 rules" path of
          10- Building AI Agent/feedback_loop_ab/loop_live/lv22_full_test_scores.py (same inputs, same tool and
          guard code), re-run here because that script stores only aggregate scores.
Check: the reproduced accuracies must equal lv22_full_test_scores.json ("v23 alone" 2109 correct, "B | 22 rules" 2162).
usage: basis_preds.py -> ../outputs/basis_preds.json
"""
import sys as _sys, pathlib as _pl  # repository bootstrap: put paths.py and all section folders on sys.path
_sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / 'paths.py').exists())))
import paths as _paths; _paths.add_to_sys_path()
import json, sys, os, importlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
import log_tool as l67_tool

test = {w["window_id"]: w for w in json.load(open(_paths.TEST_FILE, encoding="utf-8"))}
strip = lambda w: {"transactions": [{k: v for k, v in t.items() if k != "role"} for t in w["transactions"]]}
rec_both = l67_tool.load_cache([_paths.TEST_RECEIPTS, _paths.VAL_RECEIPTS])
load = lambda p: {r["window_id"]: (str(r["true"]), str(r["pred"])) for r in map(json.loads, open(p, encoding="utf-8"))}
base = load(_paths.V23_TEST_TIER2); fin = load(_paths.FINAL_REPLAY_TEST_TIER2)
ids = sorted(base)

os.environ["GUARD_RULES"] = str(_paths.GUARD_RULES_FINAL)
import guard_rules as guard; importlib.reload(guard); rules = guard.load_rules()
B = {}
for i in ids:
    p = fin[i][1]
    if p in ("6", "7"):
        p = l67_tool.decide(test[i], rec_both)[0] or p
    B[i] = guard.apply(strip(test[i]), p, rules)[0]
A = {i: base[i][1] for i in ids}; true = {i: base[i][0] for i in ids}
ref = json.load(open((_paths.RESULTS / "lv22_full_test_scores.json"), encoding="utf-8"))
nA = sum(A[i] == true[i] for i in ids); nB = sum(B[i] == true[i] for i in ids)
print("A correct", nA, "ref", ref["v23 alone"]["scores"]["correct"], "| B correct", nB, "ref", ref["B | 22 rules"]["scores"]["correct"])
assert nA == ref["v23 alone"]["scores"]["correct"] and nB == ref["B | 22 rules"]["scores"]["correct"]
json.dump({"true": true, "A_v23_alone": A, "B_22_rules": B,
           "source": {"A": "9- llm model training/results/v23_tier2_tier2_raw.jsonl field pred",
                      "B": "re-run of the 'B | 22 rules' path of feedback_loop_ab/loop_live/lv22_full_test_scores.py"}},
          open(_paths.RESULTS / "baselines/basis_preds.json", "w"), indent=0)
