"""Acceptance check for candidate guard rules of a LIVE cycle (CPU) -- the original protocol (loop_v3/check_rule.py):
  (a) vetoes <= 2 % of the real labelled attacks of its label in train, val and test (roles removed), and
  (b) replaying the saved v23 test outputs through log tool + all rules does not lower test accuracy;
plus, for information, what the rule would have done to THIS cycle's published alarms (mistakes removed vs consistent
alarms removed; from lv<k>_review.jsonl).
usage: lv_rules_eval.py <cycle> <candidates.json>      (candidates: list of {"id","label","check"[,"action","to"]})"""
import sys as _sys, pathlib as _pl  # repository bootstrap: put paths.py and all section folders on sys.path
_sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / 'paths.py').exists())))
import paths as _paths; _paths.add_to_sys_path()
import json, sys, collections
from pathlib import Path
HERE = _paths.FEEDBACK_LIVE   # cycle state (lv<k>_*.json[l], lv_rules_<k>.json, lv_rag_<k>.json)
import os
K = int(sys.argv[1]); cands = json.load(open(sys.argv[2]))
os.environ["GUARD_RULES"] = str(HERE / f"lv_rules_{K - 1}.json")
import guard_rules as guard, log_tool as l67_tool
current = guard.load_rules()
strip = lambda w: {"transactions": [{k: v for k, v in t.items() if k != "role"} for t in w["transactions"]]}
ok = {c["id"]: True for c in cands}
print("(a) real labelled attacks vetoed")
for s in ("train", "val", "test"):
    d = json.load(open(_paths.DATA / f"{s}_raft.json", encoding="utf-8"))
    for c in cands:
        if c.get("action") == "relabel_on_veto":
            continue
        real = [strip(w) for w in d if str(w["label"]) == c["label"]]
        v = sum(guard.run_check(c["check"], w, c["label"])[0] == "veto" for w in real)
        r = v / max(1, len(real)); ok[c["id"]] &= r <= 0.02
        print(f"  {s:5s} {c['id']} (L{c['label']}, {c['check']}): {v}/{len(real)} = {r:.2%}")
test = {w["window_id"]: w for w in json.load(open(_paths.TEST_FILE, encoding="utf-8"))}
rec = l67_tool.load_cache([_paths.TEST_RECEIPTS])
pre = []
for l in open(_paths.V23_TEST_TIER2, encoding="utf-8"):
    r = json.loads(l); t, p = str(r["true"]), str(r["pred"]); w = test[r["window_id"]]
    if p in ("6", "7"):
        p = l67_tool.decide(w, rec)[0] or p
    pre.append((t, p, strip(w)))
acc = lambda rules: sum(t == guard.apply(w, p, rules)[0] for t, p, w in pre) / len(pre)
a0 = acc(current)
print(f"\n(b) test accuracy: current rules {a0:.4f}")
for c in cands:
    a1 = acc(current + [c]); ok[c["id"]] &= a1 >= a0 - 1e-9
    print(f"  + {c['id']}: {a1:.4f}")
a_all = acc(current + [c for c in cands])
print(f"  + all candidates: {a_all:.4f}")

print("\n(c) effect on this cycle's published alarms")
rev = {r["i"]: r for r in map(json.loads, open(HERE / f"lv{K}_review.jsonl", encoding="utf-8"))}
fbw = {r["i"]: r for r in map(json.loads, open(HERE / f"lv{K}_fbwindows.jsonl", encoding="utf-8"))}
for c in cands + [{"id": "ALL", "_all": True}]:
    rules = current + (cands if c.get("_all") else [c])
    cnt = collections.Counter()
    for i, r in rev.items():
        w = strip(fbw[i]["window"]); m = fbw[i]["model_label"]
        new = guard.apply(w, m, rules)[0] if m not in ("6", "7") else guard.apply(w, r["label"], rules)[0]
        if new in ("benign",):
            cnt["removed " + r["verdict"]] += 1
    print(f"  {c['id']}: {dict(cnt)}")
print("\nACCEPT:", [k for k, v in ok.items() if v], " REJECT:", [k for k, v in ok.items() if not v])
json.dump({"cycle": K, "test_acc_current": a0, "accept": [k for k, v in ok.items() if v], "reject": [k for k, v in ok.items() if not v]},
          open(HERE / f"lv{K}_rules_eval.json", "w"), indent=1)
