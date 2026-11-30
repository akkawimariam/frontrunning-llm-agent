"""Validate candidate guard rules before adding (CPU). usage: python check_rule.py candidate_rules.json
For each rule: veto rate on REAL labeled attacks of its label (train/val/test, role field stripped; must be <= 2%),
then full-test replay accuracy with (existing rules + candidates) vs existing rules only (must not drop),
and how many of the given cycle's alarms each rule would block."""
import sys as _sys, pathlib as _pl  # repository bootstrap: put paths.py and all section folders on sys.path
_sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / 'paths.py').exists())))
import paths as _paths; _paths.add_to_sys_path()
import json, sys, collections
from pathlib import Path
HERE = _paths.FEEDBACK_REPLAY   # cycle state
import guard_rules as guard, log_tool as l67_tool

cands = json.load(open(sys.argv[1])); cycle = cands[0]["added_after_cycle"]
existing = guard.load_rules(cycle - 1)
strip = lambda w: {"transactions": [{k: v for k, v in t.items() if k != "role"} for t in w["transactions"]]}
ok = True
for s in ("train", "val", "test"):
    d = json.load(open(_paths.DATA / f"{s}_raft.json"))
    for r in cands:
        real = [strip(w) for w in d if str(w["label"]) == r["label"]]
        v = sum(guard.run_check(r["check"], w, r["label"])[0] == "veto" for w in real)
        print(f"{s:5s} {r['id']} (L{r['label']}, {r['check']}): real attacks vetoed {v}/{len(real)} = {v/max(1,len(real)):.2%}")
        ok &= v / max(1, len(real)) <= 0.02
test = {w["window_id"]: w for w in json.load(open(_paths.TEST_FILE))}
rec = l67_tool.load_cache([_paths.TEST_RECEIPTS])
raw = [json.loads(l) for l in open(_paths.V23_TEST_TIER2)]


def acc(rules):
    n = 0; flips = collections.Counter()
    for r in raw:
        t, p = str(r["true"]), str(r["pred"]); w = test[r["window_id"]]
        if p in ("6", "7"):
            p = l67_tool.decide(w, rec)[0] or p
        p2, rid = guard.apply(strip(w), p, rules)
        if rid and p2 != p:
            flips[(rid, "gain" if t == "benign" else ("LOSS" if t == p else "neutral"))] += 1
        n += t == p2
    return n / len(raw), flips


a0, _ = acc(existing); a1, fl = acc(existing + cands)
print(f"\nfull-test replay: {a0:.4f} -> {a1:.4f}   {dict(fl)}")
ok &= a1 >= a0
live = HERE / f"cycle{cycle}_live.jsonl"
if live.exists():
    for r in cands:
        n = sum(1 for x in map(json.loads, open(live)) if x["label"] == r["label"] and "window" in x and guard.run_check(r["check"], x["window"], r["label"])[0] == "veto")
        print(f"cycle {cycle} alarms blocked by {r['id']}: {n}")
print("\nRESULT:", "ACCEPT" if ok else "REJECT")
