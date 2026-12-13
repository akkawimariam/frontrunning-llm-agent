"""Check the review checklist (agent/review_checklist.py, frozen before the first live cycle) on labelled windows:
  real attacks, judged under their TRUE label  -> share called 'mistake' should be low
  benign windows, judged under each attack label (a simulated false alarm) -> share called 'mistake' should be high
Roles come from the role resolver (as in the live pipeline); L6/L7 use the saved receipts.
usage: python evaluation/validate_review_checklist.py [val|test]   -> work/results/review_checklist_<split>.json"""
import sys as _sys, pathlib as _pl  # repository bootstrap: put paths.py and all section folders on sys.path
_sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / 'paths.py').exists())))
import paths as _paths; _paths.add_to_sys_path()
import json, sys, collections
from pathlib import Path
HERE = _paths.RESULTS
from review_checklist import review
from role_resolver import RoleResolver
rr = RoleResolver.load(_paths.ROLE_RESOLVER_PKL, _paths.ROLE_RESOLVER_PARAMS)
rec = {}
SPLIT = sys.argv[1] if len(sys.argv) > 1 else "val"
_paths.unpack_receipts()
for f in {"val": [_paths.VAL_RECEIPTS, _paths.BENIGN_LIQ_RECEIPTS], "test": [_paths.TEST_RECEIPTS]}[SPLIT]:
    for line in open(f, encoding="utf-8"):
        r = json.loads(line); rec[r["hash"].lower()] = r
strip = lambda w: {"transactions": [{k: v for k, v in t.items() if k != "role"} for t in w["transactions"]]}
windows = json.load(open({"val": _paths.VAL_FILE, "test": _paths.TEST_FILE}[SPLIT], encoding="utf-8"))
real = collections.defaultdict(collections.Counter); fake = collections.defaultdict(collections.Counter)
for w in windows:
    lab = str(w["label"]); sw = strip(w)
    if lab != "benign":
        roles = rr.resolve(sw, lab, receipts=rec)
        real[lab][review(sw, lab, roles, rec)[0]] += 1
    else:
        for L in "01234567":
            roles = rr.resolve(sw, L, receipts=rec)
            fake[L][review(sw, L, roles, rec)[0]] += 1
out = {"real_attacks_true_label": {}, "benign_as_attack": {}}
print("label | real attacks called mistake | benign-as-attack called mistake")
for L in "01234567":
    r, f = real[L], fake[L]
    rm = r["mistake"] / max(1, sum(r.values())); fm = f["mistake"] / max(1, sum(f.values()))
    out["real_attacks_true_label"][L] = dict(r); out["benign_as_attack"][L] = dict(f)
    print(f"L{L} | {rm:6.1%} of {sum(r.values())} (unclear {r['unclear']}) | {fm:6.1%} of {sum(f.values())} (unclear {f['unclear']})")
json.dump(out, open(HERE / f"review_checklist_{SPLIT}.json", "w"), indent=1)
