"""Score v23 tier-2 VALIDATION outputs, basis A (CPU only; reads project files, writes only into this scratch folder).
Systems: model alone | + log tool | + 8 replay rules | + 22 live rules. Unparseable output = no alarm (and wrong).
Same code path as loop_live/lv22_full_test_scores.py: l67_tool.decide on receipts, guard.apply on role-stripped windows."""
import sys as _sys, pathlib as _pl  # repository bootstrap: put paths.py and all section folders on sys.path
_sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / 'paths.py').exists())))
import paths as _paths; _paths.add_to_sys_path()
import json, sys, math
from pathlib import Path
import log_tool as l67_tool, guard_rules as guard
val = {w["window_id"]: w for w in json.load(open(_paths.VAL_FILE, encoding="utf-8"))}
rec = l67_tool.load_cache([_paths.VAL_RECEIPTS, _paths.BENIGN_LIQ_RECEIPTS, _paths.TEST_RECEIPTS])
guard._REC = rec                                                    # liquidation-event rules see the same receipts
strip = lambda w: {"transactions": [{k: v for k, v in t.items() if k != "role"} for t in w["transactions"]]}
raw = {r["window_id"]: (str(r["true"]), str(r["pred"])) for r in map(json.loads, open(_paths.V23_VAL_TIER2, encoding="utf-8"))}
ids = sorted(raw); ATT = tuple(str(i) for i in range(8)); LAB = ATT + ("benign",)
assert len(ids) == len(val) == 2290, (len(ids), len(val))
ben = [i for i in ids if raw[i][0] == "benign"]; clean = [i for i in ben if not i.startswith("benign_l6_liq")]

pred = {"model alone": {i: raw[i][1] for i in ids}}
cov = [0, 0]
lt = {}
for i in ids:
    p = raw[i][1]
    if p in ("6", "7"):
        cov[1] += 1; d = l67_tool.decide(val[i], rec)
        cov[0] += d[1] != "missing receipts"
        p = d[0] or p
    lt[i] = p
pred["model + log tool"] = lt
for name, f in (("8-rule agent (replay rules)", _paths.GUARD_RULES_REPLAY), ("22-rule agent (final)", _paths.GUARD_RULES_FINAL)):
    rules = json.load(open(f))
    pred[name] = {i: guard.apply(strip(val[i]), lt[i], rules)[0] for i in ids}


def score(p):
    f1 = []
    for l in LAB:
        tp = sum(raw[i][0] == l and p[i] == l for i in ids); fp = sum(raw[i][0] != l and p[i] == l for i in ids); fn = sum(raw[i][0] == l and p[i] != l for i in ids)
        pr = tp / (tp + fp) if tp + fp else 0; r = tp / (tp + fn) if tp + fn else 0; f1.append(2 * pr * r / (pr + r) if pr + r else 0)
    att = [i for i in ids if raw[i][0] in ATT]
    fa_all = sum(p[i] in ATT for i in ben); fa_cl = sum(p[i] in ATT for i in clean)
    return {"accuracy": sum(raw[i][0] == p[i] for i in ids) / len(ids), "macro_f1": sum(f1) / len(f1),
            "attack_recall": sum(p[i] in ATT for i in att) / len(att), "fa_all": (fa_all, len(ben)), "fa_clean": (fa_cl, len(clean)),
            "unparseable": sum(p[i] not in LAB for i in ids)}


def mcnemar(a, b, sub):                      # alarm vs no alarm on benign windows: correct = no alarm
    n01 = sum((a[i] not in ATT) and (b[i] in ATT) for i in sub); n10 = sum((b[i] not in ATT) and (a[i] in ATT) for i in sub); n = n01 + n10
    p = min(1.0, 2 * sum(math.comb(n, k) for k in range(min(n01, n10) + 1)) / 2 ** n) if n else 1.0
    return {"only_first_no_alarm": n01, "only_second_no_alarm": n10, "p_value": p}


out = {k: score(v) for k, v in pred.items()}
out["mcnemar_benign_clean: 8-rule vs model+log tool"] = mcnemar(pred["model + log tool"], pred["8-rule agent (replay rules)"], clean)
out["mcnemar_benign_clean: 22-rule vs model+log tool (extra)"] = mcnemar(pred["model + log tool"], pred["22-rule agent (final)"], clean)
out["log_tool_receipt_coverage"] = {"windows_predicted_L6_or_L7": cov[1], "with_receipts": cov[0]}
out["counts"] = {"windows": len(ids), "benign": len(ben), "benign_clean": len(clean)}
json.dump(out, open(_paths.RESULTS / "val_scores.json", "w"), indent=1)
for k, v in out.items():
    print(k, json.dumps(v))
