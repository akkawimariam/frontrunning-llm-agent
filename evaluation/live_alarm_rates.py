"""Feedback-loop ablation on unlabelled LIVE traffic (CPU, no model call).
Every recorded raw alarm of the 6 live cycles (loop_live/lv<k>_fbwindows.jsonl, rebuilt windows) is passed through
  none     = model label + log tool (as recorded live), no guard rules
  8 rules  = + the 8 replay-loop rules (loop_v3/guard_rules.json)
  22 rules = + the final 22 live rules (loop_live/lv_rules_5.json)
and every alarm that stays published is judged exactly like lv_post.py: frozen auditor veto -> confirmed mistake,
otherwise the frozen review checklist (review_standard.py) with the role resolver and the recorded receipts.
Guard rules that need receipts (L6/L7 liquidation-event checks) use the recorded live receipts of that cycle.
Rates are per 1,000 checked windows of each cycle (windows_checked from lv<k>_summary.json).
usage: thesis_env python live_alarm_check.py  -> live_alarm_check.json

Role in the review procedure (docs/REVIEW_PROCEDURE.md): run on 19 Oct 2026, after the six live cycles (originally
ablation/live_alarm_check.py). It judges all 2,480 recorded raw alarms, not only those published during the cycles,
with the auditor and the checklist script (review_checklist.py), not by manual review. Without guard rules this
gives 1,411 auditor vetoes and 1,069 checklist verdicts (991 mistake, 67 consistent, 11 unclear)."""
import sys as _sys, pathlib as _pl  # repository bootstrap: put paths.py and all section folders on sys.path
_sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / 'paths.py').exists())))
import paths as _paths; _paths.add_to_sys_path()
import json, sys, gzip, collections
from pathlib import Path
HERE = _paths.RESULTS
LV = _paths.FEEDBACK_LIVE; RES = _paths.REALTIME   # lv<k> cycle state and live-run outputs
import guard_rules as guard
import auditor as J
from review_checklist import review
from role_resolver import RoleResolver

rr = RoleResolver.load(_paths.ROLE_RESOLVER_PKL, _paths.ROLE_RESOLVER_PARAMS)
RULESETS = {"none": [], "8 rules": json.load(open(_paths.GUARD_RULES_REPLAY)), "22 rules": json.load(open(_paths.GUARD_RULES_FINAL))}
strip = lambda w: {"transactions": [{k: v for k, v in t.items() if k != "role"} for t in w["transactions"]]}
h = lambda x: (x or "").lower()
LOGTOOL = {"swap-before-liquidation in one tx": "7", "liquidation after oracle update, no swap before it": "6"}


def receipts(k):
    rec = {}
    with gzip.open(RES / f"lv{k}.rpc.jsonl.gz", "rt", encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            if d["k"].split("|")[0] not in ("eth_getBlockReceipts", "eth_getTransactionReceipt"):
                continue
            res = (json.loads(d["r"]) if isinstance(d["r"], str) else d["r"]).get("result")
            for r in (res if isinstance(res, list) else [res] if res else []):
                rec[h(r.get("transactionHash"))] = {"logs": [{"a": lg.get("address"), "t": lg.get("topics") or []} for lg in r.get("logs") or []]}
    return rec


out = {"per_cycle": {}, "pooled": {}}
tot = {n: collections.Counter() for n in RULESETS}; tot_windows = 0
for k in range(1, 7):
    rec = receipts(k); guard._REC = rec                                   # liquidation-event rules see live receipts
    fb = [json.loads(l) for l in open(RES / f"lv{k}_feedback_log.jsonl", encoding="utf-8")]
    fbw = [json.loads(l) for l in open(LV / f"lv{k}_fbwindows.jsonl", encoding="utf-8")]
    n = json.load(open(LV / f"lv{k}_summary.json"))["windows_checked"]; tot_windows += n
    C = {name: collections.Counter() for name in RULESETS}
    for r in fbw:
        m = r["model_label"]
        if m in ("benign", "None", "parse_fail"):
            continue
        lab = LOGTOOL.get(fb[r["i"]].get("log_tool") or "", m) if m in ("6", "7") else m
        w = r["window"]; sw = strip(w)
        for name, rules in RULESETS.items():
            new = guard.apply(sw, lab, rules)[0] if rules else lab
            if new == "benign":
                continue
            av, _ = J.judge(w, new)
            v = "mistake" if av == "veto" else review(w, new, rr.resolve(w, new, receipts=rec), rec)[0]
            C[name]["published"] += 1; C[name][v] += 1; C[name][f"L{new}_published"] += 1
    out["per_cycle"][k] = {"windows": n, "raw_alarms": sum(1 for r in fbw if r["model_label"] not in ("benign", "None", "parse_fail")),
                           **{name: {"published_per_1000": round(1000 * c["published"] / n, 1), "mistakes_per_1000": round(1000 * c["mistake"] / n, 1),
                                     "consistent_per_1000": round(1000 * c["consistent"] / n, 1), **dict(c)} for name, c in C.items()}}
    for name in RULESETS:
        tot[name].update(C[name])
    print(k, {name: (v["published_per_1000"], v["mistakes_per_1000"], v["consistent_per_1000"]) for name, v in out["per_cycle"][k].items() if isinstance(v, dict)}, flush=True)
out["pooled"] = {name: {"windows": tot_windows, "published_per_1000": round(1000 * c["published"] / tot_windows, 1),
                        "mistakes_per_1000": round(1000 * c["mistake"] / tot_windows, 1), "consistent_per_1000": round(1000 * c["consistent"] / tot_windows, 1),
                        "mistake_share_of_published": round(c["mistake"] / max(1, c["published"]), 3), **dict(c)} for name, c in tot.items()}
json.dump(out, open(_paths.RESULTS / "live_alarm_rates.json", "w"), indent=1)
print(json.dumps(out["pooled"], indent=1))
