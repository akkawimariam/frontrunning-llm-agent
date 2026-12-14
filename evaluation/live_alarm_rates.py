"""Live alarm rates of the deployed agent on the 6,099 checked windows of the six live cycles (Section 6.5.2; CPU).

Model labels of the deployed agent (results/model_outputs/live_cycles_deployed.jsonl; tier 3, six rule texts, deployed path) ->
log tool on the recorded receipts -> no rules / the 8 replay rules / all 21 rules. Every alarm that stays published is judged by
the fixed auditor (veto = mistake) and otherwise by the fixed review checklist script with the role resolver, as in
agent/feedback/live_cycle_review.py. Rates are per 1,000 checked windows and are review-estimated: live windows have no labels.
The windows without an alarm are not judged. Needs the rebuilt windows (evaluation/build_live_cycle_windows.py) and the recorded
node responses of the cycles; the stored result is results/scores/live_alarm_rates.json.
Also writes one row per alarm that the final agent (21 rules) publishes: live_alarms_final_script_verdicts.csv. Its verdicts are
the output of the auditor and the checklist script, not of a manual review.
usage: python evaluation/live_alarm_rates.py [--raw <jsonl>]   -> work/results/live_alarm_rates.json + the CSV"""
import sys as _sys, pathlib as _pl  # repository bootstrap: put paths.py and all section folders on sys.path
_sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / 'paths.py').exists())))
import paths as _paths; _paths.add_to_sys_path()
import argparse, csv, json, gzip, collections, os
os.environ.setdefault("GUARD_RULES", str(_paths.GUARD_RULES_FINAL))
import guard_rules as guard, log_tool
import auditor as J
from review_checklist import review
from role_resolver import RoleResolver
LV, RES = _paths.FEEDBACK_LIVE, _paths.REALTIME

ap = argparse.ArgumentParser()
ap.add_argument("--raw", default=str(_paths.STORED_OUTPUTS / "live_cycles_deployed.jsonl"))
ap.add_argument("--out", default=str(_paths.RESULTS / "live_alarm_rates.json"))
a = ap.parse_args()
rr = RoleResolver.load(_paths.ROLE_RESOLVER_PKL, _paths.ROLE_RESOLVER_PARAMS)
FIN = json.load(open(_paths.GUARD_RULES_FINAL)); REP = [r for r in FIN if not str(r["added_after_cycle"]).startswith("live")]
RULESETS = {"none": [], f"{len(REP)} replay rules": REP, f"{len(FIN)} rules (final)": FIN}
strip = lambda w: {"transactions": [{k: v for k, v in t.items() if k != "role"} for t in w["transactions"]]}
h = lambda x: (x or "").lower()
ATT = tuple(str(i) for i in range(8))


def receipts(k):
    """recorded receipts of cycle k, in the log_tool cache format (hash, status, logs[i, a, t])"""
    rec = {}
    with gzip.open(RES / f"lv{k}.rpc.jsonl.gz", "rt", encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            if d["k"].split("|")[0] not in ("eth_getBlockReceipts", "eth_getTransactionReceipt"):
                continue
            res = (json.loads(d["r"]) if isinstance(d["r"], str) else d["r"]).get("result")
            for r in (res if isinstance(res, list) else [res] if res else []):
                hh = h(r.get("transactionHash"))
                rec[hh] = {"hash": hh, "status": r.get("status"),
                           "logs": [{"i": int(lg.get("logIndex") or "0x0", 16), "a": h(lg.get("address")), "t": [h(t) for t in lg.get("topics") or []]}
                                    for lg in r.get("logs") or []]}
    return rec


W = json.load(open(LV / "live_windows.json", encoding="utf-8"))
PRED = {r["window_id"]: str(r["pred"]) for r in map(json.loads, open(a.raw, encoding="utf-8"))}
assert set(PRED) == {w["window_id"] for w in W}, "the model outputs do not cover all windows"
out = {"source": _pl.Path(a.raw).name, "rule_set_file": "agent/rules/guard_rules.json", "per_cycle": {}, "pooled": {},
       "agreement_with_recorded_live_label": {}}
tot = {n: collections.Counter() for n in RULESETS}; tot_windows = 0; agree = collections.Counter()
FINAL = f"{len(FIN)} rules (final)"; alarms = []
for k in range(1, 7):
    rec = receipts(k); guard._REC = rec
    n = json.load(open(LV / f"lv{k}_summary.json"))["windows_checked"]; tot_windows += n
    C = {name: collections.Counter() for name in RULESETS}; raw_alarms = 0; lt = collections.Counter()
    for w in (x for x in W if x["live_cycle"] == k):
        m = PRED[w["window_id"]]
        agree["same"] += m == str(w["live_recorded_label"]); agree["n"] += 1
        agree[f"recorded {w['live_recorded_label']} -> now {m}"] += 1
        if m not in ATT:
            continue
        raw_alarms += 1
        lab = m
        if m in ("6", "7"):
            d = log_tool.decide(w, rec); lt[d[1]] += 1; lab = d[0] or m
        sw = strip(w)
        for name, rules in RULESETS.items():
            new = guard.apply(sw, lab, rules)[0] if rules else lab
            if new == "benign":
                continue
            av, areason = J.judge(w, new)
            roles = rr.resolve(w, new, receipts=rec)
            v, vreason = ("mistake", "") if av == "veto" else review(w, new, roles, rec)[:2]
            if name == FINAL:
                alarms.append({"window_id": w["window_id"], "live_cycle": k, "class": f"L{new}",
                               **{r: roles.get(r) or "" for r in ("attacker_tx", "victim_tx", "profit_tx", "oracle_tx")},
                               "auditor": av, "auditor_reason": areason, "script_verdict": v, "script_reason": vreason or f"auditor: {areason}"})
            C[name]["published"] += 1; C[name][v] += 1; C[name][f"L{new}_published"] += 1
    out["per_cycle"][k] = {"windows": n, "windows_scored": sum(1 for x in W if x["live_cycle"] == k), "raw_alarms": raw_alarms,
                           "log_tool": dict(lt),
                           **{name: {"published_per_1000": round(1000 * c["published"] / n, 1), "mistakes_per_1000": round(1000 * c["mistake"] / n, 1),
                                     "consistent_per_1000": round(1000 * c["consistent"] / n, 1), **dict(c)} for name, c in C.items()}}
    for name in RULESETS:
        tot[name].update(C[name])
    print(k, raw_alarms, {name: (v["published_per_1000"], v["mistakes_per_1000"], v["consistent_per_1000"]) for name, v in out["per_cycle"][k].items() if isinstance(v, dict) and "published_per_1000" in v}, flush=True)
out["pooled"] = {name: {"windows": tot_windows, "published_per_1000": round(1000 * c["published"] / tot_windows, 1),
                        "mistakes_per_1000": round(1000 * c["mistake"] / tot_windows, 1), "consistent_per_1000": round(1000 * c["consistent"] / tot_windows, 1),
                        "mistake_share_of_published": round(c["mistake"] / max(1, c["published"]), 3), **dict(c)} for name, c in tot.items()}
out["raw_alarms_total"] = sum(v["raw_alarms"] for v in out["per_cycle"].values())
out["agreement_with_recorded_live_label"] = {"same_label": agree["same"], "n": agree["n"],
                                             "transitions": {k: v for k, v in sorted(agree.items(), key=lambda kv: -kv[1]) if "->" in k}}
json.dump(out, open(a.out, "w"), indent=1)
with open(_pl.Path(a.out).with_name("live_alarms_final_script_verdicts.csv"), "w", newline="", encoding="utf-8") as f:
    wr = csv.DictWriter(f, fieldnames=list(alarms[0])); wr.writeheader(); wr.writerows(alarms)
print(json.dumps(out["pooled"], indent=1)); print("raw alarms", out["raw_alarms_total"], "agreement", agree["same"], "/", agree["n"])
