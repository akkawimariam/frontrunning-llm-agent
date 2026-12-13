"""Live feedback-loop cycle analysis (CPU), the live counterpart of replay_cycle_review.py.
usage: python agent/feedback/live_cycle_review.py <cycle>      (reads work/realtime/lv<cycle>*.jsonl and the recorded node data)
 1. rebuild every window that reached the guard layer from the recorded node responses (same builder / settings)
 2. every PUBLISHED alarm: frozen auditor (agent/auditor.py) -> veto = confirmed mistake; otherwise the frozen review checklist
    (agent/review_checklist.py, with the role resolver's named transactions and the recorded receipts) -> mistake / consistent / unclear
 3. summary per 1,000 checked windows: raw alarms, published, confirmed mistakes (auditor + review), by label and by reason
Writes lv<k>_review.jsonl, lv<k>_fbwindows.jsonl, lv<k>_summary.json; appends to lv_metrics.jsonl.

Role in the review procedure (docs/REVIEW_PROCEDURE.md): this script runs the automatic steps at the end of each live
cycle. The auditor checks every published alarm, and the checklist script (review_checklist.py) is run on the alarms
the auditor does not veto. In lv<k>_review.jsonl, "auditor" is the auditor result, "review" the checklist-script result,
and "verdict" is "mistake" for an auditor veto and otherwise the checklist result. According to the first author, she
reviewed the published alarms that passed the auditor by hand in each cycle, and her verdicts agreed with the checklist
script. The recorded verdicts are the script's output."""
import sys as _sys, pathlib as _pl  # repository bootstrap: put paths.py and all section folders on sys.path
_sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / 'paths.py').exists())))
import paths as _paths; _paths.add_to_sys_path()
import json, sys, collections, gzip
from pathlib import Path
HERE = _paths.FEEDBACK_LIVE   # cycle state (lv<k>_*.json[l], lv_rules_<k>.json, lv_rag_<k>.json)
from review_checklist import review
import auditor as J
from role_resolver import RoleResolver

K = int(sys.argv[1]); tag = f"lv{K}"
RES = _paths.REALTIME   # outputs of agent/realtime.py --live
rr = RoleResolver.load(_paths.ROLE_RESOLVER_PKL, _paths.ROLE_RESOLVER_PARAMS)
h = lambda x: (x or "").lower()

# --- receipts (recorded)
rec = {}
with gzip.open(RES / f"{tag}.rpc.jsonl.gz", "rt", encoding="utf-8") as f:
    for line in f:
        d = json.loads(line)
        if d["k"].split("|")[0] not in ("eth_getBlockReceipts", "eth_getTransactionReceipt"):
            continue
        res = (json.loads(d["r"]) if isinstance(d["r"], str) else d["r"]).get("result")
        for r in (res if isinstance(res, list) else [res] if res else []):
            rec[h(r.get("transactionHash"))] = {"logs": [{"a": lg.get("address"), "t": lg.get("topics") or []} for lg in r.get("logs") or []]}

# --- rebuild windows
import ref_live as RL  # noqa: F401
import chain_tool, continuous_ingest, event_anchored_window, rpc_sim
meta = json.loads((_paths.REPO / "agent" / "realtime_builder_settings.json").read_text())
store = rpc_sim.load_store(RES / f"{tag}.rpc.jsonl.gz")
event_anchored_window.ORACLE_SCAN_BACK = meta.get("oracle_scan_back", 5)
tips = [json.loads(l)["tip"] for l in open(RES / f"{tag}_livelog.jsonl", encoding="utf-8") if '"tip"' in l and '"error"' not in l]
rpc_sim.install(chain_tool, "http://replay.invalid", "replay", store, head=max(tips) + 5, latency_scale=0.0, rate_limit=False)
wins = {}
for t in tips:
    try:
        ws = continuous_ingest.build_windows_for_range(t - meta["lookback"] + 1, t, rpc_url="http://replay.invalid",
                                                      max_transactions_per_window=meta["max_window_tx"], window_builder=meta["builder"],
                                                      ext_back_blocks=meta.get("ext_back_blocks", 5))
    except Exception:
        continue
    for w in ws:
        w = json.loads(json.dumps(w, default=str))
        wins[frozenset(h(x.get("hash")) for x in w.get("transactions") or [])] = w

checked = sum(len(json.loads(l)["windows"]) for l in open(RES / f"{tag}.jsonl", encoding="utf-8"))
fb = [json.loads(l) for l in open(RES / f"{tag}_feedback_log.jsonl", encoding="utf-8")]
pub = lambda a: str(a.get("final_label")) not in ("benign", "None", "parse_fail")
S = collections.Counter(); byl = collections.defaultdict(collections.Counter); reasons = collections.Counter()
missing = 0
with open(HERE / f"{tag}_review.jsonl", "w", encoding="utf-8") as out, open(HERE / f"{tag}_fbwindows.jsonl", "w", encoding="utf-8") as fo:
    for i, a in enumerate(fb):
        w = wins.get(frozenset(h(x) for x in a["tx_hashes"]))
        if w is None:
            missing += 1; continue
        fo.write(json.dumps({"i": i, "model_label": str(a.get("model_label")), "rule": a.get("rule"), "final_label": str(a.get("final_label")),
                             "window": w}) + "\n")
        if not pub(a):
            continue
        lab = str(a["final_label"])
        av, ar = J.judge(w, lab)
        roles = rr.resolve(w, lab, receipts=rec)
        rv, rw = review(w, lab, roles, rec)
        verdict = "mistake" if av == "veto" else rv
        why = f"auditor: {ar}" if av == "veto" else rw
        out.write(json.dumps({"i": i, "label": lab, "model_label": str(a.get("model_label")), "auditor": av, "auditor_reason": ar,
                              "review": rv, "review_reason": rw, "verdict": verdict, "why": why, "roles": roles,
                              "tx_hashes": a["tx_hashes"]}) + "\n")
        S["published"] += 1; S[verdict] += 1; byl[lab]["published"] += 1; byl[lab][verdict] += 1
        if verdict == "mistake":
            reasons[(lab, why)] += 1
S["raw_alarms"] = sum(1 for a in fb if str(a.get("model_label")) not in ("benign", "None", "parse_fail"))
summ = {"cycle": K, "blocks": len(tips), "windows_checked": checked, "raw_alarms": S["raw_alarms"], "published": S["published"],
        "confirmed_mistakes": S["mistake"], "consistent": S["consistent"], "unclear": S["unclear"],
        "per_1000_windows": {"raw": round(1000 * S["raw_alarms"] / checked, 1), "published": round(1000 * S["published"] / checked, 1),
                             "mistakes": round(1000 * S["mistake"] / checked, 1), "consistent": round(1000 * S["consistent"] / checked, 1)},
        "mistake_share_of_published": round(S["mistake"] / max(1, S["published"]), 3),
        "by_label": {k: dict(v) for k, v in sorted(byl.items())},
        "mistake_patterns": [{"label": l, "reason": r, "n": n} for (l, r), n in reasons.most_common()],
        "windows_not_rebuilt": missing}
json.dump(summ, open(HERE / f"{tag}_summary.json", "w"), indent=1)
with open(HERE / "lv_metrics.jsonl", "a", encoding="utf-8") as m:
    m.write(json.dumps({k: summ[k] for k in ("cycle", "blocks", "windows_checked", "raw_alarms", "published", "confirmed_mistakes",
                                             "consistent", "unclear", "per_1000_windows", "mistake_share_of_published")}) + "\n")
print(json.dumps(summ, indent=1))
