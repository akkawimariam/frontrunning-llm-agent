"""Rebuild all 6,099 checked windows of the six live cycles from the recorded node responses (CPU; Section 6.5.2).

Same builder, settings and replay code as agent/feedback/live_cycle_review.py; a checked window is identified by its digest in
work/realtime/lv<k>.jsonl. Output: work/feedback/live/live_windows.json, window_id = lv<k>_<n>_<digest8>. The field
label = "benign" is a PLACEHOLDER (live windows are unlabelled). The windows are then classified with the deployed agent:
  python evaluation/deployed_path_run.py live_cycles work/model_outputs --split --cap 8 --input work/feedback/live/live_windows.json
and scored with evaluation/live_alarm_rates.py. Needs the recordings of the six cycles (not shipped).
usage: python evaluation/build_live_cycle_windows.py"""
import sys as _sys, pathlib as _pl  # repository bootstrap: put paths.py and all section folders on sys.path
_sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / 'paths.py').exists())))
import paths as _paths; _paths.add_to_sys_path()
import json, collections
OUTD = _paths.FEEDBACK_LIVE; RES = _paths.REALTIME

import ref_live as RL
import chain_tool, continuous_ingest, event_anchored_window, rpc_sim
meta = json.loads((_paths.REPO / "agent" / "realtime_builder_settings.json").read_text())
event_anchored_window.ORACLE_SCAN_BACK = meta.get("oracle_scan_back", 5)
allw, man = [], {"cycles": {}}
for K in range(1, 7):
    tag = f"lv{K}"
    store = rpc_sim.load_store(RES / f"{tag}.rpc.jsonl.gz")
    tips = [json.loads(l)["tip"] for l in open(RES / f"{tag}_livelog.jsonl", encoding="utf-8") if '"tip"' in l and '"error"' not in l]
    rpc_sim.install(chain_tool, "http://replay.invalid", "replay", store, head=max(tips) + 5, latency_scale=0.0, rate_limit=False)
    wins, bad_tips = {}, 0
    for t in tips:
        try:
            ws = continuous_ingest.build_windows_for_range(t - meta["lookback"] + 1, t, rpc_url="http://replay.invalid",
                                                          max_transactions_per_window=meta["max_window_tx"], window_builder=meta["builder"],
                                                          ext_back_blocks=meta.get("ext_back_blocks", 5))
        except Exception:
            bad_tips += 1; continue
        for w in ws:
            w = json.loads(json.dumps(w, default=str))
            wins.setdefault(RL.window_digest(w), w)
    checked = [(r["tip"], x) for r in map(json.loads, open(RES / f"{tag}.jsonl", encoding="utf-8")) for x in r["windows"]]
    c = collections.Counter(); n = 0
    for tip, x in checked:
        w = wins.get(x["digest"])
        if w is None:
            c["missing"] += 1; continue
        c["matched"] += 1; n += 1
        allw.append({"window_id": f"{tag}_{n}_{x['digest'][:8]}", "label": "benign", "live_cycle": K, "tip": tip, "digest": x["digest"],
                     "live_recorded_label": x.get("label"), "live_recorded_final": x.get("final"), "live_path": x.get("path"),
                     "transactions": w["transactions"], "_live_construction": w.get("_live_construction")})
    man["cycles"][K] = {"checked": len(checked), **dict(c), "tips": len(tips), "tips_failed_rebuild": bad_tips, "windows_built": len(wins)}
    print(K, man["cycles"][K], flush=True)
man["total_checked"] = sum(v["checked"] for v in man["cycles"].values()); man["total_matched"] = len(allw)
json.dump(allw, open(OUTD / "live_windows.json", "w", encoding="utf-8"))
json.dump(man, open(OUTD / "live_windows_manifest.json", "w"), indent=1)
print(man["total_checked"], man["total_matched"])
