"""Per-block CSV + replay-protocol metrics for live_final (read-only on project files)."""
import sys as _sys, pathlib as _pl  # repository bootstrap: put paths.py and all section folders on sys.path
_sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / 'paths.py').exists())))
import paths as _paths; _paths.add_to_sys_path()
import json, csv, sys, statistics as st
from pathlib import Path
R = Path(sys.argv[1]); OUT = Path(sys.argv[2]); BUILD = Path(sys.argv[3])
q = lambda xs, p: sorted(xs)[int(p * (len(xs) - 1))]
def S(xs, gaps=None):
    d = {"blocks": len(xs), "mean": round(st.mean(xs), 2), "median": round(st.median(xs), 2), "p90": round(q(xs, .9), 2),
         "p95": round(q(xs, .95), 2), "worst": round(max(xs), 2), "share_le_12s": round(sum(x <= 12 for x in xs) / len(xs), 3)}
    if gaps is not None:
        d["share_before_next_block"] = round(sum(x <= g for x, g in zip(xs, gaps)) / len(xs), 3)
    return d
rows = {x["tip"]: x for x in map(json.loads, open(R / "live_final.jsonl", encoding="utf-8"))}
log = {x["tip"]: x for x in map(json.loads, open(R / "live_final_livelog.jsonl", encoding="utf-8")) if "error" not in x}
build = {int(r["block"]): float(r["window_build_s_offline"]) for r in csv.DictReader(open(BUILD))} if BUILD.exists() else {}
tips = sorted(set(rows) & set(log)); ts = {t: log[t].get("ts_chain") for t in log}
med_build = st.median(build.values()) if build else 0.55   # no offline build times -> replay FINAL3 mean window build (0.55 s)
out = []
for t in tips:
    r, l = rows[t], log[t]; W = r["windows"]; m = r.get("metrics") or {}
    end = max((w["t_done"] for w in W), default=l["ready_after_arrival_s"])
    detect = max(0.0, end - l["start_wait_s"] - l["fetch_build_s"])
    nd = l["arrival"] - l["ts_chain"]; gap = (ts.get(t + 1) - ts[t]) if ts.get(t + 1) else 12
    b = build.get(t)
    out.append({"block": t, "chain_timestamp": l["ts_chain"], "node_delay_s": round(nd, 3), "start_wait_s": l["start_wait_s"],
                "fetch_build_s_live": l["fetch_build_s"], "window_build_s_offline": b if b is not None else "",
                "fetch_s_est": round(l["fetch_build_s"] - b, 3) if b is not None else "",
                "rpc_calls": l["rpc_calls"], "rpc_latency_sum_s": l.get("rpc_latency_sum_s"),
                "prompt_prep_s": l.get("prompt_prep_s"), "gpu_model_s": round(sum(w["verdict_s"] for w in W), 3), "gpu_busy_s": r.get("gpu_busy_s"),
                "detection_excl_build_s": round(detect, 3), "detection_incl_build_s": round(detect + b, 3) if b is not None else "",
                "e2e_from_arrival_s": round(end, 3), "e2e_from_chain_ts_s": round(end + nd, 3), "gap_to_next_block_s": gap,
                "detection_incl_build_before_next_block": int(detect + b <= gap) if b is not None else "",
                "windows_built": l["windows_built"], "windows_checked": l["windows_checked"],
                "raw_alarms": sum(w["label"] not in ("benign", "parse_fail", "None") for w in W), "published": sum(w["published"] for w in W),
                "gpu_energy_wh": m.get("gpu_energy_wh"), "gpu_power_mean_w": m.get("gpu_power_mean_w"), "gpu_util_mean": m.get("gpu_util_mean"),
                "gpu_mem_max_mib": m.get("gpu_mem_max_mib"), "gpu_temp_max_c": m.get("gpu_temp_max_c"), "sys_cpu_mean": m.get("sys_cpu_mean"),
                "sys_ram_used_gb_max": m.get("sys_ram_used_gb_max")})
with open(OUT / "live_final_per_block.csv", "w", newline="") as f:
    wr = csv.DictWriter(f, fieldnames=list(out[0])); wr.writeheader(); wr.writerows(out)
col = lambda k, rows_=out: [o[k] for o in rows_ if o[k] not in ("", None)]
cov = [o for o in out if o["window_build_s_offline"] != ""]
G = [o["gap_to_next_block_s"] for o in out]
res = {"blocks": len(out), "first_block": tips[0], "last_block": tips[-1], "gaps_in_sequence": sum(1 for a, b in zip(tips, tips[1:]) if b != a + 1),
       "start_arrival_unix": log[tips[0]]["arrival"], "end_unix": log[tips[-1]]["arrival"] + out[-1]["e2e_from_arrival_s"],
       "detection_excl_build_all": S(col("detection_excl_build_s"), G),
       "detection_incl_build_covered": None if not cov else S(col("detection_incl_build_s", cov), [o["gap_to_next_block_s"] for o in cov]),
       "detection_excl_build_same_covered_blocks": None if not cov else S(col("detection_excl_build_s", cov), [o["gap_to_next_block_s"] for o in cov]),
       "detection_incl_build_all_estimate": S([o["detection_excl_build_s"] + (o["window_build_s_offline"] if o["window_build_s_offline"] != "" else med_build) for o in out], G),
       "e2e_from_arrival": {**S(col("e2e_from_arrival_s"), G), "share_le_24s": round(sum(x <= 24 for x in col("e2e_from_arrival_s")) / len(out), 3)},
       "e2e_from_chain_ts": S(col("e2e_from_chain_ts_s"), G),
       "node_delay_s": S(col("node_delay_s")), "fetch_build_live_s": S(col("fetch_build_s_live")),
       "window_build_offline_s": S(col("window_build_s_offline", cov)) if cov else None, "fetch_est_s": S(col("fetch_s_est", cov)) if cov else None,
       "covered_blocks": len(cov), "covered_range": [cov[0]["block"], cov[-1]["block"]] if cov else None,
       "first_block_warmup": out[0], "without_first_3": S([o["detection_excl_build_s"] for o in out[3:]], G[3:]),
       "means": {k: round(st.mean(col(k)), 3) for k in ["start_wait_s", "prompt_prep_s", "gpu_model_s", "gpu_busy_s", "rpc_calls", "windows_built", "windows_checked",
                                                       "raw_alarms", "published", "gpu_energy_wh", "gpu_power_mean_w", "gpu_util_mean", "gpu_mem_max_mib", "sys_cpu_mean", "sys_ram_used_gb_max"]},
       "rpc_calls_median": st.median(col("rpc_calls")), "gpu_mem_peak_mib": max(col("gpu_mem_max_mib")), "gpu_temp_peak_c": max(col("gpu_temp_max_c")),
       "ram_peak_gb": max(col("sys_ram_used_gb_max")), "totals": {"raw_alarms": sum(col("raw_alarms")), "published": sum(col("published"))},
       "start_wait_gt_1s_blocks": sum(1 for x in col("start_wait_s") if x > 1),
       "backlog_thirds_e2e_mean": [round(st.mean(col("e2e_from_arrival_s")[i * len(out) // 3:(i + 1) * len(out) // 3]), 2) for i in range(3)]}
fb = [json.loads(l) for l in open(R / "live_final_feedback_log.jsonl", encoding="utf-8")]
lay = [x["layer_ms"] - x["receipts_fetch_ms"] for x in fb]; rf = [x["receipts_fetch_ms"] for x in fb if x["receipts_fetch_ms"]]
res["publish_layer_per_alarm_ms"] = {"alarms": len(fb), "median": st.median(lay), "mean": round(st.mean(lay), 2), "p95": q(lay, .95), "max": max(lay),
                                     "per_block_total_s_mean": round(sum(lay) / 1000 / len(out), 3),
                                     "receipt_fetch_alarms": len(rf), "receipt_fetch_ms_median": st.median(rf) if rf else None}
json.dump(res, open(OUT / "live_final_stats.json", "w"), indent=1)
print(json.dumps(res, indent=1)[:9000])
