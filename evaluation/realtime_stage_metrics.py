"""Per-block stage timing of a run of agent/realtime.py (live, or timed replay of a recorded live run); Table 7 and Fig. 15.

usage: python evaluation/realtime_stage_metrics.py RUN.jsonl OUT_PREFIX [--offline-build OFFLINE_livelog.jsonl]
  RUN.jsonl            --out file of agent/realtime.py (per block: windows with t_done / t_decided, gpu_busy, metrics)
  RUN_livelog.jsonl    read next to it (live: arrival, fetch+build, RPC; replay: release, build, prompt prep)
  --offline-build      replay-producer livelog of the SAME blocks from the recorded RPC data (comms-free window
                       construction time), to split the live fetch+build into fetch and construction
Writes OUT_PREFIX_per_block.csv and OUT_PREFIX_stats.json.

Stages per block (seconds; all clocks on this PC):
  node_delay      arrival - chain timestamp (live only: the node reports the block this long after its timestamp)
  start_wait      arrival -> producer starts on the block (previous block still being fetched/built)
  fetch_build     live: network fetch + window construction; replay: construction only (comms-free)
  construction    comms-free window construction (replay: measured; live: from --offline-build)
  fetch_est       fetch_build - construction (live, when --offline-build is given)
  prompt_prep     prompt text + tokenisation of the block's checked windows
  model           sum of per-window model time on the GPU (verdict_s)
  gpu_busy        GPU process: first window of the block -> last window done (includes waits between windows)
  verification    last model answer -> last final decision (log tool + guard rules in the post process)
  detection       last model answer - start_wait - fetch_build
  e2e_model_*     last model answer, from arrival / from chain timestamp
  e2e_decided_*   last final decision (after verification), from arrival / from chain timestamp;
                  e2e_decided_from_arrival = the paper's decision time
"""
import argparse, csv, json, statistics as st
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("run"); ap.add_argument("out_prefix"); ap.add_argument("--offline-build", default=None)
a = ap.parse_args()
R = Path(a.run); LOG = R.with_name(R.stem + "_livelog.jsonl")
q = lambda xs, p: sorted(xs)[int(p * (len(xs) - 1))]


def S(xs, gaps=None):
    xs = [x for x in xs if x is not None]
    if not xs:
        return None
    d = {"blocks": len(xs), "mean": round(st.mean(xs), 2), "median": round(st.median(xs), 2), "p90": round(q(xs, .9), 2),
         "p95": round(q(xs, .95), 2), "worst": round(max(xs), 2), "share_le_12s": round(sum(x <= 12 for x in xs) / len(xs), 3)}
    if gaps is not None and len(gaps) == len(xs):
        d["share_before_next_block"] = round(sum(x <= g for x, g in zip(xs, gaps)) / len(xs), 3)
    return d


rows = {x["tip"]: x for x in map(json.loads, open(R, encoding="utf-8"))}
log = {x["tip"]: x for x in map(json.loads, open(LOG, encoding="utf-8")) if "error" not in x}
errors = [x for x in map(json.loads, open(LOG, encoding="utf-8")) if "error" in x]
live = any("arrival" in x for x in log.values())
offb = {}
if a.offline_build and Path(a.offline_build).exists():
    offb = {x["tip"]: x["build_s"] for x in map(json.loads, open(a.offline_build, encoding="utf-8")) if "build_s" in x}
tips = sorted(set(rows) & set(log)); ts = {t: log[t].get("ts_chain") for t in log}
out = []
for t in tips:
    r, l = rows[t], log[t]; W = r["windows"]; m = r.get("metrics") or {}
    t_model = max((w["t_done"] for w in W), default=None); t_dec = max((w["t_decided"] for w in W), default=None)
    if live:
        sw, fb = l["start_wait_s"], l["fetch_build_s"]; nd = l["arrival"] - l["ts_chain"] if l.get("ts_chain") else None
        if t_model is None:
            t_model = t_dec = l["ready_after_arrival_s"]
    else:                                   # replay: t_start = build start; release = paced chain time (or start)
        sw, fb, nd = l["start_wait_s"], l["build_s"], None
        if t_model is None:
            t_model = t_dec = l["ready_after_release_s"] - sw
        t_model, t_dec = t_model + sw, t_dec + sw   # measured from release
    cons = offb.get(t) if live else fb
    gap = (ts.get(t + 1) - ts[t]) if ts.get(t + 1) and ts.get(t) else 12
    detect = max(0.0, t_model - sw - fb)
    out.append({"block": t, "chain_timestamp": ts.get(t), "node_delay_s": round(nd, 3) if nd is not None else "",
                "start_wait_s": sw, "fetch_build_s": fb, "construction_s": cons if cons is not None else "",
                "fetch_est_s": round(fb - cons, 3) if (live and cons is not None) else "",
                "rpc_calls": l.get("rpc_calls", ""), "rpc_latency_sum_s": l.get("rpc_latency_sum_s", ""),
                "prompt_prep_s": l.get("prompt_prep_s"), "model_s": round(sum(w["verdict_s"] for w in W), 3),
                "gpu_busy_s": r.get("gpu_busy_s"), "verification_s": round(t_dec - t_model, 3),
                "layer_s": r.get("layer_s"), "receipts_fetch_s": r.get("receipts_fetch_s"),
                "detection_s": round(detect, 3),
                "e2e_model_from_arrival_s": round(t_model, 3), "e2e_decided_from_arrival_s": round(t_dec, 3),
                "e2e_model_from_chain_ts_s": round(t_model + nd, 3) if nd is not None else "",
                "e2e_decided_from_chain_ts_s": round(t_dec + nd, 3) if nd is not None else "",
                "gap_to_next_block_s": gap, "windows_built": l.get("windows_built", ""), "windows_checked": len(W),
                "fast": sum(w["path"] == "fast" for w in W), "exact": sum(w["path"] == "exact" for w in W),
                "batched": m.get("batched", 0),
                "raw_alarms": sum(w["label"] not in ("benign", "parse_fail", "None") for w in W),
                "published": sum(w["published"] for w in W),
                "gpu_mem_max_mib": m.get("gpu_mem_max_mib"), "gpu_util_mean": m.get("gpu_util_mean"),
                "gpu_power_mean_w": m.get("gpu_power_mean_w"), "gpu_energy_wh": m.get("gpu_energy_wh"),
                "gpu_temp_max_c": m.get("gpu_temp_max_c"), "sys_cpu_mean": m.get("sys_cpu_mean"),
                "sys_ram_used_gb_max": m.get("sys_ram_used_gb_max")})
P = Path(a.out_prefix)
with open(str(P) + "_per_block.csv", "w", newline="") as f:
    wr = csv.DictWriter(f, fieldnames=list(out[0])); wr.writeheader(); wr.writerows(out)
col = lambda k: [o[k] for o in out if o[k] not in ("", None)]
G = [o["gap_to_next_block_s"] for o in out]
mem = col("gpu_mem_max_mib")
res = {"run": str(R), "mode": "live" if live else "replay", "blocks": len(out), "first_block": tips[0] if tips else None,
       "last_block": tips[-1] if tips else None, "build_errors": len(errors),
       "gaps_in_sequence": sum(1 for x, y in zip(tips, tips[1:]) if y != x + 1),
       "node_delay_s": S(col("node_delay_s")), "start_wait_s": S(col("start_wait_s")), "fetch_build_s": S(col("fetch_build_s")),
       "construction_s": S(col("construction_s")), "fetch_est_s": S(col("fetch_est_s")), "prompt_prep_s": S(col("prompt_prep_s")),
       "model_s": S(col("model_s")), "gpu_busy_s": S(col("gpu_busy_s")), "verification_s": S(col("verification_s")),
       "detection_s": S(col("detection_s"), G),
       "e2e_model_from_arrival": S(col("e2e_model_from_arrival_s"), G), "e2e_decided_from_arrival": S(col("e2e_decided_from_arrival_s"), G),
       "e2e_model_from_chain_ts": S(col("e2e_model_from_chain_ts_s"), G), "e2e_decided_from_chain_ts": S(col("e2e_decided_from_chain_ts_s"), G),
       "gpu_mem_mib": {"first": mem[0] if mem else None, "peak": max(mem) if mem else None,
                       "last": mem[-1] if mem else None,
                       "mean_first_tenth": round(st.mean(mem[:max(1, len(mem) // 10)]), 1) if mem else None,
                       "mean_last_tenth": round(st.mean(mem[-max(1, len(mem) // 10):]), 1) if mem else None},
       "totals": {k: sum(col(k)) for k in ("windows_checked", "fast", "exact", "batched", "raw_alarms", "published")},
       "e2e_decided_from_arrival_thirds_mean": [round(st.mean(col("e2e_decided_from_arrival_s")[i * len(out) // 3:(i + 1) * len(out) // 3]), 2)
                                                for i in range(3)] if len(out) >= 3 else None}
json.dump(res, open(str(P) + "_stats.json", "w"), indent=1)
print(json.dumps(res, indent=1)[:5000])
