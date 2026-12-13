"""Decision-time breakdown, throughput and backlog for a run of agent/realtime.py (timed replay or live). Read-only.

usage: python evaluation/realtime_breakdown.py RUN.jsonl OUT_PREFIX [--offline-build OFFLINE_LIVELOG]

Decision time of a block D = time from its release (replay) / arrival at our node poller (live) until its LAST checked
window is decided. For that last-decided window, D is split exactly into:
  start_wait      arrival -> producer starts on the block (previous block still being fetched/built)        [livelog]
  node_fetch      RPC time inside fetch+build (live only: fetch+build minus the comms-free rebuild of the same block
                  from the recorded node data, --offline-build); replay: 0 (data is local)
  construction    window construction (comms-free); prompt_prep = tokenisation/prompt text
  queue_prev      GPU busy with windows of EARLIER blocks before this block's first window starts
  queue_same      model time of earlier windows of the SAME block run before the last window starts
  queue_interleaved  rest of the span from this block's first to its last window start: windows of OTHER blocks
                  processed in between (scheduler interleaving) and GPU gaps
  model_own       the last window's own model time (verdict_s)
  verification    t_decided - t_done of the last window (post-model checks before the decision is recorded)
  other           residual (scheduling gaps, process messaging); should be small
(construction + prompt_prep + start_wait + node_fetch = the time until the block is ready = livelog ready_after_*.)
Per-block model time (all its windows) and the post layer / receipt time are reported alongside.

Throughput: blocks produced per minute (chain timestamps of the processed block range) vs blocks finished per minute
(t_end of each block); backlog at each block's arrival = blocks arrived earlier and not yet finished, and windows queued
(checked windows of unfinished earlier blocks not yet done). Trend by thirds of the run.
"""
import json, sys, csv, statistics as st
from pathlib import Path

run = Path(sys.argv[1]); out = Path(sys.argv[2])
off = Path(sys.argv[sys.argv.index("--offline-build") + 1]) if "--offline-build" in sys.argv else None
rows = [json.loads(l) for l in open(run, encoding="utf-8")]
ll = {}
p_ll = run.with_name(run.stem + "_livelog.jsonl")
if p_ll.exists():
    for l in open(p_ll, encoding="utf-8"):
        r = json.loads(l)
        if "tip" in r and "error" not in r:
            ll[r["tip"]] = r
offb = {}
if off and off.exists():
    for l in open(off, encoding="utf-8"):
        r = json.loads(l); offb[r["tip"]] = r
live = any("arrival" in v for v in ll.values())

per = []
for r in rows:
    W = r.get("windows") or []
    if not W:
        continue
    L = ll.get(r["tip"], {})
    last = max(W, key=lambda w: w["t_decided"])
    first = min(W, key=lambda w: w["t_done"] - w["verdict_s"])
    s_first = first["t_done"] - first["verdict_s"]                  # GPU starts this block (s from t_start)
    s_last = last["t_done"] - last["verdict_s"]
    D = last["t_decided"]
    start_wait = L.get("start_wait_s", 0.0) or 0.0
    fb = L.get("fetch_build_s", L.get("build_s", r.get("build_s"))) or 0.0
    prep = L.get("prompt_prep_s") or (r.get("metrics") or {}).get("prompt_prep_s") or 0.0
    if live and r["tip"] in offb:
        constr = offb[r["tip"]]["build_s"]; fetch = max(0.0, fb - constr)
    elif live:
        constr, fetch = None, None
    else:
        constr, fetch = fb, 0.0
    ready = start_wait + fb + prep
    q_prev = max(0.0, s_first - ready)
    span = max(0.0, s_last - max(s_first, ready))
    q_same = sum(w["verdict_s"] for w in W if w is not last and (w["t_done"] - w["verdict_s"]) < s_last)   # same-block windows run before the last one
    q_same = min(q_same, span); q_inter = span - q_same                     # rest of the span: other blocks' windows interleaved / gaps
    own = last["verdict_s"]
    ver = last["t_decided"] - last["t_done"]
    other = D - (ready + q_prev + q_same + q_inter + own + ver)
    per.append({"block": r["tip"], "decision_s": round(D, 3), "start_wait_s": round(start_wait, 3),
                "node_fetch_s": None if fetch is None else round(fetch, 3),
                "construction_s": None if constr is None else round(constr, 3),
                "fetch_plus_construction_s": round(fb, 3), "prompt_prep_s": round(prep, 3),
                "queue_prev_blocks_s": round(q_prev, 3), "queue_same_block_s": round(q_same, 3), "queue_interleaved_s": round(q_inter, 3),
                "model_own_s": round(own, 3), "verification_s": round(ver, 3), "other_s": round(other, 3),
                "model_block_total_s": round(sum(w["verdict_s"] for w in W), 3), "windows": len(W),
                "layer_s": r.get("layer_s"), "receipts_fetch_s": r.get("receipts_fetch_s"),
                "t_arrival": r["t_start"], "t_end": r.get("t_end"), "ts_chain": L.get("ts_chain")})

def mean(k):
    v = [p[k] for p in per if p[k] is not None]
    return {"mean": round(st.mean(v), 3), "p50": round(st.median(v), 3), "p95": round(sorted(v)[int(0.95 * (len(v) - 1))], 3),
            "n": len(v)} if v else None

comp = ["start_wait_s", "node_fetch_s", "construction_s", "fetch_plus_construction_s", "prompt_prep_s", "queue_prev_blocks_s",
        "queue_same_block_s", "queue_interleaved_s", "model_own_s", "verification_s", "other_s"]
res = {"run": str(run), "mode": "live" if live else "replay", "blocks": len(per),
       "decision_s": mean("decision_s"), "components": {k: mean(k) for k in comp},
       "share_of_mean_decision": {}, "model_block_total_s": mean("model_block_total_s"), "layer_s": mean("layer_s"),
       "receipts_fetch_s": mean("receipts_fetch_s")}
Dm = res["decision_s"]["mean"]
for k in comp:
    if k != "fetch_plus_construction_s" and res["components"][k]:
        res["share_of_mean_decision"][k] = round(res["components"][k]["mean"] / Dm, 3)

# throughput + backlog
per.sort(key=lambda p: p["block"])
ends = sorted(p["t_end"] for p in per if p["t_end"])
dur_min = (max(ends) - min(p["t_arrival"] for p in per)) / 60
arr_span = (max(p["t_arrival"] for p in per) - min(p["t_arrival"] for p in per)) / 60
ts = [p["ts_chain"] for p in per if p["ts_chain"]]
chain_span = (max(ts) - min(ts)) / 60 if len(ts) > 1 else None
blocks_range = per[-1]["block"] - per[0]["block"] + 1
for p in per:
    a = p["t_arrival"]
    p["backlog_blocks_at_arrival"] = sum(1 for q in per if q["t_arrival"] < a and (q["t_end"] or 0) > a)
n = len(per); thirds = [per[:n // 3], per[n // 3: 2 * n // 3], per[2 * n // 3:]]
res["throughput"] = {
    "block_range": [per[0]["block"], per[-1]["block"]], "blocks_in_range": blocks_range, "blocks_with_checked_windows": n,
    "blocks_produced_per_min_chain": round(blocks_range / chain_span, 3) if chain_span else None,
    "blocks_arrived_per_min": round((n - 1) / arr_span, 3) if arr_span else None,
    "blocks_finished_per_min": round(n / dur_min, 3) if dur_min else None,
    "drain_after_last_arrival_s": round(max(ends) - max(p["t_arrival"] for p in per), 1),
}
res["backlog"] = {
    f"third_{i + 1}": {"decision_mean_s": round(st.mean(p["decision_s"] for p in T), 2),
                       "queue_prev_mean_s": round(st.mean(p["queue_prev_blocks_s"] for p in T), 2),
                       "backlog_blocks_mean": round(st.mean(p["backlog_blocks_at_arrival"] for p in T), 2),
                       "backlog_blocks_max": max(p["backlog_blocks_at_arrival"] for p in T)} for i, T in enumerate(thirds) if T}
x = list(range(n)); y = [p["queue_prev_blocks_s"] for p in per]
mx, my = st.mean(x), st.mean(y)
res["backlog"]["queue_prev_slope_s_per_100_blocks"] = round(100 * sum((a - mx) * (b - my) for a, b in zip(x, y)) /
                                                             max(1e-9, sum((a - mx) ** 2 for a in x)), 2)
Path(str(out) + "_breakdown.json").write_text(json.dumps(res, indent=1))
with open(str(out) + "_breakdown_per_block.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(per[0].keys())); w.writeheader(); w.writerows(per)
print(json.dumps(res, indent=1))
