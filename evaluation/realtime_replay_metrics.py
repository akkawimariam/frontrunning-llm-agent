"""final3_metrics.py -- paper metrics of the final run (2026-10-07).

  fin3D_<range>   : option D (skip windows contained in a checked window), real-time paced, strict rule
  fin3ref_<range> : every window checked, back-to-back (reference for alarm retention)

Strict rule: a block is done only when ALL its windows are decided. Arrival = the block's real chain timestamp.
Tuning stretches (option D was chosen on these): recent_a, range_c, c4_b. The other 17 are held out.
Output: results/FINAL3_METRICS.json + results/FINAL3_METRICS.md"""
import sys as _sys, pathlib as _pl  # repository bootstrap: put paths.py and all section folders on sys.path
_sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / 'paths.py').exists())))
import paths as _paths; _paths.add_to_sys_path()
import json, gzip, sys, collections, statistics as st
from pathlib import Path
HERE = Path(__file__).resolve().parent
import ref_live as RL
REC = RL.SIM / "recordings"
RANGES = "c2_a c2_b c2_c c2_d c3_a c3_b c3_c c3_d c4_a c4_b c4_c c4_d c5_a c5_b c5_c c5_d range_b range_c range_d recent_a".split()
TUNE = {"recent_a", "range_c", "c4_b"}
q = lambda xs, p: sorted(xs)[int(p * (len(xs) - 1))]


def S(xs):
    return {"mean": round(st.mean(xs), 2), "median": round(st.median(xs), 2), "p90": round(q(xs, .9), 2),
            "p95": round(q(xs, .95), 2), "max": round(max(xs), 2), "share_le_12s": round(sum(x <= 12 for x in xs) / len(xs), 3),
            "n": len(xs)} if xs else None


def load(tag, r):
    p = _paths.REALTIME / f"{tag}_{r}.jsonl"
    return sorted(map(json.loads, open(p, encoding="utf-8")), key=lambda x: x["tip"]) if p.exists() else []


def tstamps(r):
    ts = {}
    with gzip.open(REC / f"{r}.rpc.jsonl.gz", "rt", encoding="utf-8") as f:
        for l in f:
            d = json.loads(l)
            if d["k"].startswith("eth_getBlockByNumber|"):
                res = (json.loads(d["r"]) if isinstance(d["r"], str) else d["r"]).get("result") or {}
                if res.get("number") and res.get("timestamp"):
                    ts[int(res["number"], 16)] = int(res["timestamp"], 16)
    return ts


def block_stats(rows, ts):
    o = collections.defaultdict(list)
    for x in rows:
        W = x["windows"]; m = x.get("metrics") or {}
        rt = max((w["t_done"] for w in W), default=0.0)       # arrival -> last window decided (incl. waiting)
        gap = ts.get(x["tip"] + 1, ts[x["tip"]] + 12) - ts[x["tip"]]
        o["rt"].append(rt); o["ok"].append(rt <= gap); o["gap"].append(gap)
        o["gpu"].append(x["gpu_busy_s"]); o["build"].append(x["build_s"]); o["prep"].append(m.get("prompt_prep_s") or 0)
        o["windows"].append(len(W)); o["pub"] += [w["t_decided"] for w in W if w["published"]]
        o["raw"] += [w["t_done"] for w in W if w["label"] not in ("benign", "parse_fail", "None")]
        for k in ("gpu_energy_wh", "gpu_power_mean_w", "gpu_util_mean", "gpu_mem_max_mib", "gpu_temp_max_c", "sys_cpu_mean",
                  "sys_ram_used_gb_max", "computed_tokens", "reused_tokens"):
            if m.get(k) is not None:
                o["m_" + k].append(m[k])
    return o


def summarise(o):
    n = len(o["rt"])
    res = {"blocks": n, "done_before_next_block": round(sum(o["ok"]) / n, 3),
           "done_within_24s": round(sum(x <= 24 for x in o["rt"]) / n, 3),
           "block_latency_realtime_s": S(o["rt"]), "gpu_busy_per_block_s": S(o["gpu"]),
           "window_build_s": S(o["build"]), "prompt_prep_s": S(o["prep"]),
           "windows_checked_per_block": round(st.mean(o["windows"]), 1),
           "time_to_published_alarm_s": S(o["pub"]), "time_to_raw_alarm_s": S(o["raw"]),
           "published_alarms": len(o["pub"]), "missed_slot_blocks": sum(g > 12 for g in o["gap"])}
    res["resources"] = {k[2:]: round(st.mean(v), 3) for k, v in o.items() if k.startswith("m_")}
    for k in ("m_gpu_mem_max_mib", "m_gpu_temp_max_c", "m_sys_ram_used_gb_max"):
        if o.get(k):
            res["resources"][k[2:] + "_peak"] = max(o[k])
    return res


def retention(r):
    """fate of every alarm published by the full reference run, in the option-D run"""
    wins = {}
    for l in open(REC / f"{r}.windows.jsonl", encoding="utf-8"):
        d = json.loads(l); wins[RL.window_digest(d["window"])] = d["window"]
    TX = lambda dg: frozenset(x.get("hash") for x in (wins.get(dg) or {}).get("transactions", []))
    F = {x["tip"]: x for x in load("fin3ref", r)}; D = {x["tip"]: x for x in load("fin3D", r)}
    c = collections.Counter()
    if not F or not D:
        return c
    dpub = [(t, w["final"], TX(w["digest"])) for t, x in D.items() for w in x["windows"] if w["published"]]
    for t, x in F.items():
        if t not in D:
            continue
        dw = {w["digest"]: w for w in D[t]["windows"]}
        for w in x["windows"]:
            if w["digest"] in dw:
                c["windows_in_both"] += 1; c["same_decision"] += dw[w["digest"]]["final"] == w["final"]
            if not w["published"]:
                continue
            c["ref_published"] += 1
            if w["digest"] in dw and dw[w["digest"]]["published"]:
                c["kept_same_window"] += 1; continue
            s = TX(w["digest"]); cov = [p for p in dpub if t - 3 <= p[0] <= t and s <= p[2]]
            if any(p[1] == w["final"] for p in cov):
                c["kept_via_containing_window"] += 1
            elif cov:
                c["relabelled"] += 1
            elif any(p[2] & s for p in dpub):
                c["lost_tx_still_flagged"] += 1
            else:
                c["lost_unflagged"] += 1
    c["D_published"] = len(dpub)
    sk = _paths.REALTIME / f"fin3D_{r}_skipped.jsonl"
    if sk.exists():
        rs = [json.loads(l)["reason"] for l in open(sk, encoding="utf-8")]
        c["skipped"] = len(rs); c["skipped_prev_block"] = rs.count("prev_block"); c["skipped_same_block"] = rs.count("same_block")
    c["checked"] = sum(len(x["windows"]) for x in D.values())
    return c


out = {"per_range": {}, "groups": {}}
G = {"ALL": collections.defaultdict(list), "held_out": collections.defaultdict(list), "tuning": collections.defaultdict(list)}
GR = {"ALL": collections.Counter(), "held_out": collections.Counter(), "tuning": collections.Counter()}
REF = collections.defaultdict(list)
for r in RANGES:
    rows = load("fin3D", r)
    if not rows:
        continue
    ts = tstamps(r); o = block_stats(rows, ts); ret = retention(r)
    ref = load("fin3ref", r)
    out["per_range"][r] = {"set": "tuning" if r in TUNE else "held_out", "first_block": rows[0]["tip"], "last_block": rows[-1]["tip"],
                           **summarise(o), "alarm_retention": dict(ret),
                           "reference_gpu_busy_per_block_s": S([x["gpu_busy_s"] for x in ref]) if ref else None}
    for g in ("ALL", "tuning" if r in TUNE else "held_out"):
        for k, v in o.items():
            G[g][k] += v
        GR[g].update(ret)
    for x in ref:
        REF["gpu"].append(x["gpu_busy_s"]); REF["windows"].append(len(x["windows"]))
        if (x.get("metrics") or {}).get("gpu_energy_wh") is not None:
            REF["energy"].append(x["metrics"]["gpu_energy_wh"])
for g in G:
    if not G[g]["rt"]:
        continue
    R = GR[g]; res = summarise(G[g]); res["alarm_retention"] = dict(R)
    if R.get("ref_published"):
        kept = R["kept_same_window"] + R["kept_via_containing_window"]
        res["alarm_retention"]["kept_same_label_share"] = round(kept / R["ref_published"], 4)
        res["alarm_retention"]["tx_still_flagged_share"] = round((kept + R["relabelled"] + R["lost_tx_still_flagged"]) / R["ref_published"], 4)
    if R.get("windows_in_both"):
        res["alarm_retention"]["decision_agreement"] = round(R["same_decision"] / R["windows_in_both"], 5)
    out["groups"][g] = res
if REF["gpu"]:
    out["reference_all_windows_back_to_back"] = {"blocks": len(REF["gpu"]), "gpu_busy_per_block_s": S(REF["gpu"]),
                                                 "windows_per_block": round(st.mean(REF["windows"]), 1),
                                                 "energy_wh_per_block": round(st.mean(REF["energy"]), 3) if REF["energy"] else None}
json.dump(out, open(_paths.REALTIME / "FINAL3_METRICS.json", "w"), indent=1)

# ---- markdown summary
L = ["# Final real-time run (strict rule) -- option D", "",
     "| set | blocks | done before next block | mean s | median s | p90 s | p95 s | worst s | within 24 s | alarms kept (same label) | tx still flagged | energy Wh/block |",
     "|---|---|---|---|---|---|---|---|---|---|---|---|"]
for g, v in out["groups"].items():
    b = v["block_latency_realtime_s"]; a = v["alarm_retention"]
    L.append(f"| {g} | {v['blocks']} | {v['done_before_next_block']:.1%} | {b['mean']} | {b['median']} | {b['p90']} | {b['p95']} | {b['max']} | "
             f"{v['done_within_24s']:.1%} | {a.get('kept_same_label_share', float('nan')):.1%} | {a.get('tx_still_flagged_share', float('nan')):.1%} | "
             f"{v['resources'].get('gpu_energy_wh', float('nan'))} |")
L += ["", "| range | set | blocks | done before next | mean s | p90 s | worst s | windows checked/block | published |", "|---|---|---|---|---|---|---|---|---|"]
for r, v in out["per_range"].items():
    b = v["block_latency_realtime_s"]
    L.append(f"| {r} | {v['set']} | {v['blocks']} | {v['done_before_next_block']:.0%} | {b['mean']} | {b['p90']} | {b['max']} | {v['windows_checked_per_block']} | {v['published_alarms']} |")
(_paths.REALTIME / "FINAL3_METRICS.md").write_text("\n".join(L) + "\n", encoding="utf-8")
print("\n".join(L))
print(json.dumps(out["groups"].get("ALL", {}), indent=1))
