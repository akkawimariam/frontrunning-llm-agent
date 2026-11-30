"""Our liquidation front-/back-running split vs Qin, Zhou & Gervais (2022), Table II, on the overlapping scope only.
Overlap: protocols Aave V1, Aave V2, Compound (our Compound_V2); blocks 8,900,000 - 12,965,000 (Qin end = block 12965000,
5 Aug 2021). dYdX is not scanned by us. Our scan covers selected windows only (s2_5 field `window`), so counts are not
complete-coverage counts; shares are the comparable quantity.
Our classes (health_factor.py, eth_call at B_{i-1}): FRONT_RUNNING = already liquidatable at B_{i-1} -> Qin front-running;
BACK_RUNNING = not liquidatable at B_{i-1} -> Qin back-running. Same rule as Qin §IV-B.
L6/L7 placement: join of the aligned L6/L7 attack tx hashes with health_factors.json (transactionHash).
usage: qin_comparison.py -> ../outputs/qin_comparison.json
"""
import sys as _sys, pathlib as _pl  # repository bootstrap: put paths.py and all section folders on sys.path
_sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / 'paths.py').exists())))
import paths as _paths; _paths.add_to_sys_path()
import json, collections
from pathlib import Path

HERE = Path(__file__).resolve().parent; T = __import__("paths").MINING; P2 = __import__('paths').MINING / 'liquidation'
QIN_END = 12965000; PROTOS = {"Aave_V1": "Aave V1", "Aave_V2": "Aave V2", "Compound_V2": "Compound"}
QIN = {"Aave V2": (4085, 2347), "Aave V1": (4331, 601), "Compound": (6119, 3168), "dYdX": (8603, 1803), "Total": (23138, 7919)}


def main():
    hf = json.load(open(P2 / "s2_5_output/health_factors.json", encoding="utf-8"))
    ov = [r for r in hf if r["blockNumber"] <= QIN_END and r["protocol"] in PROTOS]
    by = collections.defaultdict(collections.Counter); byw = collections.defaultdict(collections.Counter)
    for r in ov:
        by[PROTOS[r["protocol"]]][r["classification"]] += 1; byw[r["window"]][r["classification"]] += 1
    tot = collections.Counter(r["classification"] for r in ov)
    share = lambda c: c["FRONT_RUNNING"] / (c["FRONT_RUNNING"] + c["BACK_RUNNING"])
    ours = {p: {"front_running": c["FRONT_RUNNING"], "back_running": c["BACK_RUNNING"], "unknown": c.get("UNKNOWN", 0),
                "front_share": share(c)} for p, c in by.items()}
    ours["Total (3 protocols)"] = {"front_running": tot["FRONT_RUNNING"], "back_running": tot["BACK_RUNNING"], "front_share": share(tot)}
    qin = {p: {"front_running": f, "back_running": b, "front_share": f / (f + b)} for p, (f, b) in QIN.items()}
    f3 = sum(QIN[p][0] for p in ("Aave V1", "Aave V2", "Compound")); b3 = sum(QIN[p][1] for p in ("Aave V1", "Aave V2", "Compound"))
    qin["Total (same 3 protocols)"] = {"front_running": f3, "back_running": b3, "front_share": f3 / (f3 + b3)}
    idx = {r["transactionHash"].lower(): r for r in hf}
    place = {}
    for lab, f in (("L6", "liquidation_oracle_displacement_aligned.json"), ("L7", "liquidation_atomic_sandwich_aligned.json")):
        cases = json.load(open(P2 / "aligned_output" / f, encoding="utf-8")); c_all = collections.Counter(); c_ov = collections.Counter()
        for c in cases:
            r = idx.get(str(c["attackTx"]).lower())
            k = r["classification"] if r else "not_joined"; c_all[k] += 1
            if r and r["blockNumber"] <= QIN_END and r["protocol"] in PROTOS:
                c_ov[k] += 1
        place[lab] = {"all_cases": dict(c_all), "in_overlap_scope": dict(c_ov), "n": len(cases), "source": f"work/mining/liquidation/aligned_output/{f}"}
    out = {"scope": {"protocols": list(PROTOS.values()), "blocks": [8900000, QIN_END],
                     "our_windows_in_scope": {w: dict(c) for w, c in byw.items()},
                     "note": "our scan covers windows only (BLK_THU 8.9M-10.2M, CTRL_STEADY 10.9M-11.4M, MAY_2021 12.0M-12.65M, "
                             "MID_2021 from 12.65M, cut at 12,965,000); Qin cover every liquidation from protocol inception"},
           "qin_table_II": qin, "ours_overlap": ours, "our_events_in_scope": len(ov),
           "l6_l7_placement": place,
           "sources": {"ours": "work/mining/liquidation/s2_5_output/health_factors.json fields protocol, blockNumber, window, classification",
                       "qin": "Qin et al. 2022, Table II (row alignment checked with pdftotext -raw)"}}
    json.dump(out, open(__import__('paths').VALIDATION / "qin_comparison.json", "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
