"""L6 / L7 vs the other liquidations of the same scan windows (24 Oct 2026), stored data only.

Events: 2- Mining liquidation cases/s1_events_output/raw_events.json = all 55,244 liquidation events of the scan windows
  (Aave V1 LiquidationCall, Aave V2 LiquidationCall, Compound V2 LiquidateBorrow). Liquidator = the event's liquidator
  field (Aave V1 data word 3, Aave V2 data word 2, Compound data word 0) = the address that called the lending pool.
Blocks: thesis not needed/liquidation_s2_blocks_output/blocks.zip (all txs + receipts of the scanned blocks).
Groups (unit = liquidation event; a tx with several events counts each):
  L6 = events in the attack txs of liquidation_oracle_displacement_aligned.json minus the 339 removed for L7 overlap
       (0- Datasets/label6_removed_due_to_label7_overlap.json) -> 5,643 cases
  L7 = events in the attack txs of liquidation_atomic_sandwich_aligned.json (1,418 cases)
  other = all remaining events; sub-group "other, Qin front-running" = other events whose block-state class in
       s2_5_output/health_factors.json is FRONT_RUNNING (already liquidatable one block earlier)
Measures (none is an L6 / L7 detector condition)
  concentration: share of events by liquidators with >= 2 events in the group; top-1 / top-10 liquidator share
  contract liquidator: the event's liquidator differs from the tx sender (the pool was called by a contract)
  overlap: share of a group's liquidators (and of its events) that also liquidate in 'other' / 'other, Qin front-running'
  flash loan: the tx receipt holds an Aave V1 / Aave V2 FlashLoan, Balancer V2 FlashLoan or Uniswap V3 Flash event
       (the same four topics phase10_atomic_sandwich_detector.find_flashloan_info uses; dYdX flash loans are not covered)
usage: l6_l7_vs_other_liquidations.py -> ../outputs/l6_l7_vs_other_liquidations.json
"""
import sys as _sys, pathlib as _pl  # repository bootstrap: put paths.py and all section folders on sys.path
_sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / 'paths.py').exists())))
import paths as _paths; _paths.add_to_sys_path()
import json, zipfile, collections
from pathlib import Path

HERE = Path(__file__).resolve().parent; OUT = __import__('paths').VALIDATION; T = __import__("paths").MINING; P2 = __import__('paths').MINING / 'liquidation'
ZIP = T / "liquidation/s2_blocks_output/blocks.zip"
WORD = {"0x56864757fd5b1fc9f38f5f3a981cd8ae512ce41b902cf73fc506ee369c6bc237": 3,   # Aave V1 LiquidationCall
        "0xe413a321e8681d831f4dbccbca790d2952b56f977908e45be37335533e005286": 2,   # Aave V2 LiquidationCall
        "0x298637f684da70674f26509b10f07ec2fbc77a335ab1e7d6215a4b2484d8bb52": 0}   # Compound LiquidateBorrow
FLASH = {"0xad4daf91ba7261ab19c575ffb8e4d028bf1f7fc20c9440fafbc2473486ae565a", "0x631042c832b07452973831137f2d73e395028b44b250dedc5abb0ee766e168ac",
         "0x0d7d75e01ab95780d3cd1c8ec0dd6c2ce19e3a20427eec8bf53283b6fb8e95f0", "0xbdbdb71d7860376ba52b25a5028beea23581364a40522f6bcfb86bb1f2dca633"}


def conc(ev):
    c = collections.Counter(e["liq"] for e in ev); n = len(ev); top = [v for _, v in c.most_common(10)]
    return {"events": n, "liquidators": len(c), "share_by_repeat_liquidators_pct": 100 * sum(v for v in c.values() if v >= 2) / n,
            "top1_share_pct": 100 * top[0] / n, "top10_share_pct": 100 * sum(top) / n}


def main():
    ev = json.load(open(P2 / "s1_events_output/raw_events.json", encoding="utf-8"))
    hf = {(r["transactionHash"].lower(), r["logIndex"]): r["classification"] for r in json.load(open(P2 / "s2_5_output/health_factors.json", encoding="utf-8"))}
    l6 = {str(c["attackTx"]).lower() for c in json.load(open(P2 / "aligned_output/liquidation_oracle_displacement_aligned.json", encoding="utf-8"))}
    rm = json.load(open(__import__("paths").DATASET / "label6_removed_due_to_label7_overlap.json", encoding="utf-8"))
    rm = rm if isinstance(rm, list) else rm.get("removed", rm.get("entries", []))
    l6 -= {str(r.get("attackTx") or r.get("hash")).lower() for r in rm}
    l7 = {str(c["attackTx"]).lower() for c in json.load(open(P2 / "aligned_output/liquidation_atomic_sandwich_aligned.json", encoding="utf-8"))}
    z = zipfile.ZipFile(ZIP); names = {int(n.split("block_")[1][:-5]): n for n in z.namelist() if n.endswith(".json")}
    txinfo = {}; missing_blocks = 0
    for bn in sorted({int(e["blockNumber"]) for e in ev}):
        if bn not in names:
            missing_blocks += 1; continue
        b = json.loads(z.read(names[bn])); rmap = b["receipt_map"]
        for t in b["transactions"]:
            r = rmap.get(t["hash"]) or {}
            txinfo[t["hash"].lower()] = {"from": t["from"].lower(), "to": (t.get("to") or "").lower(),
                                         "flash": any((lg.get("topics") or [""])[0] in FLASH for lg in r.get("logs", []))}
    rows = []
    for e in ev:
        h = e["transactionHash"].lower(); d = e["data"][2:]; w = WORD[e["topics"][0]]
        liq = "0x" + d[64 * w + 24:64 * (w + 1)].lower(); ti = txinfo.get(h)
        rows.append({"tx": h, "liq": liq, "protocol": e["protocol"], "info": ti, "hf": hf.get((h, int(e["logIndex"]))),
                     "group": "L6" if h in l6 else "L7" if h in l7 else "other"})
    G = {g: [r for r in rows if r["group"] == g] for g in ("L6", "L7", "other")}
    G["other_qin_front_running"] = [r for r in G["other"] if r["hf"] == "FRONT_RUNNING"]
    liqs = {g: {r["liq"] for r in v} for g, v in G.items()}
    res = {"events_total": len(ev), "blocks_missing_in_zip": missing_blocks, "events_without_tx_data": sum(r["info"] is None for r in rows),
           "cases": {"L6_attack_txs": len(l6), "L7_attack_txs": len(l7),
                     "L6_txs_found_in_events": len({r["tx"] for r in G["L6"]}), "L7_txs_found_in_events": len({r["tx"] for r in G["L7"]})},
           "groups": {}}
    for g, v in G.items():
        wi = [r for r in v if r["info"]]
        res["groups"][g] = conc(v) | {
            "by_protocol": dict(collections.Counter(r["protocol"] for r in v)),
            "contract_liquidator_pct": 100 * sum(r["liq"] != r["info"]["from"] for r in wi) / len(wi),
            "flash_loan_tx_pct": 100 * sum(r["info"]["flash"] for r in wi) / len(wi),
            "flash_loan_txs": len({r["tx"] for r in wi if r["info"]["flash"]}),
            "liquidators_also_in_other_pct": 100 * len(liqs[g] & liqs["other"]) / len(liqs[g]) if g in ("L6", "L7") else None,
            "events_by_liquidators_also_in_other_pct": 100 * sum(r["liq"] in liqs["other"] for r in v) / len(v) if g in ("L6", "L7") else None,
            "liquidators_also_in_other_qin_front_pct": 100 * len(liqs[g] & liqs["other_qin_front_running"]) / len(liqs[g]) if g in ("L6", "L7") else None,
            "events_by_liquidators_also_in_other_qin_front_pct": 100 * sum(r["liq"] in liqs["other_qin_front_running"] for r in v) / len(v) if g in ("L6", "L7") else None}
    res["L6_L7_liquidator_overlap"] = {"shared": len(liqs["L6"] & liqs["L7"]), "L6": len(liqs["L6"]), "L7": len(liqs["L7"])}
    json.dump(res, open(OUT / "l6_l7_vs_other_liquidations.json", "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
