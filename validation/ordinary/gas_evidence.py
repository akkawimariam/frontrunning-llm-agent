"""Gas evidence for Section 4.2 (26 Oct 2026). Stored block files only.

Gas ratio = the transaction's effective gas price / the median effective gas price of all transactions in its block.
Effective gas price = receipt effectiveGasPrice, else tx gasPrice, else maxFeePerGas (the L6 detector's
get_effective_gas_price / compute_block_gas_median). Unit = transaction. Period split at block 13,500,000.
1. L4 (buy.zip blocks): attacker tx of the strict (908) / cross-block (952) / equal-gas (502) groups
   (bose_agreement.l4_case first failing condition) vs the 3,721 ordinary purchases of Table 4.5, selected exactly as in
   l4_relaxed_vs_strict.py.
2./3. Liquidations (liquidation_s2_blocks_output/blocks.zip): L6 and L7 liquidation txs vs the Table 4.8 comparison group
   (other liquidation events with a relevant price update earlier in the same block; per-event rows from
   l6_l7_race_signatures.py -> outputs/l6_l7_race_events.jsonl), events collapsed to distinct transactions.
   L6 is compared with the comparison transactions that also have gas ratio >= 1.0 (the L6 detector's H4 gate).
usage: gas_evidence.py -> ../outputs/gas_evidence.json
"""
import sys as _sys, pathlib as _pl  # repository bootstrap: put paths.py and all section folders on sys.path
_sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / 'paths.py').exists())))
import paths as _paths; _paths.add_to_sys_path()
import json, zipfile, statistics, collections
from pathlib import Path
import numpy as np
from compare_bose import l4_case, T, SRC

OUT = __import__('paths').VALIDATION
BUY = T / "nft/s2_blocks_output/blocks/buy.zip"
LIQ = T / "liquidation/s2_blocks_output/blocks.zip"
WYVERN = "0x7be8076f4ea4a4ad08075c2508e481d6c946d12b"
MATCHED = "0xc4109843e0b7d514e4c093114b863f8e7d8d9a458c372cd51bfe526b588006c9"
TRANSFER = "0xddf252ad1be2c89b69c2b068fc378daa952ba7f163c4a11628f55a4df523b3ef"
SPLIT = 13_500_000
GROUPS = {"caught": "strict", "cross_block": "cross_block", "equal_gas_price": "equal_gas"}
hx = lambda v: int(v, 16) if isinstance(v, str) and v.startswith("0x") else int(v or 0)
addr = lambda topic: "0x" + topic[-40:].lower()


def egp(t, r):
    return hx((r or {}).get("effectiveGasPrice")) or hx(t.get("gasPrice")) or hx(t.get("maxFeePerGas"))


def block_ratios(b):
    rm = {k.lower(): v for k, v in b["receipt_map"].items()}
    gp = {t["hash"].lower(): egp(t, rm.get(t["hash"].lower())) for t in b["transactions"]}
    med = statistics.median([v for v in gp.values() if v > 0])
    return {h: v / med for h, v in gp.items()}, rm


def stats(items):
    """items: list of (gas_ratio, block)."""
    def s(xs):
        r = np.array(xs)
        return {"n": int(len(r)), "median_ratio": float(np.median(r)) if len(r) else None,
                "gt_1_0_pct": 100 * float((r > 1.0).mean()) if len(r) else None, "gt_1_5_pct": 100 * float((r > 1.5).mean()) if len(r) else None,
                "gt_2_0_pct": 100 * float((r > 2.0).mean()) if len(r) else None}
    return {"all": s([g for g, _ in items]), "before_13_5M": s([g for g, b in items if b < SPLIT]),
            "from_13_5M": s([g for g, b in items if b >= SPLIT])}


def l4():
    l4c = json.load(open(T / SRC["L4"], encoding="utf-8")); cases = []
    for c in l4c:
        g = GROUPS.get(l4_case(c)[2])
        if g:
            cases.append({"group": g, "attacker": c["attacker_tx"]["from"].lower(), "victim": c["victim_tx"]["from"].lower(),
                          "a_hash": c["attacker_tx"]["hash"].lower(), "v_hash": c["victim_tx"]["hash"].lower(),
                          "contract": c["classification"]["nft_contract"].lower(),
                          "a_block": int(c["attacker_tx"]["blockNumber"]), "v_block": int(c["victim_tx"]["blockNumber"])})
    all_l4_tx = {x for c in cases for x in (c["a_hash"], c["v_hash"])}
    per_block = collections.defaultdict(lambda: {"contracts": set(), "people": set()})
    for c in cases:
        for b in {c["a_block"], c["v_block"]}:
            per_block[b]["contracts"].add(c["contract"]); per_block[b]["people"] |= {c["attacker"], c["victim"]}
    z = zipfile.ZipFile(BUY); ratio = {}; ordinary, seen = [], set()
    for bn, info in sorted(per_block.items()):
        b = json.loads(z.read(f"buy/block_{bn}.json")); rr, rm = block_ratios(b)
        for h, v in rr.items():
            ratio[h] = (v, bn)
        for t in b["transactions"]:                                   # ordinary purchases: same rule as l4_relaxed_vs_strict.py
            h = t["hash"].lower(); r = rm.get(h) or {}
            if h in all_l4_tx or h in seen or hx(r.get("status", "0x0")) != 1:
                continue
            logs = r.get("logs", [])
            if not any(lg["address"].lower() == WYVERN and lg["topics"][0] == MATCHED for lg in logs):
                continue
            nft = [addr(lg["topics"][2]) for lg in logs if lg["topics"][0] == TRANSFER and len(lg["topics"]) == 4 and lg["address"].lower() in info["contracts"]]
            for buyer in nft:
                if buyer in info["people"]:
                    continue
                seen.add(h); ordinary.append(ratio[h]); break
    out = {g: stats([ratio[c["a_hash"]] for c in cases if c["group"] == g]) for g in ("strict", "cross_block", "equal_gas")}
    out["ordinary_purchases"] = stats(ordinary)
    return out


def liquidations():
    ev = [json.loads(l) for l in open(OUT / "l6_l7_race_events.jsonl", encoding="utf-8")]
    grp = {"L6": {}, "L7": {}, "comparison": {}}
    for e in ev:
        g = e["group"] if e["group"] in ("L6", "L7") else ("comparison" if e["gap"] is not None else None)
        if g:
            grp[g][e["tx"]] = (e["block"], e["protocol"])
    z = zipfile.ZipFile(LIQ); names = {int(n.split("block_")[1][:-5]): n for n in z.namelist() if n.endswith(".json")}
    ratio = {}
    for bn in sorted({b for d in grp.values() for b, _ in d.values()}):
        rr, _ = block_ratios(json.loads(z.read(names[bn])))
        ratio.update(rr)
    item = lambda d, keep=lambda h: True: [(ratio[h], b) for h, (b, p) in d.items() if keep(h)]
    out = {"events_to_txs": {g: {"events": sum(1 for e in ev if (e["group"] == g if g != "comparison" else (e["group"] == "other" and e["gap"] is not None))),
                                 "transactions": len(d)} for g, d in grp.items()}}
    for g in ("L7", "L6", "comparison"):
        out[g] = stats(item(grp[g]))
        out[g + "_by_protocol"] = {p: stats(item({h: v for h, v in grp[g].items() if v[1] == p})) for p in ("Aave_V1", "Aave_V2", "Compound_V2")}
    ge1 = {h: v for h, v in grp["comparison"].items() if ratio[h] >= 1.0}
    out["comparison_ratio_ge_1"] = stats(item(ge1))
    out["comparison_ratio_ge_1_share_pct"] = {"all": 100 * len(ge1) / len(grp["comparison"]),
                                              "before_13_5M": 100 * sum(b < SPLIT for b, _ in ge1.values()) / max(1, sum(b < SPLIT for b, _ in grp["comparison"].values())),
                                              "from_13_5M": 100 * sum(b >= SPLIT for b, _ in ge1.values()) / max(1, sum(b >= SPLIT for b, _ in grp["comparison"].values()))}
    out["L6_ratio_ge_1_share_pct"] = 100 * sum(ratio[h] >= 1.0 for h in grp["L6"]) / len(grp["L6"])
    # L6 has Aave cases only, so the protocol-matched gated comparison is Aave V1 + V2
    out["comparison_ratio_ge_1_aave_only"] = stats(item({h: v for h, v in ge1.items() if v[1] != "Compound_V2"}))
    out["comparison_ratio_ge_1_by_protocol"] = {p: stats(item({h: v for h, v in ge1.items() if v[1] == p})) for p in ("Aave_V1", "Aave_V2", "Compound_V2")}
    return out


def main():
    res = {"L4": l4(), "liquidations": liquidations(),
           "coinbase_payment": "not computable: the stored block files have no fee-recipient (miner) field and no internal-transfer traces"}
    json.dump(res, open(OUT / "gas_evidence.json", "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
