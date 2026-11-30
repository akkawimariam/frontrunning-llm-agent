"""L6 / L7 race signatures vs other liquidations (24 Oct 2026), stored data only (block files with receipts).

Events and groups as in l6_l7_vs_other_liquidations.py (unit = liquidation event; L6 5,643 cases, L7 1,418, other =
the rest of the 55,244 events of the scan windows). Blocks: thesis not needed/liquidation_s2_blocks_output/blocks.zip.

Relevant price update (same rule for every group): a log in the liquidation's block that is
  - a Chainlink AnswerUpdated whose feed description (2- Mining liquidation cases/oracle_contract_descriptions.json,
    the L6 detector's map) has a base symbol equal to a position asset, or
  - a Compound oracle price log (PriceUpdated(bytes32,uint256) = 0x46eec4e0..., or topic prefix 0xac9b6bb0 as in the
    65-case L7 check) carrying keccak(symbol) of a position asset, or a 2020-feed PriceUpdated(string,uint256)
    (0x159e83f4) / Open Oracle Write (0x4d3f5aa9) whose data holds the asset symbol as an ABI string.
  Compound-topic events whose cTokens are not in the stored symbol map (12,193 'other' events, most likely markets
  of Compound forks emitting the same LiquidateBorrow event) have no position assets and cannot be matched.
  Position assets: Aave = collateral + debt reserve from the event; Compound = the collateral cToken and the emitting
  (borrowed) cToken. Symbols from asset_address_symbols.json, normalised: leading 'c' of cTokens dropped, WETH -> ETH,
  WBTC / WBTC2 -> BTC (feed bases normalised the same way). Feeds missing from the description map (older aggregators)
  cannot be attributed and count as not relevant.
Measures
  gap: liquidation tx index - index of the LAST relevant update in an earlier tx of the same block (1 = directly behind)
  in-tx update: a relevant update inside the liquidation tx itself (e.g. Compound cases that post prices), reported apart
  failed competitors: other txs in the same block with status 0 whose calldata contains the borrower address
    (catches bot-contract calls); 'direct' = of those, calls of liquidationCall (0x00a718a9) or liquidateBorrow
    (0xf5e3c462 / 0xaae40a2a). Also successful competing liquidations of the same borrower (other txs).
  Payment to the block producer: not computable (block files hold no fee recipient and no internal-transfer traces).
Matched control: 'other' events with a relevant update earlier in the same block.
usage: l6_l7_race_signatures.py -> ../outputs/l6_l7_race_signatures.json, ../outputs/l6_l7_race_events.jsonl
"""
import sys as _sys, pathlib as _pl  # repository bootstrap: put paths.py and all section folders on sys.path
_sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / 'paths.py').exists())))
import paths as _paths; _paths.add_to_sys_path()
import json, re, zipfile, collections
from pathlib import Path
import numpy as np
from web3 import Web3

HERE = Path(__file__).resolve().parent; OUT = __import__('paths').VALIDATION; T = __import__("paths").MINING; P2 = __import__('paths').MINING / 'liquidation'
ZIP = T / "liquidation/s2_blocks_output/blocks.zip"
AU = "0x0559884fd3a460db3073b7fc896cc77986f16e378210ded43186175bf646fc5f"
CPU = "0x46eec4e0"; CPU2 = "0xac9b6bb0"
CPU_STR = "0x159e83f4"; OPEN_WRITE = "0x4d3f5aa9"   # PriceUpdated(string,uint256) of the 2020 Compound price feed; Open Oracle Write
LIQ = {"0x56864757fd5b1fc9f38f5f3a981cd8ae512ce41b902cf73fc506ee369c6bc237": "Aave_V1",
       "0xe413a321e8681d831f4dbccbca790d2952b56f977908e45be37335533e005286": "Aave_V2",
       "0x298637f684da70674f26509b10f07ec2fbc77a335ab1e7d6215a4b2484d8bb52": "Compound_V2"}
DIRECT = ("0x00a718a9", "0xf5e3c462", "0xaae40a2a")
hx = lambda v: int(v, 16) if isinstance(v, str) else int(v)


def norm(s):
    s = (s or "").upper()
    s = {"WETH": "ETH", "WBTC": "BTC", "WBTC2": "BTC"}.get(s, s)
    return s


def decode(lg):
    p = LIQ[lg["topics"][0]]; d = lg["data"][2:]
    if p == "Compound_V2":
        return p, "0x" + d[64 + 24:128], {"0x" + d[192 + 24:256], lg["address"].lower()}
    return p, "0x" + lg["topics"][3][-40:], {"0x" + lg["topics"][1][-40:], "0x" + lg["topics"][2][-40:]}


def main():
    desc = {k.lower(): v for k, v in json.load(open(__import__("paths").ORACLE_DESCRIPTIONS)).items() if v}
    sym = {k.lower(): v for k, v in json.load(open(__import__("paths").ASSET_SYMBOLS)).items() if v}
    def asset_syms(addrs, proto):
        out = set()
        for a in addrs:
            s = sym.get(a.lower(), "")
            if proto == "Compound_V2" and s[:1] == "c":
                s = s[1:]
            if s:
                out.add(norm(s))
        return out
    feed_base = {a: norm(re.split(r"\s*/\s*", d)[0]) for a, d in desc.items()}
    k256 = {}
    def khash(s):
        if s not in k256:
            k256[s] = Web3.keccak(text=s).hex().replace("0x", "")
        return k256[s]

    ev = json.load(open(P2 / "s1_events_output/raw_events.json", encoding="utf-8"))
    l6 = {str(c["attackTx"]).lower() for c in json.load(open(P2 / "aligned_output/liquidation_oracle_displacement_aligned.json", encoding="utf-8"))}
    l6 -= {str(r["attackTx"]).lower() for r in json.load(open(__import__("paths").DATASET / "label6_removed_due_to_label7_overlap.json", encoding="utf-8"))}
    l7 = {str(c["attackTx"]).lower() for c in json.load(open(P2 / "aligned_output/liquidation_atomic_sandwich_aligned.json", encoding="utf-8"))}
    by_block = collections.defaultdict(list)
    for e in ev:
        by_block[int(e["blockNumber"])].append(e)
    z = zipfile.ZipFile(ZIP); names = {int(n.split("block_")[1][:-5]): n for n in z.namelist() if n.endswith(".json")}
    rows = []
    for bn in sorted(by_block):
        b = json.loads(z.read(names[bn])); rm = {k.lower(): v for k, v in b["receipt_map"].items()}
        txs = sorted(b["transactions"], key=lambda t: hx(t["transactionIndex"]))
        for e in by_block[bn]:
            h = e["transactionHash"].lower(); proto, bor, addrs = decode(e); syms = asset_syms(addrs, proto)
            hashes = {khash(s) for s in syms} | ({khash("WBTC")} if "BTC" in syms else set())
            strs = syms | ({"WBTC"} if "BTC" in syms else set())
            li = next(hx(t["transactionIndex"]) for t in txs if t["hash"].lower() == h)
            def relevant(lg):
                t0 = lg["topics"][0].lower() if lg["topics"] else ""
                if t0 == AU:
                    return feed_base.get(lg["address"].lower()) in syms
                if t0.startswith(CPU) or t0.startswith(CPU2):
                    blob = " ".join(lg["topics"][1:]).lower() + (lg.get("data") or "").lower()
                    return any(x in blob for x in hashes)
                if t0.startswith(CPU_STR) or t0.startswith(OPEN_WRITE):   # 2020 price feed: symbol as an ABI string
                    data = (lg.get("data") or "").lower()
                    return any(s.encode().hex().ljust(64, "0") in data for s in strs)
                return False
            last_rel, any_upd, in_tx, failed, failed_direct, succ = None, False, False, 0, 0, 0
            for t in txs:
                i = hx(t["transactionIndex"]); r = rm.get(t["hash"].lower()) or {}
                logs = r.get("logs", [])
                if i < li:
                    if any(relevant(lg) for lg in logs):
                        last_rel = i
                    any_upd = any_upd or any(lg["topics"] and lg["topics"][0].lower() in (AU,) for lg in logs)
                if i == li:
                    in_tx = any(relevant(lg) for lg in logs)
                    continue
                if hx(r.get("status", "0x1")) == 0 and bor[2:] in (t.get("input") or "").lower():
                    failed += 1; failed_direct += (t.get("input") or "")[:10].lower() in DIRECT
                if hx(r.get("status", "0x0")) == 1 and any(lg["topics"] and lg["topics"][0] in LIQ and decode(lg)[1] == bor for lg in logs):
                    succ += 1
            rows.append({"tx": h, "group": "L6" if h in l6 else "L7" if h in l7 else "other", "protocol": proto, "block": bn,
                         "gap": None if last_rel is None else li - last_rel, "in_tx": in_tx, "any_chainlink_before": any_upd,
                         "failed": failed, "failed_direct": failed_direct, "succ_competitors": succ, "syms": bool(syms)})

    def summ(rs):
        n = len(rs); g = np.array([r["gap"] for r in rs if r["gap"] is not None]); f = np.array([r["failed"] for r in rs])
        out = {"events": n, "with_relevant_update_before_pct": 100 * len(g) / n if n else None,
               "in_tx_relevant_update_pct": 100 * np.mean([r["in_tx"] for r in rs]) if n else None,
               "failed_competitor_pct": 100 * float((f > 0).mean()) if n else None,
               "failed_competitors_per_case_mean": float(f.mean()) if n else None,
               "failed_competitors_per_case_when_any_mean": float(f[f > 0].mean()) if (f > 0).any() else 0.0,
               "failed_direct_call_pct": 100 * np.mean([r["failed_direct"] > 0 for r in rs]) if n else None,
               "successful_competitor_pct": 100 * np.mean([r["succ_competitors"] > 0 for r in rs]) if n else None,
               "no_asset_symbol": sum(not r["syms"] for r in rs)}
        if len(g):
            out |= {"gap_eq_1_pct": 100 * float((g == 1).mean()), "gap_2_5_pct": 100 * float(((g >= 2) & (g <= 5)).mean()),
                    "gap_gt_5_pct": 100 * float((g > 5).mean()), "gap_median": float(np.median(g)), "n_gap": int(len(g))}
        return out
    G = {g: [r for r in rows if r["group"] == g] for g in ("L6", "L7", "other")}
    G["other_matched"] = [r for r in G["other"] if r["gap"] is not None]
    res = {"groups": {g: summ(v) for g, v in G.items()},
           "by_protocol": {f"{g}|{p}": summ([r for r in v if r["protocol"] == p]) for g, v in G.items()
                           for p in ("Aave_V1", "Aave_V2", "Compound_V2") if any(r["protocol"] == p for r in v)},
           "L7_compound_in_tx": summ([r for r in G["L7"] if r["protocol"] == "Compound_V2" and r["in_tx"]]),
           "coinbase_payment": "not computable from stored data: block files have no fee-recipient field and no traces of internal ETH transfers"}
    json.dump(res, open(OUT / "l6_l7_race_signatures.json", "w"), indent=1)
    with open(OUT / "l6_l7_race_events.jsonl", "w") as f:   # per-event rows (group, gap) for gas_evidence.py
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
