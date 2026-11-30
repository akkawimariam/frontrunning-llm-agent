"""L7 mechanism on all 1,418 cases (25 Oct 2026), stored data only (receipts in liquidation_s2_blocks_output/blocks.zip).

Cases: aligned L7 attack txs (liquidation_atomic_sandwich_aligned.json) joined with the detector output
(s3_output_v2ss/p2a_atomic_sandwich.json: protocol, liq_log_index, pre_liq_swap_log_indices).
a. Swap before the liquidation. For every pre-liquidation swap log (emitter = pool, or the Balancer vault), the ERC-20
   Transfer logs of the tx with log index < the liquidation log give the tokens paid INTO that emitter (sold) and paid
   OUT of it (bought). Position assets: Aave = collateral / debt reserve of the LiquidationCall; Compound = underlying of
   the collateral cToken / of the emitting (borrowed) cToken, by symbol (asset_address_symbols.json, leading 'c'
   dropped, WETH -> ETH). Category: buys debt only / sells collateral only / both / other (neither, or a token
   without a stored symbol).
b. Flash loan in the same tx, detectable from logs: Aave V1 / V2 FlashLoan, Balancer V2 FlashLoan, Uniswap V3 Flash
   events; dYdX Solo (0x1e0447b1...): the SoloMargin contract both sends and receives the same token in the tx;
   flash swap: a Uniswap V2 / V3 pool pays a token out before the liquidation log and its Swap log comes after it.
c. Relevant price update (same rule as Table 4.8 / l6_l7_race_signatures.py): in an earlier tx of the same block;
   inside the liquidation tx before the liquidation log; none found.
d. Price source vs traded pool: the traded emitters are compared with every price-source / oracle address stored for
   these assets (the 65-case check l7_liquidatable_cause_sample.json, Chainlink feed map oracle_contract_descriptions.json)
   and with Uniswap V2 / V3 pool use by the protocol oracle (Compound's anchor) -- see the md for what this can and
   cannot show.
usage: l7_mechanism.py -> ../outputs/l7_mechanism.json
"""
import sys as _sys, pathlib as _pl  # repository bootstrap: put paths.py and all section folders on sys.path
_sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / 'paths.py').exists())))
import paths as _paths; _paths.add_to_sys_path()
import json, re, zipfile, collections
from pathlib import Path
from web3 import Web3

HERE = Path(__file__).resolve().parent; OUT = __import__('paths').VALIDATION; T = __import__("paths").MINING; P2 = __import__('paths').MINING / 'liquidation'
ZIP = T / "liquidation/s2_blocks_output/blocks.zip"
TRANSFER = "0xddf252ad1be2c89b69c2b068fc378daa952ba7f163c4a11628f55a4df523b3ef"
AU = "0x0559884fd3a460db3073b7fc896cc77986f16e378210ded43186175bf646fc5f"
FLASH = {"0xad4daf91ba7261ab19c575ffb8e4d028bf1f7fc20c9440fafbc2473486ae565a": "Aave V1",
         "0x631042c832b07452973831137f2d73e395028b44b250dedc5abb0ee766e168ac": "Aave V2",
         "0x0d7d75e01ab95780d3cd1c8ec0dd6c2ce19e3a20427eec8bf53283b6fb8e95f0": "Balancer V2",
         "0xbdbdb71d7860376ba52b25a5028beea23581364a40522f6bcfb86bb1f2dca633": "Uniswap V3 flash"}
V2SWAP = "0xd78ad95fa46c994b6551d0da85fc275fe613ce37657fb8d5e3d130840159d822"
V3SWAP = "0xc42079f94a6350d7e6235f29174924f928cc2ac818eb64fed8004e115fbcca67"
SOLO = "0x1e0447b19bb6ecfdae1e4ae1694b0c3659614e4e"
LIQ = {"0x56864757fd5b1fc9f38f5f3a981cd8ae512ce41b902cf73fc506ee369c6bc237", "0xe413a321e8681d831f4dbccbca790d2952b56f977908e45be37335533e005286",
       "0x298637f684da70674f26509b10f07ec2fbc77a335ab1e7d6215a4b2484d8bb52"}
CPU, CPU2, CPU_STR, OPEN_WRITE = "0x46eec4e0", "0xac9b6bb0", "0x159e83f4", "0x4d3f5aa9"
hx = lambda v: int(v, 16) if isinstance(v, str) else int(v)
a40 = lambda t: "0x" + t[-40:].lower()


def norm(s):
    s = (s or "").upper()
    return {"WETH": "ETH", "WBTC": "BTC", "WBTC2": "BTC"}.get(s, s)


def main():
    sym = {k.lower(): v for k, v in json.load(open(__import__("paths").ASSET_SYMBOLS)).items() if v}
    desc = {k.lower(): v for k, v in json.load(open(__import__("paths").ORACLE_DESCRIPTIONS)).items() if v}
    feed_base = {a: norm(re.split(r"\s*/\s*", d)[0]) for a, d in desc.items()}
    tsym = lambda a, comp=False: norm(sym.get(a, "")[1:] if comp and sym.get(a, "").startswith("c") else sym.get(a, ""))
    k = lambda s: Web3.keccak(text=s).hex().replace("0x", "")
    det = {x["attack_tx"].lower(): x for x in json.load(open(P2 / "s3_output_v2ss/p2a_atomic_sandwich.json", encoding="utf-8"))}
    cases = [str(c["attackTx"]).lower() for c in json.load(open(P2 / "aligned_output/liquidation_atomic_sandwich_aligned.json", encoding="utf-8"))]
    sample = json.load(open(__import__('paths').VALIDATION / "l7_liquidatable_cause_sample.json", encoding="utf-8"))["cases"]
    src_addr = set()
    for c in sample:
        for v in (c.get("price_source") or {}).values():
            for kk in ("oracle", "source", "aggregator"):
                if v.get(kk):
                    src_addr.add(v[kk].lower())
    src_addr |= set(desc)
    z = zipfile.ZipFile(ZIP); rows = []; traded_pools = set()
    for h in cases:
        d = det[h]; proto = d["protocol"]; bn = int(d["block"]); hz = d["heuristics"]
        b = json.loads(z.read(f"blocks/block_{bn}.json")); rm = {kk.lower(): v for kk, v in b["receipt_map"].items()}
        txs = sorted(b["transactions"], key=lambda t: hx(t["transactionIndex"])); r = rm[h]; logs = r["logs"]
        li_log = int(hz["liq_log_index"]); pos = {hx(lg["logIndex"]): j for j, lg in enumerate(logs)}
        liq = logs[pos[li_log]]
        if proto == "Compound_V2":
            dd = liq["data"][2:]; coll, debt = tsym("0x" + dd[192 + 24:256], True), tsym(liq["address"].lower(), True)
        else:
            coll, debt = tsym(a40(liq["topics"][1])), tsym(a40(liq["topics"][2]))
        before = [lg for lg in logs if hx(lg["logIndex"]) < li_log]
        tr = [(lg["address"].lower(), a40(lg["topics"][1]), a40(lg["topics"][2])) for lg in before if lg["topics"] and lg["topics"][0] == TRANSFER and len(lg["topics"]) == 3]
        bought, sold = set(), set()
        for si in hz.get("pre_liq_swap_log_indices") or []:
            em = logs[pos[int(si)]]["address"].lower(); traded_pools.add(em)
            sold |= {tsym(tok) or tok for tok, f, to in tr if to == em}
            bought |= {tsym(tok) or tok for tok, f, to in tr if f == em}
        bd, sc = debt in bought, coll in sold
        cat = "both" if bd and sc else "buys_debt_only" if bd else "sells_collateral_only" if sc else "other"
        # flash loans
        fl = {FLASH[lg["topics"][0]] for lg in logs if lg["topics"] and lg["topics"][0] in FLASH}
        alltr = [(hx(lg["logIndex"]), lg["address"].lower(), a40(lg["topics"][1]), a40(lg["topics"][2])) for lg in logs if lg["topics"] and lg["topics"][0] == TRANSFER and len(lg["topics"]) == 3]
        if any(f == SOLO for _, tok, f, to in alltr) and any(to == SOLO for _, tok, f, to in alltr):
            fl.add("dYdX Solo")
        for lg in logs:
            if lg["topics"] and lg["topics"][0] in (V2SWAP, V3SWAP) and hx(lg["logIndex"]) > li_log:
                pool = lg["address"].lower()
                if any(f == pool and i < li_log for i, tok, f, to in alltr):
                    fl.add("flash swap (Uniswap V2/V3)")
        # price update
        syms = {s for s in (coll, debt) if s}; hashes = {k(s) for s in syms}; strs = set(syms)
        def relevant(lg):
            t0 = lg["topics"][0].lower() if lg["topics"] else ""
            if t0 == AU:
                return feed_base.get(lg["address"].lower()) in syms
            data = (lg.get("data") or "").lower()
            if t0.startswith(CPU) or t0.startswith(CPU2):
                return any(x in " ".join(lg["topics"][1:]).lower() + data for x in hashes)
            if t0.startswith(CPU_STR) or t0.startswith(OPEN_WRITE):
                return any(s.encode().hex().ljust(64, "0") in data for s in strs)
            return False
        li = hx(next(t["transactionIndex"] for t in txs if t["hash"].lower() == h))
        earlier = any(relevant(lg) for t in txs if hx(t["transactionIndex"]) < li for lg in (rm.get(t["hash"].lower()) or {}).get("logs", []))
        in_tx = any(relevant(lg) for lg in before)
        rows.append({"proto": proto, "cat": cat, "coll": coll, "debt": debt, "flash": sorted(fl), "earlier": earlier, "in_tx": in_tx, "syms_ok": bool(coll and debt),
                     "pools_are_price_sources": sorted({logs[pos[int(si)]]["address"].lower() for si in hz.get("pre_liq_swap_log_indices") or []} & src_addr)})
    def summ(rs):
        n = len(rs); C = collections.Counter
        return {"cases": n, "swap_category": dict(C(r["cat"] for r in rs)),
                "swap_category_pct": {kk: 100 * v / n for kk, v in C(r["cat"] for r in rs).items()},
                "flash_loan_any_pct": 100 * sum(bool(r["flash"]) for r in rs) / n,
                "flash_loan_by_kind": dict(C(f for r in rs for f in r["flash"])),
                "price_update": {"earlier_tx_same_block": sum(r["earlier"] for r in rs), "inside_liquidation_tx": sum(r["in_tx"] for r in rs),
                                 "both": sum(r["earlier"] and r["in_tx"] for r in rs), "none": sum(not r["earlier"] and not r["in_tx"] for r in rs)},
                "missing_asset_symbol": sum(not r["syms_ok"] for r in rs),
                # 'sells collateral' when the collateral is ETH = paying WETH (the usual funding currency) into the swap
                "both_or_sells_coll_by_collateral": dict(C(r["coll"] for r in rs if r["cat"] in ("both", "sells_collateral_only"))),
                "both_or_sells_coll_with_flash_loan": sum(bool(r["flash"]) for r in rs if r["cat"] in ("both", "sells_collateral_only")),
                "collateral_debt_pairs_top": [f"{a}->{b}: {n}" for (a, b), n in C((r["coll"], r["debt"]) for r in rs).most_common(8)],
                "traded_pool_is_a_stored_price_source": sum(bool(r["pools_are_price_sources"]) for r in rs)}
    res = {"all": summ(rows), "by_protocol": {p: summ([r for r in rows if r["proto"] == p]) for p in ("Aave_V1", "Aave_V2", "Compound_V2")},
           "distinct_traded_emitters": len(traded_pools), "stored_price_source_addresses": len(src_addr)}
    json.dump(res, open(OUT / "l7_mechanism.json", "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
