"""L7: what made the position liquidatable within the liquidation's block? (read-only chain reads, 22 Oct 2026)
Every kept L7 case has health factor >= 1 at the end of the previous block (detector H7: BACK_RUNNING) or no reading.
For each case, from the block's receipts (eth_getBlockReceipts) and eth_call state at the previous block:
  oracle_update   a price update for the collateral or debt asset in an EARLIER transaction of the same block:
                  Chainlink AnswerUpdated from an aggregator whose description names the asset (Aave), or a log of the
                  protocol's own price oracle (Comptroller.oracle(): Compound posts / PriceUpdated) naming the asset
  other_oracle    a price update earlier in the block, but for neither asset (or not attributable)
  position_touch  an earlier transaction in the block emitted a lending-protocol log naming the borrower
                  (borrow, withdraw, repay, redeem, transfer of its aTokens/cTokens, another liquidation)
  none            none of the above
Price source per case: Aave (V1/V2) -> the protocol oracle's getSourceOfAsset(asset) at the previous block and whether
that source is a Chainlink feed (answers description() and latestAnswer()); Compound -> Comptroller.oracle() at the
previous block. Output: l7_liquidatable_cause.json (+ _cache.jsonl, resumable).
usage: l7_liquidatable_cause.py sample|population"""
import sys as _sys, pathlib as _pl  # repository bootstrap: put paths.py and all section folders on sys.path
_sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / 'paths.py').exists())))
import paths as _paths; _paths.add_to_sys_path()
import json, re, sys, time, collections
from pathlib import Path
from web3 import Web3

HERE = __import__('paths').VALIDATION; MV = HERE; T = __import__("paths").MINING
url = __import__('paths').rpc_url()   # ETH_RPC_URL
w3 = Web3(Web3.HTTPProvider(url, request_kwargs={"timeout": 120}))
MODE = sys.argv[1] if len(sys.argv) > 1 else "sample"
CACHE = HERE / f"l7_liquidatable_cause_{MODE}_cache.jsonl"
k256 = lambda s: "0x" + Web3.keccak(text=s).hex().replace("0x", "")
ANSWER_UPDATED = k256("AnswerUpdated(int256,uint256,uint256)")
LIQ = {"0x56864757fd5b1fc9f38f5f3a981cd8ae512ce41b902cf73fc506ee369c6bc237", "0xe413a321e8681d831f4dbccbca790d2952b56f977908e45be37335533e005286",
       "0x298637f684da70674f26509b10f07ec2fbc77a335ab1e7d6215a4b2484d8bb52"}
PROVIDER = {"Aave_V1": "0x24a42fD28C976A61Df5D00D0599C34c4f90748c8", "Aave_V2": "0xB53C1a33016B2DC2fF3653530bfF1848a515c8c5"}
COMPTROLLER = "0x3d9819210A31b4961b30EF54bE2aeD79B9c9Cd3B"
CETH = "0x4ddc2d193948926d02f9b1fe9e1daa0718270ed5"; ETHPH = "0xeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeee"
hx = lambda b: ("0x" + (b.hex() if isinstance(b, (bytes, bytearray)) else str(b)).replace("0x", "")).lower()


def rpc(method, params):
    for k in range(8):
        try:
            time.sleep(0.25 if k == 0 else min(60, 4 * 2 ** k))
            r = w3.provider.make_request(method, params)
            if "result" in r:
                return r["result"]
            if "execution reverted" in str(r.get("error", "")):
                return None
        except Exception as ex:  # noqa: BLE001
            if "429" not in str(ex) and k > 2:
                return None
    return None


def call(to, data, block):
    r = rpc("eth_call", [{"to": Web3.to_checksum_address(to), "data": data}, hex(block)])
    return r if r and r != "0x" else None


def sel(sig):
    return "0x" + Web3.keccak(text=sig)[:4].hex().replace("0x", "")


def addr_word(r, i=0):
    return ("0x" + r[2 + 64 * i + 24: 2 + 64 * (i + 1)]).lower() if r and len(r) >= 2 + 64 * (i + 1) else None


def string_ret(r):
    try:
        if not r:
            return None
        b = bytes.fromhex(r[2:])
        if len(b) == 32:
            return b.rstrip(b"\0").decode("utf-8", "ignore")
        off = int.from_bytes(b[:32], "big"); n = int.from_bytes(b[off:off + 32], "big")
        return b[off + 32: off + 32 + n].decode("utf-8", "ignore")
    except Exception:  # noqa: BLE001
        return None


memo = {}


def m(key, fn):
    if key not in memo:
        memo[key] = fn()
    return memo[key]


def symbol(token, block):
    token = (token or "").lower()
    if token in (ETHPH, "0xc02aaa39b223fe8d0a0e5c4f27ead9083c756cc2"):
        return "ETH"
    return m(("sym", token), lambda: (string_ret(call(token, sel("symbol()"), block)) or token[:10]).upper().replace("W", "", 1) if token else None)


def underlying(ctoken, block):
    ctoken = (ctoken or "").lower()
    if ctoken == CETH:
        return ETHPH
    return m(("und", ctoken), lambda: addr_word(call(ctoken, sel("underlying()"), block)) or ctoken)


def description(aggr, block):
    return m(("desc", aggr), lambda: string_ret(call(aggr, sel("description()"), block)))


def price_source(proto, asset, block):
    if proto.startswith("Aave"):
        oracle = m(("orc", proto, block // 50000), lambda: addr_word(call(PROVIDER[proto], sel("getPriceOracle()"), block)))
        src = addr_word(call(oracle, sel("getSourceOfAsset(address)") + asset[2:].rjust(64, "0"), block)) if oracle and asset else None
        if not src or int(src, 16) == 0:
            return {"oracle": oracle, "source": src, "kind": "no Chainlink source (fallback oracle)" if oracle else "unknown"}
        d = description(src, block); la = call(src, sel("latestAnswer()"), block)
        kind = "Chainlink feed" if (d and la) else "non-Chainlink source"
        return {"oracle": oracle, "source": src, "description": d, "kind": kind}
    oracle = m(("corc", block // 20000), lambda: addr_word(call(COMPTROLLER, sel("oracle()"), block)))
    anchor = call(oracle, sel("anchorPeriod()"), block) if oracle else None
    return {"oracle": oracle, "kind": "Compound UniswapAnchoredView (reported price + TWAP anchor)" if anchor else "Compound posted-price oracle"}


def case(e):
    tx = e["attack_tx"]; block = int(e["block"]); proto = e["protocol"]; bor = e["borrower"].lower()
    rc = rpc("eth_getBlockReceipts", [hex(block)]) or []
    me = next((r for r in rc if r["transactionHash"].lower() == tx.lower()), None)
    if me is None:
        return {"tx": tx, "error": "receipt not found"}
    li = int(me["transactionIndex"], 16)
    coll = e.get("collateral_asset") or ""; debt = e.get("debt_asset") or ""
    if proto == "Compound_V2":
        coll = underlying(coll, block)
        lq = next((lg for lg in me["logs"] if lg["topics"] and lg["topics"][0].lower() in LIQ), None)
        debt = underlying(lq["address"], block) if lq else ""
    syms = {s for s in (symbol(coll, block - 1), symbol(debt, block - 1)) if s}
    oracle_proto = price_source(proto, coll if proto.startswith("Aave") else "", block - 1).get("oracle")
    srcs = set()                                                      # the assets' own Chainlink aggregators (old ones have no description)
    if proto.startswith("Aave"):
        for a in (coll, debt):
            ps_ = price_source(proto, a, block - 1); sa = ps_.get("source")
            if sa and int(sa, 16):
                srcs.add(sa.lower()); ag = addr_word(call(sa, sel("aggregator()"), block - 1))
                if ag:
                    srcs.add(ag)
    hashes = {k256(sym)[2:] for sym in syms} | {k256("ETH")[2:] if "ETH" in syms else ""} - {""}
    upd_assets, upd_other, touches = [], [], []
    padded = "0x" + bor[2:].rjust(64, "0")
    for r in rc:
        if int(r["transactionIndex"], 16) >= li:
            continue
        for lg in r["logs"]:
            t0 = lg["topics"][0].lower() if lg["topics"] else ""
            if t0 == ANSWER_UPDATED:
                d = description(lg["address"].lower(), block) or ""
                base = d.split("/")[0].strip().upper()
                own = lg["address"].lower() in srcs
                (upd_assets if own or base in syms or ("ETH" in syms and base in ("ETH", "WETH")) else upd_other).append(d or lg["address"])
            elif oracle_proto and lg["address"].lower() == oracle_proto:
                blob = (lg.get("data") or "").lower()
                tops = " ".join(t.lower() for t in lg["topics"])
                hit = [s for s in syms if s.encode().hex() in blob or k256(s)[2:] in blob or k256(s)[2:] in tops]
                (upd_assets if hit else upd_other).append(f"protocol oracle log {t0[:10]} {hit}")
            if padded in [t.lower() for t in lg["topics"][1:]] or bor[2:] in (lg.get("data") or "").lower():
                touches.append({"tx_index": int(r["transactionIndex"], 16), "emitter": lg["address"].lower(), "topic0": t0[:10]})
    cat = "oracle_update" if upd_assets else "position_touch" if touches else "other_oracle" if upd_other else "none"
    ps = {"collateral": price_source(proto, coll, block - 1) if proto.startswith("Aave") else price_source(proto, "", block - 1)}
    if proto.startswith("Aave"):
        ps["debt"] = price_source(proto, debt, block - 1)
    return {"tx": tx, "block": block, "protocol": proto, "borrower": bor, "liq_tx_index": li, "assets": sorted(syms), "hf_class": e.get("hf_classification"),
            "category": cat, "oracle_updates_for_assets": upd_assets, "other_price_updates": upd_other[:10], "n_other_price_updates": len(upd_other),
            "position_touches_earlier": touches[:10], "n_position_touches": len(touches), "price_source": ps}


P = json.load(open(T / "liquidation/s3_output_v2ss/p2a_atomic_sandwich.json", encoding="utf-8"))
KEPT = {x["attack_tx"].lower(): x for x in P if x.get("tier") == "CONFIRMED"}
if MODE == "sample":
    smp = json.load(open(HERE / "l7_detector_rule.json", encoding="utf-8"))          # sample row id + atomic tx of all 65 rows
    todo = [(x["sample_id"], KEPT[x["tx"].lower()]) for x in smp]
else:
    todo = list(enumerate(KEPT.values(), 1))
done = {}
if CACHE.exists():
    for l in open(CACHE, encoding="utf-8"):
        x = json.loads(l); done[x["tx"].lower()] = x
with open(CACHE, "a", encoding="utf-8") as f:
    for i, (sid, e) in enumerate(todo, 1):
        if e["attack_tx"].lower() in done:
            continue
        x = case(e); x["sample_id"] = sid; f.write(json.dumps(x) + "\n"); f.flush(); done[e["attack_tx"].lower()] = x
        if i % 25 == 0:
            print("done", i, "/", len(todo), flush=True)
R = [done[e["attack_tx"].lower()] for _, e in todo]
cnt = collections.Counter((x.get("protocol"), x.get("category")) for x in R)
src = collections.Counter((x.get("protocol"), x["price_source"]["collateral"].get("kind")) for x in R if "price_source" in x)
summary = {"cases": len(R), "errors": sum(1 for x in R if "error" in x), "category_by_protocol": {f"{p} | {c}": n for (p, c), n in sorted(cnt.items())},
           "category": dict(collections.Counter(x.get("category") for x in R)), "price_source_by_protocol": {f"{p} | {k}": n for (p, k), n in sorted(src.items())}}
json.dump({"summary": summary, "cases": R}, open(HERE / f"l7_liquidatable_cause_{MODE}.json", "w"), indent=1)
print(json.dumps(summary, indent=1))
