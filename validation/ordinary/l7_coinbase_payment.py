"""Do L7 attackers pay the block producer directly instead of through the gas price? All 1,418 cases (31 Oct 2026).

Chain reads, one at a time, cached (../outputs/l7_coinbase_payment_cache.jsonl, derived values only, not the trace):
  eth_getBlockByNumber(block, false) -> miner (fee recipient / coinbase)
  debug_traceTransaction(callTracer) of every L7 attack tx
Direct payment = sum of ETH value of every CALL / CREATE / SELFDESTRUCT frame (top-level included) whose recipient is the
block's miner; DELEGATECALL / STATICCALL / CALLCODE carry no transfer to the callee and are skipped. Frames under a reverted
frame are skipped (their transfer is undone).
Priority fee (paid through the gas price) = (effectiveGasPrice - baseFeePerGas) * gasUsed from the stored receipt and block
(liquidation_s2_blocks_output/blocks.zip); before London (block 12,965,000) the whole gas fee goes to the miner.
usage: l7_coinbase_payment.py [--limit N] -> ../outputs/l7_coinbase_payment.json
"""
import sys as _sys, pathlib as _pl  # repository bootstrap: put paths.py and all section folders on sys.path
_sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / 'paths.py').exists())))
import paths as _paths; _paths.add_to_sys_path()
import json, re, sys, time, zipfile, statistics
from pathlib import Path
from web3 import Web3

HERE = Path(__file__).resolve().parent; OUT = __import__('paths').VALIDATION; T = __import__("paths").MINING; P2 = __import__('paths').MINING / 'liquidation'
ZIP = T / "liquidation/s2_blocks_output/blocks.zip"
url = __import__('paths').rpc_url()   # ETH_RPC_URL
w3 = Web3(Web3.HTTPProvider(url, request_kwargs={"timeout": 300}))
CACHE = OUT / "l7_coinbase_payment_cache.jsonl"
LONDON, SPLIT = 12_965_000, 13_500_000
TRANSFER_TYPES = {"CALL", "CREATE", "CREATE2", "SELFDESTRUCT"}


def rpc(method, params):
    for k in range(6):
        try:
            time.sleep(0.3 if k == 0 else min(60, 5 * 2 ** k))
            r = w3.provider.make_request(method, params)
            if "result" in r and r["result"] is not None:
                return r["result"]
        except Exception:  # noqa: BLE001
            pass
    return None


def hexint(x):
    return int(x, 16) if isinstance(x, str) else int(x or 0)


def walk(f, miner, out):
    if f.get("error"):
        return
    if f.get("type", "").upper() in TRANSFER_TYPES and (f.get("to") or "").lower() == miner:
        v = hexint(f.get("value") or 0)
        if v:
            out["wei"] += v; out["frames"] += 1
    for c in f.get("calls") or []:
        walk(c, miner, out)


def main():
    limit = int(sys.argv[sys.argv.index("--limit") + 1]) if "--limit" in sys.argv else None
    det = {x["attack_tx"].lower(): x for x in json.load(open(P2 / "s3_output_v2ss/p2a_atomic_sandwich.json", encoding="utf-8"))}
    cases = [str(c["attackTx"]).lower() for c in json.load(open(P2 / "aligned_output/liquidation_atomic_sandwich_aligned.json", encoding="utf-8"))]
    cases = cases[:limit] if limit else cases
    done = {}
    if CACHE.exists():
        for l in open(CACHE, encoding="utf-8"):
            x = json.loads(l); done[x["tx"]] = x
    z = zipfile.ZipFile(ZIP); miners = {}
    with open(CACHE, "a", encoding="utf-8") as f:
        for n, h in enumerate(cases, 1):
            if h in done:
                continue
            d = det[h]; blk = int(d["block"])
            b = json.loads(z.read(f"blocks/block_{blk}.json"))
            rc = {k.lower(): v for k, v in b["receipt_map"].items()}[h]
            gas_used, egp = hexint(rc["gasUsed"]), hexint(rc["effectiveGasPrice"])
            base = hexint(b.get("base_fee_per_gas") or 0) if blk >= LONDON else 0
            if blk not in miners:
                hdr = rpc("eth_getBlockByNumber", [hex(blk), False])
                miners[blk] = hdr["miner"].lower() if hdr else None
            miner, tr = miners[blk], rpc("debug_traceTransaction", [h, {"tracer": "callTracer"}])
            row = {"tx": h, "block": blk, "protocol": d["protocol"], "miner": miner,
                   "priority_fee_wei": (egp - base) * gas_used, "gas_fee_wei": egp * gas_used}
            if miner is None or tr is None:
                row["error"] = "block header failed" if miner is None else "trace failed"
            else:
                o = {"wei": 0, "frames": 0}; walk(tr, miner, o)
                row.update(coinbase_wei=o["wei"], coinbase_frames=o["frames"])
            f.write(json.dumps(row) + "\n"); f.flush(); done[h] = row
            if n % 50 == 0:
                print("done", n, "/", len(cases), flush=True)
    R = [done[h] for h in cases if h in done]
    eth = lambda w: w / 1e18

    def summ(rs):
        ok = [r for r in rs if "error" not in r]; paid = [r for r in ok if r["coinbase_wei"] > 0]
        return {"cases": len(rs), "failed": len(rs) - len(ok), "with_direct_payment": len(paid),
                "share_with_direct_payment": len(paid) / len(ok) if ok else None,
                "direct_payment_eth_median_among_payers": statistics.median(eth(r["coinbase_wei"]) for r in paid) if paid else None,
                "direct_payment_eth_total": sum(eth(r["coinbase_wei"]) for r in paid),
                "priority_fee_eth_median": statistics.median(eth(r["priority_fee_wei"]) for r in ok) if ok else None,
                "priority_fee_eth_total": sum(eth(r["priority_fee_wei"]) for r in ok),
                "direct_payment_exceeds_priority_fee": sum(r["coinbase_wei"] > r["priority_fee_wei"] for r in paid)}
    res = {"all": summ(R), "early_lt_13_5M": summ([r for r in R if r["block"] < SPLIT]),
           "late_ge_13_5M": summ([r for r in R if r["block"] >= SPLIT]),
           "by_protocol": {p: summ([r for r in R if r["protocol"] == p]) for p in sorted({r["protocol"] for r in R})},
           "method": __doc__.split("usage:")[0].strip()}
    out = OUT / ("l7_coinbase_payment.json" if not limit else f"l7_coinbase_payment_limit{limit}.json")
    json.dump(res, open(out, "w", encoding="utf-8"), indent=1)
    print(json.dumps(res["all"], indent=1))


if __name__ == "__main__":
    main()
