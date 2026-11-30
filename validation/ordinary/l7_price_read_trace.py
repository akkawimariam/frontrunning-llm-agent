"""Does the protocol's price read inside an L7 liquidation touch the pool that was traded? All 1,418 cases (25 Oct 2026).

Chain reads: debug_traceTransaction(callTracer) of every L7 attack tx, one at a time, cached
(../outputs/l7_price_read_trace_cache.jsonl, stores only the derived result, not the trace).
Traded pools = emitters of the swap logs the detector found before the liquidation (pre_liq_swap_log_indices), read from
the stored receipts (liquidation_s2_blocks_output/blocks.zip).
Price reads = call frames whose input starts with getAssetPrice(address) 0xb3596f07 / getAssetsPrices(address[]) 0x9d1b464a
(Aave oracle) or getUnderlyingPrice(address) 0xfc57d4df (Compound oracle). For each price-read frame, all descendant frames are
collected; a case is flagged if any descendant (or the frame itself) is a call to a traded pool.
usage: l7_price_read_trace.py -> ../outputs/l7_price_read_trace.json
"""
import sys as _sys, pathlib as _pl  # repository bootstrap: put paths.py and all section folders on sys.path
_sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / 'paths.py').exists())))
import paths as _paths; _paths.add_to_sys_path()
import json, re, time, zipfile, collections
from pathlib import Path
from web3 import Web3

HERE = Path(__file__).resolve().parent; OUT = __import__('paths').VALIDATION; T = __import__("paths").MINING; P2 = __import__('paths').MINING / 'liquidation'
ZIP = T / "liquidation/s2_blocks_output/blocks.zip"
url = __import__('paths').rpc_url()   # ETH_RPC_URL
w3 = Web3(Web3.HTTPProvider(url, request_kwargs={"timeout": 300}))
PRICE_SEL = {"0xb3596f07": "getAssetPrice", "0x9d1b464a": "getAssetsPrices", "0xfc57d4df": "getUnderlyingPrice"}
CACHE = OUT / "l7_price_read_trace_cache.jsonl"


def trace(h):
    for k in range(6):
        try:
            time.sleep(0.3 if k == 0 else min(60, 5 * 2 ** k))
            r = w3.provider.make_request("debug_traceTransaction", [h, {"tracer": "callTracer"}])
            if "result" in r:
                return r["result"]
        except Exception:  # noqa: BLE001
            pass
    return None


def walk(f, out, inside=False):
    sel = (f.get("input") or "")[:10].lower(); to = (f.get("to") or "").lower()
    here = inside or sel in PRICE_SEL
    if sel in PRICE_SEL:
        out["price_reads"] += 1; out["price_fns"].add(PRICE_SEL[sel])
    if here:
        out["touched"].add(to)
    for c in f.get("calls") or []:
        walk(c, out, here)


def main():
    det = {x["attack_tx"].lower(): x for x in json.load(open(P2 / "s3_output_v2ss/p2a_atomic_sandwich.json", encoding="utf-8"))}
    cases = [str(c["attackTx"]).lower() for c in json.load(open(P2 / "aligned_output/liquidation_atomic_sandwich_aligned.json", encoding="utf-8"))]
    done = {}
    if CACHE.exists():
        for l in open(CACHE, encoding="utf-8"):
            x = json.loads(l); done[x["tx"]] = x
    z = zipfile.ZipFile(ZIP)
    with open(CACHE, "a", encoding="utf-8") as f:
        for n, h in enumerate(cases, 1):
            if h in done:
                continue
            d = det[h]; b = json.loads(z.read(f"blocks/block_{int(d['block'])}.json"))
            logs = {int(lg["logIndex"], 16) if isinstance(lg["logIndex"], str) else int(lg["logIndex"]): lg
                    for lg in {k.lower(): v for k, v in b["receipt_map"].items()}[h]["logs"]}
            pools = sorted({logs[int(i)]["address"].lower() for i in d["heuristics"].get("pre_liq_swap_log_indices") or []})
            tr = trace(h)
            if tr is None:
                row = {"tx": h, "protocol": d["protocol"], "error": "trace failed"}
            else:
                o = {"price_reads": 0, "price_fns": set(), "touched": set()}; walk(tr, o)
                row = {"tx": h, "protocol": d["protocol"], "traded_pools": pools, "price_reads": o["price_reads"],
                       "price_fns": sorted(o["price_fns"]), "price_read_touches_traded_pool": sorted(set(pools) & o["touched"]),
                       "n_contracts_under_price_reads": len(o["touched"])}
            f.write(json.dumps(row) + "\n"); f.flush(); done[h] = row
            if n % 50 == 0:
                print("done", n, "/", len(cases), flush=True)
    R = [done[h] for h in cases]; C = collections.Counter
    summ = lambda rs: {"cases": len(rs), "trace_failed": sum("error" in r for r in rs),
                       "with_price_read": sum(r.get("price_reads", 0) > 0 for r in rs),
                       "price_functions": dict(C(fn for r in rs for fn in r.get("price_fns", []))),
                       "price_read_touches_traded_pool": sum(bool(r.get("price_read_touches_traded_pool")) for r in rs)}
    res = {"all": summ(R), "by_protocol": {p: summ([r for r in R if r["protocol"] == p]) for p in ("Aave_V1", "Aave_V2", "Compound_V2")},
           "flagged": [r for r in R if r.get("price_read_touches_traded_pool")]}
    json.dump(res, open(OUT / "l7_price_read_trace.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != "flagged"}, indent=1), "flagged:", len(res["flagged"]))


if __name__ == "__main__":
    main()
