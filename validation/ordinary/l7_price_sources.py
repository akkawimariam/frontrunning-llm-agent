"""Price source of every Aave asset leg of all L7 cases (25 Oct 2026). Chain reads (eth_call), one at a time, cached.

For each Aave L7 case (Aave V1 / V2) and each of its two assets (collateral, debt reserve), at the block before the
liquidation: LendingPoolAddressesProvider.getPriceOracle() -> oracle.getSourceOfAsset(asset) -> source; then
description() + latestAnswer() on the source (Chainlink feed = both answer). Same reads as
4- manual verification/uncertain_checks/l7_liquidatable_cause.py (65-case check).
Kinds: Chainlink feed / non-Chainlink source (contract without description, e.g. an adapter) / fallback oracle (source 0)
/ WETH = base (Aave prices in ETH: WETH has price 1, no source needed).
Output: ../outputs/l7_price_sources.jsonl (cache, one row per (protocol, asset, block)).
usage: l7_price_sources.py
"""
import sys as _sys, pathlib as _pl  # repository bootstrap: put paths.py and all section folders on sys.path
_sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / 'paths.py').exists())))
import paths as _paths; _paths.add_to_sys_path()
import json, re, time
from pathlib import Path
from web3 import Web3

HERE = Path(__file__).resolve().parent; OUT = __import__('paths').VALIDATION; T = __import__("paths").MINING; P2 = __import__('paths').MINING / 'liquidation'
url = __import__('paths').rpc_url()   # ETH_RPC_URL
w3 = Web3(Web3.HTTPProvider(url, request_kwargs={"timeout": 120}))
PROVIDER = {"Aave_V1": "0x24a42fD28C976A61Df5D00D0599C34c4f90748c8", "Aave_V2": "0xB53C1a33016B2DC2fF3653530bfF1848a515c8c5"}
WETH = "0xc02aaa39b223fe8d0a0e5c4f27ead9083c756cc2"; ETHPH = "0xeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeee"
CACHE = OUT / "l7_price_sources.jsonl"


def rpc(method, params):
    for k in range(8):
        try:
            time.sleep(0.2 if k == 0 else min(60, 4 * 2 ** k))
            r = w3.provider.make_request(method, params)
            if "result" in r:
                return r["result"]
            if "execution reverted" in str(r.get("error", "")):
                return None
        except Exception as ex:  # noqa: BLE001
            if "429" not in str(ex) and k > 2:
                return None
    return None


sel = lambda s: "0x" + Web3.keccak(text=s)[:4].hex().replace("0x", "")
call = lambda to, data, b: (lambda r: r if r and r != "0x" else None)(rpc("eth_call", [{"to": Web3.to_checksum_address(to), "data": data}, hex(b)]))
word = lambda r: ("0x" + r[26:66]).lower() if r and len(r) >= 66 else None


def string_ret(r):
    try:
        b = bytes.fromhex(r[2:])
        if len(b) == 32:
            return b.rstrip(b"\0").decode("utf-8", "ignore")
        off = int.from_bytes(b[:32], "big"); n = int.from_bytes(b[off:off + 32], "big")
        return b[off + 32: off + 32 + n].decode("utf-8", "ignore")
    except Exception:  # noqa: BLE001
        return None


def main():
    det = {x["attack_tx"].lower(): x for x in json.load(open(P2 / "s3_output_v2ss/p2a_atomic_sandwich.json", encoding="utf-8"))}
    cases = [str(c["attackTx"]).lower() for c in json.load(open(P2 / "aligned_output/liquidation_atomic_sandwich_aligned.json", encoding="utf-8"))]
    todo = sorted({(det[h]["protocol"], str(a).lower(), int(det[h]["block"]) - 1) for h in cases if det[h]["protocol"].startswith("Aave")
                   for a in (det[h]["collateral_asset"], det[h]["debt_asset"])})
    done = {}
    if CACHE.exists():
        for l in open(CACHE, encoding="utf-8"):
            x = json.loads(l); done[(x["protocol"], x["asset"], x["block"])] = x
    oracle_memo, desc_memo = {}, {}
    with open(CACHE, "a", encoding="utf-8") as f:
        for n, (proto, asset, b) in enumerate(todo, 1):
            if (proto, asset, b) in done:
                continue
            if asset in (WETH, ETHPH):
                row = {"kind": "WETH = base (price 1)", "source": None, "oracle": None}
            else:
                ok = (proto, b // 20000)
                if ok not in oracle_memo:
                    oracle_memo[ok] = word(call(PROVIDER[proto], sel("getPriceOracle()"), b))
                oracle = oracle_memo[ok]
                src = word(call(oracle, sel("getSourceOfAsset(address)") + asset[2:].rjust(64, "0"), b)) if oracle else None
                if not src or int(src, 16) == 0:
                    row = {"kind": "fallback oracle (no source)" if oracle else "unknown (oracle read failed)", "source": src, "oracle": oracle}
                else:
                    if src not in desc_memo:
                        desc_memo[src] = string_ret(call(src, sel("description()"), b))
                    la = call(src, sel("latestAnswer()"), b)
                    row = {"kind": "Chainlink feed" if (desc_memo[src] and la) else "non-Chainlink source", "source": src,
                           "description": desc_memo[src], "oracle": oracle, "latestAnswer_ok": bool(la)}
            row |= {"protocol": proto, "asset": asset, "block": b}
            f.write(json.dumps(row) + "\n"); f.flush()
            if n % 100 == 0:
                print("done", n, "/", len(todo), flush=True)
    print("total keys", len(todo))


if __name__ == "__main__":
    main()
