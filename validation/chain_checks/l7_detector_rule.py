"""Second review, L7 (detector's own definition), all 65 sample rows, read-only receipts:
  Confirmed = a swap before the first liquidation event moves the collateral asset or the debt asset (H3 + H4), and
              the H6 repayment-route shape is absent;
  Rejected  = no such swap, or H6: the collateral asset is sold into a swap pool AND the debt asset is bought from a
              swap pool before the liquidation (phase10_atomic_sandwich_detector._detect_repayment_route_signal).
Assets: Aave from the LiquidationCall topics; Compound debt = underlying of the cToken that emits LiquidateBorrow,
collateral = underlying of the sample's collateral cToken (cETH -> WETH). Pool legs: transfers within 3 log positions of
a swap event, to (sold) or from (bought) the swap pool. Log order = receipt position. -> l7_detector_rule.json"""
import sys as _sys, pathlib as _pl  # repository bootstrap: put paths.py and all section folders on sys.path
_sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / 'paths.py').exists())))
import paths as _paths; _paths.add_to_sys_path()
import json, re, sys, collections
from pathlib import Path
import openpyxl
from web3 import Web3
HERE = __import__('paths').VALIDATION; MV = HERE; T = __import__("paths").MINING
url = __import__('paths').rpc_url()   # ETH_RPC_URL
w3 = Web3(Web3.HTTPProvider(url, request_kwargs={"timeout": 90}))
import log_tool as l67_tool
SWAP = {s.lower() for s in l67_tool.SWAP}
TR = "0x" + Web3.keccak(text="Transfer(address,address,uint256)").hex().replace("0x", "")
COMP = "0x298637f684da70674f26509b10f07ec2fbc77a335ab1e7d6215a4b2484d8bb52"
AAVE = {"0xe413a321e8681d831f4dbccbca790d2952b56f977908e45be37335533e005286", "0x56864757fd5b1fc9f38f5f3a981cd8ae512ce41b902cf73fc506ee369c6bc237"}
CETH = "0x4ddc2d193948926d02f9b1fe9e1daa0718270ed5"; WETH = "0xc02aaa39b223fe8d0a0e5c4f27ead9083c756cc2"; ETH = "0xeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeee"
hx = lambda b: ("0x" + (b.hex() if isinstance(b, (bytes, bytearray)) else str(b)).replace("0x", "")).lower()
cache = {}


def und(ct):
    ct = (ct or "").lower()
    if not ct:
        return None
    if ct in (CETH, ETH):
        return WETH
    if ct not in cache:
        try:
            r = w3.eth.call({"to": Web3.to_checksum_address(ct), "data": "0x6f307dc3"}); cache[ct] = "0x" + r[-20:].hex().replace("0x", "")
        except Exception:
            cache[ct] = ct
    return cache[ct]


ws = openpyxl.load_workbook(MV / "manual_verification_sample (3) - VERIFIED (1).xlsx", read_only=True)["Liquidation Atomic Sandwich"]
rows = list(ws.iter_rows(min_row=3, values_only=True)); H = list(rows[0])
out = []
for r in rows[1:]:
    if r[0] is None:
        continue
    s = dict(zip(H, r)); rc = w3.eth.get_transaction_receipt(s["Atomic Tx Hash"]); L = rc["logs"]
    liq = [(p, lg) for p, lg in enumerate(L) if lg["topics"] and (hx(lg["topics"][0]) == COMP or hx(lg["topics"][0]) in AAVE)]
    row = {"sample_id": int(r[0]), "tx": s["Atomic Tx Hash"], "original": s["Verdict (Confirmed / Rejected / Uncertain)"]}
    if not liq:
        row.update(revised="Rejected", evidence="no liquidation event in the receipt"); out.append(row); continue
    p0, lq = liq[0]
    if hx(lq["topics"][0]) == COMP:
        debt = und(lq["address"]); coll = und(s["Collateral Asset"])
    else:
        coll = und("0x" + hx(lq["topics"][1])[-40:]); debt = und("0x" + hx(lq["topics"][2])[-40:])
    trs = [(p, lg["address"].lower(), "0x" + hx(lg["topics"][1])[-40:], "0x" + hx(lg["topics"][2])[-40:]) for p, lg in enumerate(L)
           if lg["topics"] and hx(lg["topics"][0]) == TR and len(lg["topics"]) == 3]
    swaps = []
    for p, lg in enumerate(L[:p0]):
        if lg["topics"] and hx(lg["topics"][0]) in SWAP:
            pool = lg["address"].lower()
            sold = sorted({t for q, t, f, to in trs if abs(q - p) <= 3 and q < p0 and to == pool})
            bought = sorted({t for q, t, f, to in trs if abs(q - p) <= 3 and q < p0 and f == pool})
            swaps.append({"pos": p, "pool": pool, "sold_into_pool": sold, "bought_from_pool": bought})
    touched = {t for sw in swaps for t in sw["sold_into_pool"] + sw["bought_from_pool"]}
    h3 = bool(touched & {coll, debt})
    h6 = any(coll in sw["sold_into_pool"] for sw in swaps) and any(debt in sw["bought_from_pool"] for sw in swaps)
    if not swaps:
        rev, ev = "Rejected", "no swap before the liquidation"
    elif not h3:
        rev, ev = "Rejected", "swaps before the liquidation move neither the collateral nor the debt asset"
    elif h6:
        rev, ev = "Rejected", "H6 repayment route: collateral sold into a pool and debt asset bought from a pool before the liquidation"
    else:
        rev, ev = "Confirmed", "swap of the " + ("debt asset" if debt in touched and coll not in touched else "collateral asset" if coll in touched and debt not in touched else "collateral and debt assets") + " before the liquidation; no H6 repayment route"
    row.update(protocol="Compound" if hx(lq["topics"][0]) == COMP else "Aave", collateral=coll, debt=debt, liq_pos=p0, swaps_before_liq=swaps, h3=h3, h6=h6, revised=rev, evidence=ev)
    out.append(row)
json.dump(out, open(HERE / "l7_detector_rule.json", "w"), indent=1)
print(collections.Counter((x["original"], x["revised"]) for x in out))
for x in out:
    if x["revised"] != "Confirmed" or x["original"] != "Confirmed":
        print(x["sample_id"], x["original"], "->", x["revised"], "|", x["evidence"])
