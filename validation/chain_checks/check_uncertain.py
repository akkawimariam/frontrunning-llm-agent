"""Read-only chain checks for the Uncertain manual-verification cases (21 Oct 2026). No workbook is changed.
L3: ArtBlocks project invocations / maxInvocations when the victim's tx executed =
    projectTokenInfo at the end of block (victim block - 1) + project mints (Transfer from 0x0) in the victim's block
    with a lower transaction index than the victim (this includes the attacker's mint when both are in the same block).
L7: swap and liquidation logs of the atomic tx receipt (rows 4, 22, 28, 39), with the tokens each swap moves.
L5: victim bid status over the whole population (442 entries)."""
import sys as _sys, pathlib as _pl  # repository bootstrap: put paths.py and all section folders on sys.path
_sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / 'paths.py').exists())))
import paths as _paths; _paths.add_to_sys_path()
import json, re, sys
from pathlib import Path
import openpyxl
from web3 import Web3
HERE = __import__('paths').VALIDATION; MV = HERE; T = __import__("paths").MINING
url = __import__('paths').rpc_url()   # ETH_RPC_URL
w3 = Web3(Web3.HTTPProvider(url, request_kwargs={"timeout": 90}))
CORE = Web3.to_checksum_address("0xa7d8d9ef8d8ce8992df33d8b8cf4aebabd5bd270")
TRANSFER = "0x" + Web3.keccak(text="Transfer(address,address,uint256)").hex().replace("0x", "")
ZERO32 = "0x" + "0" * 64
SEL = "0x" + Web3.keccak(text="projectTokenInfo(uint256)")[:4].hex().replace("0x", "")
h = lambda b: b.hex() if isinstance(b, (bytes, bytearray)) else str(b)
hx = lambda b: ("0x" + h(b).replace("0x", "")).lower()
out = {}

# ---------------------------------------------------------------- L3
wb = openpyxl.load_workbook(MV / "uncertain_cases.xlsx")
ws = wb["Uncertain cases"]; H = [c.value for c in ws[1]]
cases = [dict(zip(H, r)) for r in ws.iter_rows(min_row=2, values_only=True)]
vwb = openpyxl.load_workbook(MV / "manual_verification_sample (3) - VERIFIED (1).xlsx", read_only=True)


def info(pid, block):
    r = w3.eth.call({"to": CORE, "data": SEL + pid.to_bytes(32, "big").hex()}, block_identifier=block)
    w = [int.from_bytes(r[i * 32:(i + 1) * 32], "big") for i in range(5)]
    return w[2], w[3], bool(w[4])


l3 = []
for c in [c for c in cases if c["Label"] == "L3"]:
    at = w3.eth.get_transaction_receipt(c["Attacker tx hash"]); vt = w3.eth.get_transaction(c["Victim tx hash"])
    vr = w3.eth.get_transaction_receipt(c["Victim tx hash"])
    mints = [lg for lg in at["logs"] if lg["address"].lower() == CORE.lower() and hx(lg["topics"][0]) == TRANSFER and hx(lg["topics"][1]) == ZERO32]
    pids = sorted({int(hx(lg["topics"][3]), 16) // 1_000_000 for lg in mints})
    vb, vi = vt["blockNumber"], vt["transactionIndex"]
    row = {"sample_id": c["Sample ID"], "attacker_block": at["blockNumber"], "attacker_index": at["transactionIndex"], "victim_block": vb, "victim_index": vi,
           "victim_status": vr["status"], "victim_gas_used": vr["gasUsed"], "victim_gas_limit": vt["gas"], "victim_to": vt["to"],
           "attacker_mints": len(mints), "projects": pids}
    if len(pids) != 1:
        row["note"] = "attacker receipt has no (or several) ArtBlocks project mints"; l3.append(row); continue
    pid = pids[0]
    inv0, mx, active = info(pid, vb - 1)
    logs = w3.eth.get_logs({"fromBlock": vb, "toBlock": vb, "address": CORE, "topics": [TRANSFER, ZERO32]})
    before = [lg for lg in logs if int(hx(lg["topics"][3]), 16) // 1_000_000 == pid and lg["transactionIndex"] < vi]
    inv_end, mx_end, _ = info(pid, vb)
    row.update(project=pid, invocations_end_prev_block=inv0, mints_in_block_before_victim=len(before),
               invocations_at_victim=inv0 + len(before), max_invocations=mx, active=active, invocations_end_victim_block=inv_end,
               max_end_victim_block=mx_end, sold_out_at_victim=inv0 + len(before) >= mx)
    l3.append(row); print("L3", row["sample_id"], pid, row["invocations_at_victim"], mx, row["sold_out_at_victim"], flush=True)
out["L3"] = l3

# ---------------------------------------------------------------- L7
import log_tool as l67_tool
SWAP = {s.lower() for s in l67_tool.SWAP}; LIQ = {s.lower() for s in l67_tool.LIQ}
ws7 = vwb["Liquidation Atomic Sandwich"]; rows7 = list(ws7.iter_rows(min_row=3, values_only=True)); h7 = list(rows7[0])
sheet7 = {int(r[0]): dict(zip(h7, r)) for r in rows7[1:] if r[0] is not None}
CETH = "0x4ddc2d193948926d02f9b1fe9e1daa0718270ed5"; WETH = "0xc02aaa39b223fe8d0a0e5c4f27ead9083c756cc2"


def underlying(a):
    if not a:
        return None
    a = a.lower()
    if a == CETH:
        return WETH
    try:
        r = w3.eth.call({"to": Web3.to_checksum_address(a), "data": "0x6f307dc3"})        # underlying() of a Compound cToken
        return ("0x" + r[-20:].hex().replace("0x", "")).lower() if len(r) == 32 else a
    except Exception:
        return a


l7 = []
for sid in (4, 22, 28, 39):
    s = sheet7[sid]; tx = s["Atomic Tx Hash"]; rc = w3.eth.get_transaction_receipt(tx)
    col, debt = (s.get("Collateral Asset") or "").lower() or None, (s.get("Debt Asset") or "").lower() or None
    assets = {a for a in (col, debt, underlying(col), underlying(debt)) if a}
    transfers = [(lg["logIndex"], lg["address"].lower(), "0x" + hx(lg["topics"][1])[-40:], "0x" + hx(lg["topics"][2])[-40:])
                 for lg in rc["logs"] if hx(lg["topics"][0]) == TRANSFER and len(lg["topics"]) == 3]
    swaps, liqs = [], []
    for lg in rc["logs"]:
        t0 = hx(lg["topics"][0]) if lg["topics"] else ""
        if t0 in SWAP:
            pool = lg["address"].lower()
            toks = sorted({tok for _, tok, f, to in transfers if pool in (f, to)})
            swaps.append({"logIndex": lg["logIndex"], "pool": pool, "topic0": t0[:10], "tokens_moved_by_pool": toks, "touches_collateral_or_debt": bool(assets & set(toks))})
        if t0 in LIQ:
            liqs.append({"logIndex": lg["logIndex"], "emitter": lg["address"].lower(), "topic0": t0[:10]})
    first_liq = min((l["logIndex"] for l in liqs), default=None)
    before = [s_ for s_ in swaps if first_liq is not None and s_["logIndex"] < first_liq]
    l7.append({"sample_id": sid, "tx": tx, "status": rc["status"], "protocol": s.get("Protocol"), "collateral": col, "debt": debt,
               "assets_checked (incl. underlying)": sorted(assets), "liquidation_events": liqs, "swap_events": swaps,
               "swap_before_liquidation": bool(before), "swap_of_collateral_or_debt_before_liquidation": any(x["touches_collateral_or_debt"] for x in before)})
    print("L7", sid, "liqs", [l["logIndex"] for l in liqs], "swaps", [(x["logIndex"], x["touches_collateral_or_debt"]) for x in swaps], flush=True)
out["L7"] = l7

# ---------------------------------------------------------------- L5
d = json.load(open(T / "nft/aligned_output/nft_auction_overbid_with_normals.json", encoding="utf-8"))
E = list(d.values()) if isinstance(d, dict) else d
from collections import Counter
st = Counter(str((e.get("victim_details") or {}).get("status")) for e in E)
ast = Counter(str((e.get("attacker_details") or {}).get("status")) for e in E)
out["L5"] = {"population": len(E), "victim_status_counts": dict(st), "attacker_status_counts": dict(ast)}
print("L5", out["L5"])
json.dump(out, open(HERE / "uncertain_checks.json", "w"), indent=1, default=str)
