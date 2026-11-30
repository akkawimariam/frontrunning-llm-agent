"""Step 1 of the second review (21 Oct 2026): the ArtBlocks supply check of check_uncertain.py applied to the L3 sample
rows originally marked Confirmed. Read-only. -> confirmed_l3_supply.json"""
import sys as _sys, pathlib as _pl  # repository bootstrap: put paths.py and all section folders on sys.path
_sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / 'paths.py').exists())))
import paths as _paths; _paths.add_to_sys_path()
import json, re
from pathlib import Path
import openpyxl
from web3 import Web3
HERE = __import__('paths').VALIDATION; MV = HERE; T = __import__("paths").MINING
url = __import__('paths').rpc_url()   # ETH_RPC_URL
w3 = Web3(Web3.HTTPProvider(url, request_kwargs={"timeout": 90}))
CORE = Web3.to_checksum_address("0xa7d8d9ef8d8ce8992df33d8b8cf4aebabd5bd270")
TRANSFER = "0x" + Web3.keccak(text="Transfer(address,address,uint256)").hex().replace("0x", ""); ZERO32 = "0x" + "0" * 64
SEL = "0x8c2c3622"
hx = lambda b: ("0x" + (b.hex() if isinstance(b, (bytes, bytearray)) else str(b)).replace("0x", "")).lower()
ws = openpyxl.load_workbook(MV / "manual_verification_sample (3) - VERIFIED (1).xlsx", read_only=True)["NFT Mint Sniping"]
rows = list(ws.iter_rows(min_row=3, values_only=True)); H = list(rows[0])
V = H.index("Verdict (Confirmed / Rejected / Uncertain)")


def info(pid, block):
    r = w3.eth.call({"to": CORE, "data": SEL + pid.to_bytes(32, "big").hex()}, block_identifier=block)
    return [int.from_bytes(r[i * 32:(i + 1) * 32], "big") for i in (2, 3)]


out = []
for r in rows[1:]:
    if r[0] is None or not str(r[V]).strip().lower().startswith("confirmed"):
        continue
    sid = int(r[0]); at = w3.eth.get_transaction_receipt(r[H.index("Attacker Tx Hash")]); vt = w3.eth.get_transaction(r[H.index("Victim Tx Hash")])
    pids = sorted({int(hx(lg["topics"][3]), 16) // 1_000_000 for lg in at["logs"]
                   if lg["address"].lower() == CORE.lower() and hx(lg["topics"][0]) == TRANSFER and hx(lg["topics"][1]) == ZERO32})
    inp = (vt["input"].hex() if hasattr(vt["input"], "hex") else vt["input"]).replace("0x", "")
    vp = int(inp[72:136], 16) if inp[:8] == "891407c0" else int(inp[8:72], 16) if len(inp) >= 72 else None
    vb, vi = vt["blockNumber"], vt["transactionIndex"]
    row = {"sample_id": sid, "attacker_projects": pids, "victim_selector": "0x" + inp[:8], "victim_project": vp, "victim_block": vb, "victim_index": vi}
    if len(pids) == 1:
        pid = pids[0]; inv0, mx = info(pid, vb - 1)
        logs = w3.eth.get_logs({"fromBlock": vb, "toBlock": vb, "address": CORE, "topics": [TRANSFER, ZERO32]})
        before = sum(1 for lg in logs if int(hx(lg["topics"][3]), 16) // 1_000_000 == pid and lg["transactionIndex"] < vi)
        row.update(project=pid, invocations_at_victim=inv0 + before, max_invocations=mx, sold_out_at_victim=inv0 + before >= mx, same_project=vp == pid)
    out.append(row); print(sid, row.get("project"), row.get("invocations_at_victim"), "/", row.get("max_invocations"), row.get("sold_out_at_victim"), "same" if row.get("same_project") else "DIFF/NA", flush=True)
json.dump(out, open(HERE / "confirmed_l3_supply.json", "w"), indent=1)
print("confirmed rows", len(out), "sold out", sum(1 for x in out if x.get("sold_out_at_victim")), "not sold out", [x["sample_id"] for x in out if not x.get("sold_out_at_victim")])
