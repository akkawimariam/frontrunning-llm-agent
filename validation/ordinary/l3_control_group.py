"""L3 control group in the same ArtBlocks mint blocks (23 Oct 2026), existing data only.

Blocks: the full blocks (all transactions + receipts) the mint detector used, kept in
  thesis not needed/nft_s2_blocks_output/blocks/mint-auction-punk.zip (prefix mint/); all 1,978 L3 blocks are there.
Project mint: a call of purchase(uint256 projectId) (selector efef39a1) or purchaseTo(address, uint256 projectId)
  (891407c0) on any ArtBlocks minter, as in phase9_only_mint_detector.py. An L3 attacker / victim tx whose calldata
  does not decode (e.g. a bot contract) gets the project of the case's token id (token id // 1,000,000).
Groups, per (block, project) that holds at least one L3 attacker or victim tx:
  attacker  = L3 attacker txs (distinct hashes)
  victim    = L3 victim txs (distinct hashes)
  ordinary  = every other project mint of that project in that block (hash is neither an L3 attacker nor an L3 victim
              tx in any case). Stricter variant: also drop txs whose sender is an L3 attacker or victim anywhere.
Measures
  gas ratio = effective gas price (receipt effectiveGasPrice, else tx gasPrice) / median over ALL project mints of
              that project in that block (all three groups); median ratio and share > 1.5
  failure   = receipt status 0
  first     = the tx has the lowest transaction index among that project's mints in that block
Victims failed and attackers succeeded by the detector's definition, so only the ordinary group's failure rate is
informative.
usage: l3_control_group.py -> ../outputs/l3_control_group.json
"""
import sys as _sys, pathlib as _pl  # repository bootstrap: put paths.py and all section folders on sys.path
_sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / 'paths.py').exists())))
import paths as _paths; _paths.add_to_sys_path()
import json, ast, zipfile, collections
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent; OUT = __import__('paths').VALIDATION; T = __import__("paths").MINING
ZIP = T / "nft/s2_blocks_output/blocks/mint-auction-punk.zip"
L3 = T / "nft/s3_output/s3_mint_snipes_output/mint_snipes.json"
P = lambda x: x if isinstance(x, dict) else ast.literal_eval(x)
hx = lambda v: int(v, 16) if isinstance(v, str) and v.startswith("0x") else int(v)


def project(inp):
    d = (inp or "")[2:]
    try:
        if d[:8] == "efef39a1" and len(d) >= 72:
            return int(d[8:72], 16)
        if d[:8] == "891407c0" and len(d) >= 136:
            return int(d[72:136], 16)
    except ValueError:
        pass
    return None


def stats(rows):
    r = np.array([x["ratio"] for x in rows])
    return {"n_tx": len(rows), "gas_ratio_median": float(np.median(r)), "gas_ratio_above_1_5_pct": 100 * float((r > 1.5).mean()),
            "gas_ratio_below_1_pct": 100 * float((r < 1).mean()), "failure_pct": 100 * float(np.mean([x["failed"] for x in rows])),
            "first_mint_in_block_pct": 100 * float(np.mean([x["first"] for x in rows])),
            "distinct_senders": len({x["from"] for x in rows})}


def main():
    cases = json.load(open(L3, encoding="utf-8")); z = zipfile.ZipFile(ZIP)
    role, want = {}, collections.defaultdict(set)   # tx hash -> role; block -> {(hash, project)}
    l3_senders = set()
    for c in cases:
        pid = int(c["token_id"]) // 1_000_000
        for r, key, bk in (("attacker", "attacker_tx", "attacker_block"), ("victim", "victim_tx", "victim_block")):
            t = P(c[key]); h = t["hash"].lower(); role.setdefault(h, r); want[int(c[bk])].add((h, pid))
            l3_senders.add(t["from"].lower())
    rows = {"attacker": [], "victim": [], "ordinary": [], "ordinary_strict": []}; n_groups = 0; undecoded = 0
    for bn in sorted(want):
        b = json.loads(z.read(f"mint/block_{bn}.json")); rm = b["receipt_map"]
        fallback = {h: p for h, p in want[bn]}
        for pid in {p for _, p in want[bn]}:
            mints = []
            for t in b["transactions"]:
                h = t["hash"].lower(); p = project(t.get("input"))
                if p is None and h in fallback:
                    p = fallback[h]; undecoded += 1
                if p != pid:
                    continue
                rc = rm[t["hash"]]
                mints.append({"hash": h, "from": t["from"].lower(), "idx": hx(t["transactionIndex"]),
                              "gas": hx(rc.get("effectiveGasPrice") or t["gasPrice"]), "failed": hx(rc["status"]) == 0})
            med = float(np.median([m["gas"] for m in mints])); first = min(m["idx"] for m in mints); n_groups += 1
            for m in mints:
                x = {"from": m["from"], "ratio": m["gas"] / med, "failed": m["failed"], "first": m["idx"] == first}
                g = role.get(m["hash"], "ordinary"); rows[g].append(x)
                if g == "ordinary" and m["from"] not in l3_senders:
                    rows["ordinary_strict"].append(x)
    seen = {g: len(v) for g, v in rows.items()}
    res = {"l3_cases": len(cases), "blocks": len(want), "block_project_groups": n_groups,
           "distinct_l3_attacker_txs": sum(v == "attacker" for v in role.values()),
           "distinct_l3_victim_txs": sum(v == "victim" for v in role.values()),
           "l3_txs_found_in_blocks": {"attacker": seen["attacker"], "victim": seen["victim"]},
           "l3_txs_project_from_token_id_fallback": undecoded,
           "groups": {g: stats(v) for g, v in rows.items()},
           "sources": {"blocks": "thesis not needed/nft_s2_blocks_output/blocks/mint-auction-punk.zip", "cases": str(L3.relative_to(T))}}
    json.dump(res, open(OUT / "l3_control_group.json", "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
