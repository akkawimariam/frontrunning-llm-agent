"""L4: strict vs relaxed cases vs ordinary buyers, with measures the detector does not use (24 Oct 2026). Stored data only.

Groups (first failing Bose condition, bose_agreement.l4_case): strict = caught (908), cross_block (952),
  equal_gas = equal_gas_price (502). The 9 cases that fail the token-id check are left out.
Ordinary buyers (control): in the attacker and victim blocks of all L4 cases (full blocks with receipts in
  thesis not needed/nft_s2_blocks_output/blocks/buy.zip), every successful tx whose receipt has a Wyvern OrdersMatched
  event and an ERC-721 Transfer of an L4 collection (BAYC, MAYC, Azuki, CloneX) that some L4 case in that block involves;
  buyer = receiver of that Transfer. Excluded: L4 attacker / victim txs, and buyers who are the attacker or victim of an
  L4 case in that block. Stricter variant: buyers who are an L4 attacker or victim anywhere are also dropped.
Measures
  actor overlap: share of a group's attacker addresses (and of its cases) that are also strict-group attackers
  repeat concentration: share of cases by addresses with >= 2 cases in the group; top-1 / top-10 share
  routed via a contract: the purchase tx is not sent to the Wyvern exchange itself (for L4 this is 0 by the detector's
    same-marketplace check, so it is shown for the control only)
  wash-trade tier: extended_diagnosis/wash_trade_diagnosis_output/wash_trade_tier_diagnosis.json (cases only)
  resale: the buyer transfers the same token out within 7,200 blocks (~1 day) / 50,400 blocks (~1 week), from the
    complete Transfer dump of the tracked collections (1- Mining NFT cases/not needed/s1_events_output/raw_events_buy.json)
usage: l4_relaxed_vs_strict.py -> ../outputs/l4_relaxed_vs_strict.json
"""
import sys as _sys, pathlib as _pl  # repository bootstrap: put paths.py and all section folders on sys.path
_sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / 'paths.py').exists())))
import paths as _paths; _paths.add_to_sys_path()
import json, zipfile, bisect, collections
from pathlib import Path
from compare_bose import l4_case, T, SRC

OUT = __import__('paths').VALIDATION
ZIP = T / "nft/s2_blocks_output/blocks/buy.zip"
EVB = T / "nft/s1_events_output/raw_events_buy.json"
WASH = T / "nft/wash_trade_tier_diagnosis.json"
WYVERN = "0x7be8076f4ea4a4ad08075c2508e481d6c946d12b"
MATCHED = "0xc4109843e0b7d514e4c093114b863f8e7d8d9a458c372cd51bfe526b588006c9"
TRANSFER = "0xddf252ad1be2c89b69c2b068fc378daa952ba7f163c4a11628f55a4df523b3ef"
DAY, WEEK = 7200, 50400
GROUPS = {"caught": "strict", "cross_block": "cross_block", "equal_gas_price": "equal_gas"}
addr = lambda topic: "0x" + topic[-40:].lower()


def concentration(actors):
    c = collections.Counter(actors); n = len(actors); top = [v for _, v in c.most_common(10)]
    return {"n": n, "distinct": len(c), "share_by_repeat_ge2_pct": 100 * sum(v for v in c.values() if v >= 2) / n,
            "top1_share_pct": 100 * top[0] / n, "top10_share_pct": 100 * sum(top) / n}


def main():
    l4 = json.load(open(T / SRC["L4"], encoding="utf-8"))
    cases = []
    for c in l4:
        g = GROUPS.get(l4_case(c)[2])
        if g:
            cases.append({"group": g, "attacker": c["attacker_tx"]["from"].lower(), "victim": c["victim_tx"]["from"].lower(),
                          "a_hash": c["attacker_tx"]["hash"].lower(), "v_hash": c["victim_tx"]["hash"].lower(),
                          "contract": c["classification"]["nft_contract"].lower(), "token": str(c["method_b_metadata"]["token_id"]),
                          "a_block": int(c["attacker_tx"]["blockNumber"]), "v_block": int(c["victim_tx"]["blockNumber"])})
    wash = {(w["attacker"].lower(), w["victim"].lower(), str(w["token_id"]), int(w["attacker_block"])): w["wash_trade_tier"]
            for w in json.load(open(WASH, encoding="utf-8"))}
    # token transfer history for resale
    hist = collections.defaultdict(list)
    for e in json.load(open(EVB, encoding="utf-8")):
        if len(e["topics"]) == 4:
            hist[(e["address"].lower(), str(int(e["topics"][3], 16)))].append((int(e["blockNumber"]), addr(e["topics"][1])))
    for k in hist:
        hist[k].sort()

    def resale(contract, token, buyer, block):
        h = hist.get((contract, token), []); i = bisect.bisect_right(h, (block, "~"))
        nxt = next((b for b, frm in h[i:] if frm == buyer), None)
        return None if nxt is None else nxt - block

    # ordinary buyers
    all_l4_tx = {x for c in cases for x in (c["a_hash"], c["v_hash"])}
    l4_people = {x for c in cases for x in (c["attacker"], c["victim"])}
    per_block = collections.defaultdict(lambda: {"contracts": set(), "people": set()})
    for c in cases:
        for b in {c["a_block"], c["v_block"]}:
            per_block[b]["contracts"].add(c["contract"]); per_block[b]["people"] |= {c["attacker"], c["victim"]}
    z = zipfile.ZipFile(ZIP); ordinary, seen, routed = [], set(), collections.Counter()
    for bn, info in sorted(per_block.items()):
        b = json.loads(z.read(f"buy/block_{bn}.json"))
        for t in b["transactions"]:
            h = t["hash"].lower(); r = b["receipt_map"].get(t["hash"]) or {}
            if h in all_l4_tx or h in seen or int(str(r.get("status", "0x0")), 16) != 1:
                continue
            logs = r.get("logs", [])
            if not any(lg["address"].lower() == WYVERN and lg["topics"][0] == MATCHED for lg in logs):
                continue
            nft = [(lg["address"].lower(), str(int(lg["topics"][3], 16)), addr(lg["topics"][2])) for lg in logs
                   if lg["topics"][0] == TRANSFER and len(lg["topics"]) == 4 and lg["address"].lower() in info["contracts"]]
            for contract, token, buyer in nft:
                if buyer in info["people"]:
                    continue
                seen.add(h); direct = (t.get("to") or "").lower() == WYVERN; routed[direct] += 1
                ordinary.append({"buyer": buyer, "contract": contract, "token": token, "block": bn, "direct": direct,
                                 "l4_person": buyer in l4_people})
                break
    strict_attackers = {c["attacker"] for c in cases if c["group"] == "strict"}
    res = {"groups_n": dict(collections.Counter(c["group"] for c in cases)), "ordinary_n": len(ordinary),
           "ordinary_strict_n": sum(not o["l4_person"] for o in ordinary), "blocks_scanned": len(per_block), "groups": {}}

    def resale_stats(items):
        d = [resale(i[0], i[1], i[2], i[3]) for i in items]
        return {"resold_within_1_day_pct": 100 * sum(x is not None and x <= DAY for x in d) / len(d),
                "resold_within_1_week_pct": 100 * sum(x is not None and x <= WEEK for x in d) / len(d)}
    for g in ("strict", "cross_block", "equal_gas"):
        cs = [c for c in cases if c["group"] == g]; att = {c["attacker"] for c in cs}
        tiers = collections.Counter(wash.get((c["attacker"], c["victim"], c["token"], c["a_block"]), "not_flagged") for c in cs)   # the diagnosis lists only the 535 flagged cases
        res["groups"][g] = {
            "cases": len(cs), "attacker_concentration": concentration([c["attacker"] for c in cs]),
            "attackers_also_strict_attackers_pct": None if g == "strict" else 100 * len(att & strict_attackers) / len(att),
            "cases_by_attackers_also_strict_pct": None if g == "strict" else 100 * sum(c["attacker"] in strict_attackers for c in cs) / len(cs),
            "wash_tier_counts": dict(tiers), "wash_flagged_ABC_pct": 100 * sum(tiers[k] for k in "ABC") / len(cs),
            "wash_tier_AB_pct": 100 * (tiers["A"] + tiers["B"]) / len(cs),
            "routed_via_contract_pct": 0.0, "routed_note": "0 by construction (detector requires a direct Wyvern call)",
            **resale_stats([(c["contract"], c["token"], c["attacker"], c["a_block"]) for c in cs])}
    for tag, os_ in (("ordinary", ordinary), ("ordinary_strict", [o for o in ordinary if not o["l4_person"]])):
        b = {o["buyer"] for o in os_}
        res["groups"][tag] = {
            "purchases": len(os_), "buyer_concentration": concentration([o["buyer"] for o in os_]),
            "buyers_also_strict_attackers_pct": 100 * len(b & strict_attackers) / len(b),
            "purchases_by_strict_attackers_pct": 100 * sum(o["buyer"] in strict_attackers for o in os_) / len(os_),
            "routed_via_contract_pct": 100 * sum(not o["direct"] for o in os_) / len(os_),
            **resale_stats([(o["contract"], o["token"], o["buyer"], o["block"]) for o in os_])}
    json.dump(res, open(OUT / "l4_relaxed_vs_strict.json", "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
