"""L5 control group from the existing bid history (23 Oct 2026), existing data only.

Bid history = the AuctionBid events the auction detector used (1- Mining NFT cases/not needed/s1_events_output/
raw_events_auction.json, moved there on 8 Oct; 21,837 Lil Nouns + 7,040 Nouns = 28,877 bids). Settlements = the
AuctionSettled events in the same file. An auction = (auction contract, noun id); the detector keyed its history by
noun id only, which mixes Nouns and Lil Nouns with the same id, so here the contract is part of the key.
Bids of an auction are ordered by (block, log index).

Groups
  L5 overbids: the 442 kept cases (auction_overbid_attacks.json), matched to their bid by attacker tx hash; the 335
    CONFIRMED are also reported alone.
  Control: every other bid whose previous bid in the same auction came from a different bidder (an "outbid").
    Bids that follow the bidder's own bid, and the first bid of an auction, are in neither group.
Measures (per bid, against the previous bid of the same auction)
  exact minimum raise: value == prev + prev * pct // 100 (pct 2 Nouns, 5 Lil Nouns; the contract's own formula)
  block gap: block - previous bid's block
  repeat bidder: the bidder placed bids in >= 2 different auctions anywhere in the history (and, stricter, >= 5)
  win (auction level, main): the bidder is the AuctionSettled winner of that auction
  win (bid level): the bid is the last bid of its auction and its sender is the settled winner
  both computed only for auctions with a settlement event in the file
Unit = one bid. The 442 kept cases are 396 distinct attacker bids (one bid can be paired with several victims); 394 of them
are in the bid history (Lil Nouns 369 and 373 have no bid events in the file).
usage: l5_control_group.py -> ../outputs/l5_control_group.json
"""
import sys as _sys, pathlib as _pl  # repository bootstrap: put paths.py and all section folders on sys.path
_sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / 'paths.py').exists())))
import paths as _paths; _paths.add_to_sys_path()
import json, collections
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent; OUT = __import__('paths').VALIDATION; T = __import__("paths").MINING
EV = T / "nft/s1_events_output/raw_events_auction.json"
L5 = T / "nft/s3_output/s3_auction_output/auction_overbid_attacks.json"
BID = "0x1159164c56f277e6fc99c11731bd380e0347deb969b75523398734c252706ea3"
SETTLED = "0xc9f72b276a388619c6d185d146697036241880c36654b1a3ffdad07c24038d99"
NOUNS = "0x830bd73e4184cef73443c15111a1df14e495c706"
PCT = {NOUNS: 2, "0x55e0f7a3bb39a28bd7bcc458e04b3cf00ad3219e": 5}
word = lambda d, i: d[2 + 64 * i: 2 + 64 * (i + 1)]


def load():
    bids, settled = collections.defaultdict(list), {}
    for e in json.load(open(EV, encoding="utf-8")):
        c = e["address"].lower(); nid = int(e["topics"][1], 16); d = e["data"]
        if e["topics"][0] == BID:
            bids[(c, nid)].append({"block": int(e["blockNumber"]), "log": int(e["logIndex"]), "tx": e["transactionHash"].lower(),
                                   "sender": "0x" + word(d, 0)[24:], "value": int(word(d, 1), 16)})
        elif e["topics"][0] == SETTLED:
            settled[(c, nid)] = "0x" + word(d, 0)[24:]
    for k in bids:
        bids[k].sort(key=lambda b: (b["block"], b["log"]))
    return bids, settled


def summary(rows):
    n = len(rows); gap = np.array([r["gap"] for r in rows]); dec = [r for r in rows if r["win"] is not None]
    return {"n_bids": n, "exact_min_raise_pct": 100 * np.mean([r["exact"] for r in rows]),
            "block_gap_median": float(np.median(gap)), "block_gap_mean": float(gap.mean()),
            "block_gap_dist_pct": {k: 100 * float(v) for k, v in (("0", (gap == 0).mean()), ("1", (gap == 1).mean()),
                                   ("2", (gap == 2).mean()), ("3", (gap == 3).mean()), ("4-10", ((gap >= 4) & (gap <= 10)).mean()),
                                   (">10", (gap > 10).mean()))},
            "repeat_bidder_2plus_auctions_pct": 100 * np.mean([r["rep2"] for r in rows]),
            "repeat_bidder_5plus_auctions_pct": 100 * np.mean([r["rep5"] for r in rows]),
            "distinct_bidders": len({r["sender"] for r in rows}),
            "win_rate_auction_pct_settled": 100 * np.mean([r["win_auction"] for r in dec]) if dec else None,
            "win_rate_final_bid_pct_settled": 100 * np.mean([r["win"] for r in dec]) if dec else None, "n_with_settlement": len(dec)}


def main():
    bids, settled = load(); cases = json.load(open(L5, encoding="utf-8"))
    tier = {c["attacker_tx"]["hash"].lower(): c["detection_tier"] for c in cases}
    auctions_of = collections.defaultdict(set)
    for k, bs in bids.items():
        for b in bs:
            auctions_of[b["sender"]].add(k)
    rows = {"L5_all": [], "L5_confirmed": [], "control": []}; matched = set(); followers = 0
    for k, bs in bids.items():
        for i, b in enumerate(bs[1:], 1):
            p = bs[i - 1]
            r = {"sender": b["sender"], "gap": b["block"] - p["block"], "exact": b["value"] == p["value"] + p["value"] * PCT[k[0]] // 100,
                 "rep2": len(auctions_of[b["sender"]]) >= 2, "rep5": len(auctions_of[b["sender"]]) >= 5,
                 "win": (i == len(bs) - 1 and settled[k] == b["sender"]) if k in settled else None,
                 "win_auction": settled[k] == b["sender"] if k in settled else None,
                 "prev_other_bidder": p["sender"] != b["sender"]}
            if b["tx"] in tier:
                matched.add(b["tx"]); rows["L5_all"].append(r)
                if tier[b["tx"]] == "CONFIRMED":
                    rows["L5_confirmed"].append(r)
            elif r["prev_other_bidder"]:
                rows["control"].append(r)
            else:
                followers += 1
    l5_prev_other = sum(r["prev_other_bidder"] for r in rows["L5_all"])
    res = {"bid_events": sum(map(len, bids.values())), "auctions_with_bids": len(bids), "auctions_settled_in_file": len(settled),
           "l5_cases": len(cases), "l5_distinct_attacker_bids": len(tier),
           "l5_confirmed_cases": sum(c["detection_tier"] == "CONFIRMED" for c in cases),
           "l5_confirmed_distinct_bids": sum(v == "CONFIRMED" for v in tier.values()),
           "l5_bids_matched_by_tx_hash": len(matched),
           "l5_bids_whose_previous_bid_is_another_bidder": l5_prev_other,
           "excluded_bids_following_own_bid": followers,
           "groups": {g: summary(v) for g, v in rows.items()},
           "sources": {"bids": str(EV.relative_to(T)), "cases": str(L5.relative_to(T))}}
    json.dump(res, open(OUT / "l5_control_group.json", "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
