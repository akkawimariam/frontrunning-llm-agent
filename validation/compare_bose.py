"""Agreement of our mined NFT cases with the detection rules of Bose et al. (2026), applied to ALL kept cases.
Bose's released repository (github.com/ucsb-seclab/nft-mev-analysis) is public but empty (checked 22 Oct 2026), so the
rules are implemented from the paper (§4.2-4.4, §7) and no two-way overlap with their instance list is possible.

L4 (2,371) vs Buy-Buy front-running, T1 = attacker, T2 = victim, checked in the paper's rule order:
  R1  same NFT (contract + token id), same marketplace, different senders
  R2a same block            R2b T1.index < T2.index            R2c T1.gasPrice > T2.gasPrice (strict)
  R3  both are buy actions on the marketplace (Wyvern atomicMatch_)
  R4  T1 succeeded and T2 reverted
  First failing condition -> category: R2a -> cross_block; R2c with equal gas -> equal_gas_price;
  R2c with lower gas but a direct payment to the block producer -> paid_block_producer_directly; R2c otherwise ->
  other_lower_gas_no_payment; R1/R3/R4 -> victim_or_pair_not_in_scope; R2b -> other_index_order.
  gasPrice = the stored tx gasPrice (equals effectiveGasPrice for mined txs; Bose use the tx gas price).
L5 (442): Nouns / Lil Nouns auctions are not among Bose's marketplaces and the paper has no back-running rule for bids;
  every case is outside their scope. For information, the conditions of their nearest rules are counted:
  Listing->Buy back-run (same block, target index < back-runner index, back-runner gas < target gas, both succeed) and
  PlaceBid->AcceptBid front-run (needs an accept_bid victim, which Nouns auctions do not have).
L3 (1,515): Bose's bulk minting (exceeding a per-transaction mint limit; no victim, no competition) is a different
  concept; no rule applies. For information only, the counts of same-block and strictly-higher-gas pairs are given.
usage: bose_agreement.py -> ../outputs/bose_agreement.json (copied to baselines/bose_agreement.json)
"""
import sys as _sys, pathlib as _pl  # repository bootstrap: put paths.py and all section folders on sys.path
_sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / 'paths.py').exists())))
import paths as _paths; _paths.add_to_sys_path()
import json, collections
from pathlib import Path

HERE = Path(__file__).resolve().parent; T = __import__("paths").MINING; S3 = T / "nft/s3_output"
SRC = {"L4": "nft/s3_output/s3_detections_only_displacement/attacks_confirmed.json",
       "L5": "nft/s3_output/s3_auction_output/auction_overbid_attacks.json",
       "L3": "nft/s3_output/s3_mint_snipes_output/mint_snipes.json"}
WYVERN = "0x7be8076f4ea4a4ad08075c2508e481d6c946d12b"; BUY_SEL = "0xab834bab"
B = lambda x: str(x).lower() == "true"


def wyvern_target(inp):
    """buy-order target address = 5th address word of atomicMatch_(address[14] addrs, ...)"""
    return "0x" + inp[10 + 4 * 64 + 24:10 + 5 * 64].lower()


def l4_case(c):
    a, v = c["attacker_tx"], c["victim_tx"]; ag, vg = int(a["gasPrice"]), int(v["gasPrice"])
    bribe = int(c["effective_gas_analysis"]["coinbase_bribe_wei"] or 0)
    recv = [t for t in a.get("nft_transfers", []) if str(t.get("tokenId")) == str(c["method_b_metadata"]["token_id"])
            and t["rawContract"]["address"].lower() == c["classification"]["nft_contract"].lower()]
    cond = collections.OrderedDict()
    nft = c["classification"]["nft_contract"].lower()
    # victim's NFT contract: decoded field, else the buy-order target (addrs[4]) of the Wyvern atomicMatch_ calldata
    v_contract = str(c["abi_decoded_victim"]["nft_contract"]).lower() == nft or wyvern_target(v["input"]) == nft
    cond["R1_same_nft"] = bool(recv) and str(c["abi_decoded_victim"]["token_id"]) == str(c["method_b_metadata"]["token_id"]) and v_contract
    cond["R1_same_marketplace"] = a["to"].lower() == v["to"].lower() == WYVERN
    cond["R1_different_senders"] = a["from"].lower() != v["from"].lower()
    cond["R2a_same_block"] = int(a["blockNumber"]) == int(v["blockNumber"])
    cond["R2b_attacker_lower_index"] = (not cond["R2a_same_block"]) or int(a["transactionIndex"]) < int(v["transactionIndex"])
    cond["R2c_attacker_strictly_higher_gas"] = ag > vg
    cond["R3_both_buy"] = c["abi_decoded_victim"]["function_name"] == "atomicMatch_" and a["input"][:10].lower() == BUY_SEL
    cond["R4_attacker_ok_victim_reverted"] = str(a["status"]) == "1" and str(v["status"]) == "0"
    first = next((k for k, ok in cond.items() if not ok), None)
    cat = {None: "caught", "R2a_same_block": "cross_block", "R2b_attacker_lower_index": "other_index_order"}.get(first)
    if first == "R2c_attacker_strictly_higher_gas":
        cat = "equal_gas_price" if ag == vg else ("paid_block_producer_directly" if bribe > 0 else "other_lower_gas_no_payment")
    elif first == "R1_same_nft":
        cat = "other_victim_order_targets_different_nft_contract"
    elif cat is None and first:
        cat = "victim_or_pair_not_in_scope"
    return cond, first, cat, {"gas_equal": ag == vg, "attacker_gas_lower": ag < vg, "bribe": bribe > 0,
                               "block_delta": int(v["blockNumber"]) - int(a["blockNumber"])}


def main():
    l4 = json.load(open(T / SRC["L4"], encoding="utf-8")); l5 = json.load(open(T / SRC["L5"], encoding="utf-8"))
    l3 = json.load(open(T / SRC["L3"], encoding="utf-8"))
    rows = [l4_case(c) for c in l4]; firsts = collections.Counter(r[2] for r in rows)
    cond_pass = {k: sum(r[0][k] for r in rows) for k in rows[0][0]}
    xb = [r for r in rows if r[2] == "cross_block"]
    # all-conditions view: which R2 parts fail, independent of order
    multi = collections.Counter((not r[0]["R2a_same_block"], r[3]["gas_equal"], r[3]["attacker_gas_lower"] and r[3]["bribe"]) for r in rows)
    l4_out = {"n": len(l4), "caught_by_buy_buy": firsts["caught"], "not_caught": len(l4) - firsts["caught"],
              "first_failing_condition": dict(firsts),
              "condition_pass_counts": cond_pass,
              "cross_block_cases_block_delta": dict(collections.Counter(r[3]["block_delta"] for r in xb)),
              "cross_block_cases_also_equal_gas": sum(r[3]["gas_equal"] for r in xb),
              "cross_block_cases_also_lower_gas_with_producer_payment": sum(r[3]["attacker_gas_lower"] and r[3]["bribe"] for r in xb),
              "all_failures_view": {f"cross_block={a}|equal_gas={b}|lower_gas_paid_producer={c}": n for (a, b, c), n in multi.items()},
              "other_victim_order_targets_different_nft_contract_cases": [
                  {"attacker_tx": c["attacker_tx"]["hash"], "victim_tx": c["victim_tx"]["hash"], "token_id": c["method_b_metadata"]["token_id"],
                   "attacker_collection": c["classification"]["nft_contract"], "victim_order_target": wyvern_target(c["victim_tx"]["input"])}
                  for c, r in zip(l4, rows) if r[2] == "other_victim_order_targets_different_nft_contract"],
              "source": SRC["L4"]}
    # L5
    l5c = collections.Counter();
    for c in l5:
        a, v = c["attacker_tx"], c["victim_tx"]; same = int(c["block_delta"]) == 0
        l5c["same_block"] += same
        l5c["same_block_and_attacker_later_index"] += same and int(a["index"]) > int(v["index"])
        l5c["attacker_gas_lower_than_victim"] += int(a["gas_price"]) < int(v["gas_price"])
        l5c["attacker_gas_equal"] += int(a["gas_price"]) == int(v["gas_price"])
        l5c["both_succeeded"] += a["status"] == "success" and v["status"] == "success"
        l5c["all_listing_buy_conditions_except_action_type"] += same and int(a["index"]) > int(v["index"]) and \
            int(a["gas_price"]) < int(v["gas_price"]) and a["status"] == "success" and v["status"] == "success"
    l5_out = {"n": len(l5), "caught": 0, "first_failing_condition": {"victim_not_in_their_scope": len(l5)},
              "why_out_of_scope": "Nouns / Lil Nouns auction houses are not among Bose's marketplaces (OpenSea v1-v3, LooksRare, "
                                  "CryptoPunks, X2Y2, CryptoKitties); the paper defines no back-running rule for bids "
                                  "(its only back-run is Listing->Buy; its bid rules AcceptBid-CancelBid and PlaceBid-AcceptBid "
                                  "are front-runs that need accept_bid / cancel_bid actions, which a Nouns auction does not have)",
              "nearest_rule_condition_counts_for_information": dict(l5c),
              "by_collection": dict(collections.Counter(c["collection"] for c in l5)), "source": SRC["L5"]}
    # L3
    same3 = sum(int(c["block_delta"]) == 0 for c in l3)
    hi3 = sum(int(c["attacker_tx"]["gasPrice"]) > int(c["victim_tx"]["gasPrice"]) for c in l3)
    both3 = sum(int(c["block_delta"]) == 0 and int(c["attacker_tx"]["gasPrice"]) > int(c["victim_tx"]["gasPrice"])
                and int(c["attacker_tx"]["transactionIndex"]) < int(c["victim_tx"]["transactionIndex"]) for c in l3)
    l3_out = {"n": len(l3), "caught": 0, "first_failing_condition": {"no_counterpart_rule": len(l3)},
              "why": "Bose's bulk minting flags one external tx that mints more than the contract's inferred per-tx limit "
                     "(found by replaying the mint method on a testnet); it has no victim and no competition. Mint sniping "
                     "(an attacker's mint wins, a competing victim mint reverts) has no counterpart rule in the paper.",
              "for_information_if_frontrun_R2_were_applied_to_mint_pairs": {
                  "same_block": same3, "attacker_strictly_higher_gas": hi3, "same_block_lower_index_strictly_higher_gas": both3},
              "source": SRC["L3"]}
    out = {"repository": {"url": "https://github.com/ucsb-seclab/nft-mev-analysis", "checked": "2026-10-22",
                          "state": "public, empty (GitHub API size 0; contents: 'This repository is empty'; pushed_at 2026-06-17)",
                          "consequence": "rules implemented from the paper; two-way overlap with their dataset not possible"},
           "bose_section7_quote_note": "Bose §7: front-runners who pay validators directly instead of raising the gas price "
                                       "'will not satisfy this constraint, and such instances will go undetected'",
           "L4_vs_buy_buy": l4_out, "L5_vs_nearest_rules": l5_out, "L3_vs_bulk_minting": l3_out}
    json.dump(out, open(__import__('paths').VALIDATION / "bose_agreement.json", "w"), indent=1)
    print(json.dumps(out, indent=1)[:5000])


if __name__ == "__main__":
    main()
