"""
NFT Aligned Dataset Verifier
============================
Spot-checks nft_mint_sniping_aligned.json, nft_buy_displacement_aligned.json,
and nft_auction_overbid_aligned.json for signs the cache join actually
populated real data, rather than just matching a block and leaving
default/zero placeholders.

This does NOT validate correctness of values (e.g. that a specific nonce is
"right") — it validates that fields aren't suspiciously empty/default across
the board, which would indicate a silent join failure despite cache_hits=1.
"""
import sys as _sys, pathlib as _pl  # repository bootstrap: put paths.py and all section folders on sys.path
_sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / 'paths.py').exists())))
import paths as _paths; _paths.add_to_sys_path()

import json
import os
from collections import Counter

ALIGNED_DIR = str(__import__('paths').MINING / 'nft' / "aligned_output")

FILES = {
    "nft_mint_sniping": os.path.join(ALIGNED_DIR, "nft_mint_sniping_aligned.json"),
    "nft_buy_displacement": os.path.join(ALIGNED_DIR, "nft_buy_displacement_aligned.json"),
    "nft_auction_overbid": os.path.join(ALIGNED_DIR, "nft_auction_overbid_aligned.json"),
}

# Per-SIDE expectation, not per-dataset: mint_sniping and buy_displacement are both
# defined by the victim's tx FAILING (status=0) -- so the victim never receives the
# NFT and empty token_transfers there is CORRECT, not a gap. Only the attacker side
# should show a real transfer for these two. Auction bids never move the NFT at all
# (settlement happens later, outside this dataset), so neither side is expected to
# have transfers there.
EXPECT_TOKEN_TRANSFERS = {
    "nft_mint_sniping":       {"attacker": True,  "victim": False},
    "nft_buy_displacement":   {"attacker": True,  "victim": False},
    "nft_auction_overbid":    {"attacker": False, "victim": False},
}

SAMPLE_SIZE = 3  # how many full example entries to print per dataset


def check_side(details: dict, label: str, flags: Counter, dataset: str):
    if details.get("input", "0x") in ("0x", "", None):
        flags[f"{label}_input_empty"] += 1
    if details.get("nonce", 0) == 0:
        flags[f"{label}_nonce_zero"] += 1
    if details.get("gas", 0) == 0:
        flags[f"{label}_gas_zero"] += 1
    if details.get("timestamp", 0) == 0:
        flags[f"{label}_timestamp_zero"] += 1
    if details.get("from", "") in ("", None):
        flags[f"{label}_from_missing"] += 1
    if details.get("to", "") in ("", None):
        flags[f"{label}_to_missing"] += 1

    expects_transfer = EXPECT_TOKEN_TRANSFERS[dataset][label]
    has_transfer = bool(details.get("token_transfers"))
    if expects_transfer and not has_transfer:
        flags[f"{label}_token_transfers_empty_UNEXPECTED"] += 1
    if not expects_transfer and has_transfer:
        flags[f"{label}_token_transfers_present_UNEXPECTED"] += 1

    # Cross-check against status: on the side where NO transfer is expected (mint/buy
    # victim), this should coincide with a failed (status=0) tx. If it's succeeding
    # (status=1) AND has no transfer, that's a genuinely different, worth-investigating case.
    if not expects_transfer and dataset != "nft_auction_overbid":
        if details.get("status") == 1 and not has_transfer:
            flags[f"{label}_succeeded_but_no_transfer_INVESTIGATE"] += 1


def check_duplicates(entries: list) -> dict:
    """
    A repeated attackTx alone is EXPECTED (one attacker tx can legitimately
    front-run multiple victims). A true duplicate is the same (attackTx,
    victimTx) PAIR appearing more than once -- that's the same attack
    recorded twice, which would double-count during Monte Carlo/MI.
    """
    pair_counts = Counter()
    attacker_hash_counts = Counter()

    for e in entries:
        pair = (e.get("attackTx"), e.get("victimTx"))
        pair_counts[pair] += 1
        attacker_hash_counts[e.get("attackTx")] += 1

    true_duplicate_pairs = {k: v for k, v in pair_counts.items() if v > 1}
    one_to_many_attackers = {k: v for k, v in attacker_hash_counts.items() if v > 1}

    return {
        "true_duplicate_pairs_count": len(true_duplicate_pairs),
        "true_duplicate_rows_total": sum(true_duplicate_pairs.values()),
        "example_true_duplicates": list(true_duplicate_pairs.items())[:3],
        "attackers_targeting_multiple_victims": len(one_to_many_attackers),
        "max_victims_by_one_attacker": max(one_to_many_attackers.values()) if one_to_many_attackers else 0,
    }


def verify(dataset: str, path: str):
    print("\n" + "=" * 70)
    print(f"DATASET: {dataset}")
    print("=" * 70)

    if not os.path.exists(path):
        print(f"  [NOT FOUND] {path}")
        return

    with open(path, encoding="utf-8") as f:
        entries = json.load(f)

    total = len(entries)
    flags = Counter()

    for e in entries:
        check_side(e.get("attacker_details", {}), "attacker", flags, dataset)
        check_side(e.get("victim_details", {}), "victim", flags, dataset)

    print(f"Total entries: {total}\n")
    print("Flag counts (lower is better; 0 = fully clean):")
    if not flags:
        print("  No issues flagged.")
    for k, v in sorted(flags.items()):
        pct = (v / total * 100) if total else 0
        marker = " <-- CHECK THIS" if pct > 5 else ""
        print(f"  {k}: {v} ({pct:.1f}%){marker}")

    dup_info = check_duplicates(entries)
    print("\nDuplicate-pair check (attackTx + victimTx combined):")
    print(f"  True duplicate pairs (same attack+victim tx recorded 2+ times): "
          f"{dup_info['true_duplicate_pairs_count']} pairs, "
          f"{dup_info['true_duplicate_rows_total']} rows total"
          + (" <-- CHECK THIS" if dup_info['true_duplicate_pairs_count'] > 0 else ""))
    if dup_info["example_true_duplicates"]:
        print(f"    examples: {dup_info['example_true_duplicates']}")
    print(f"  Attackers legitimately targeting multiple victims (expected, not an issue): "
          f"{dup_info['attackers_targeting_multiple_victims']} attackers "
          f"(max {dup_info['max_victims_by_one_attacker']} victims by one attacker)")

    print(f"\n--- {min(SAMPLE_SIZE, total)} sample entries ---")
    for i, e in enumerate(entries[:SAMPLE_SIZE]):
        print(f"\n[{dataset} sample {i+1}] hash={e.get('hash')}")
        print(f"  attacker_details: status={e['attacker_details'].get('status')} "
              f"input_len={len(e['attacker_details'].get('input','') or '')} "
              f"nonce={e['attacker_details'].get('nonce')} value={e['attacker_details'].get('value')} "
              f"gas={e['attacker_details'].get('gas')} gasUsed={e['attacker_details'].get('gasUsed')} "
              f"timestamp={e['attacker_details'].get('timestamp')} "
              f"token_transfers_count={len(e['attacker_details'].get('token_transfers') or [])}")
        print(f"  victim_details:   status={e['victim_details'].get('status')} "
              f"input_len={len(e['victim_details'].get('input','') or '')} "
              f"nonce={e['victim_details'].get('nonce')} value={e['victim_details'].get('value')} "
              f"gas={e['victim_details'].get('gas')} gasUsed={e['victim_details'].get('gasUsed')} "
              f"timestamp={e['victim_details'].get('timestamp')} "
              f"token_transfers_count={len(e['victim_details'].get('token_transfers') or [])}")


if __name__ == "__main__":
    for name, path in FILES.items():
        verify(name, path)