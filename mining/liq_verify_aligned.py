"""
Liquidation Aligned Dataset Verifier
=====================================
Spot-checks liquidation_oracle_displacement_aligned.json and
liquidation_atomic_sandwich_aligned.json.

Structural differences from the NFT verifier, reflecting liquidation's
actual shape:
  - victim_details is EXPECTED to be empty for both P1 and P2A (no real
    victim transaction exists -- see design notes in the aligner script).
    This is NOT flagged as an issue.
  - P1 entries in this file should ALL have a real oracle_details (the
    no-oracle-tx entries were already excluded during alignment) -- if
    any slip through empty, that's a real bug worth catching.
  - P2A's attack_tx == victim_tx by design; victimTx is stored as null
    here (not duplicated), so there's nothing to compare there.
  - Duplicate check is on attackTx alone (not attackTx+victimTx like NFT),
    since victimTx is always null for both liquidation patterns -- a pair
    check would be meaningless here.
"""
import sys as _sys, pathlib as _pl  # repository bootstrap: put paths.py and all section folders on sys.path
_sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / 'paths.py').exists())))
import paths as _paths; _paths.add_to_sys_path()

import json
import os
from collections import Counter
from typing import Dict, List

SCRIPT_DIR = str(__import__('paths').MINING / 'liquidation')
ALIGNED_DIR = os.path.join(SCRIPT_DIR, "aligned_output")

FILES = {
    "liquidation_oracle_displacement": os.path.join(ALIGNED_DIR, "liquidation_oracle_displacement_aligned.json"),
    "liquidation_atomic_sandwich": os.path.join(ALIGNED_DIR, "liquidation_atomic_sandwich_aligned.json"),
}

SAMPLE_SIZE = 3


def check_attacker_details(details: dict, flags: Counter):
    if details.get("input", "0x") in ("0x", "", None):
        flags["attacker_input_empty"] += 1
    if details.get("nonce", 0) == 0:
        flags["attacker_nonce_zero"] += 1
    if details.get("gas", 0) == 0:
        flags["attacker_gas_zero"] += 1
    if details.get("timestamp", 0) == 0:
        flags["attacker_timestamp_zero"] += 1
    if details.get("from", "") in ("", None):
        flags["attacker_from_missing"] += 1
    if details.get("to", "") in ("", None):
        flags["attacker_to_missing"] += 1
    if details.get("status") not in (0, 1):
        flags["attacker_status_not_binary"] += 1


def check_victim_details_is_empty(details: dict, flags: Counter):
    """victim_details SHOULD be empty for every liquidation entry.
    Flag if it's NOT empty -- that would mean something got mirrored in
    by mistake."""
    if details.get("hash") or details.get("from") or details.get("to"):
        flags["victim_details_UNEXPECTEDLY_POPULATED"] += 1


def check_oracle_details(details: dict, flags: Counter, dataset: str):
    if dataset != "liquidation_oracle_displacement":
        return
    # Every entry in this file should have survived the no-oracle-tx exclusion
    if not details.get("hash"):
        flags["oracle_details_EMPTY_SHOULD_HAVE_BEEN_EXCLUDED"] += 1
        return
    if details.get("input", "0x") in ("0x", "", None):
        flags["oracle_input_empty"] += 1
    if details.get("timestamp", 0) == 0:
        flags["oracle_timestamp_zero"] += 1
    if details.get("from", "") in ("", None):
        flags["oracle_from_missing"] += 1


def check_duplicates(entries: list) -> dict:
    attack_tx_counts = Counter(e.get("attackTx") for e in entries)
    dup_hashes = [k for k, v in attack_tx_counts.items() if v > 1]

    # For each duplicated attackTx, check whether the rows differ meaningfully
    # (different victim/borrower -- legitimate one-tx-multiple-borrowers case)
    # or are fully identical (a true duplicate row that should be deduped).
    by_hash: Dict[str, list] = {}
    for e in entries:
        h = e.get("attackTx")
        if h in dup_hashes:
            by_hash.setdefault(h, []).append(e)

    legitimate_multi_victim = []
    true_full_duplicates = []
    for h, rows in by_hash.items():
        victims = {r.get("victim") for r in rows}
        if len(victims) > 1:
            legitimate_multi_victim.append({"attackTx": h, "distinct_victims": len(victims), "row_count": len(rows)})
        else:
            # Same attackTx AND same victim -- check if the rows are fully identical
            serialized = {json.dumps(r, sort_keys=True, default=str) for r in rows}
            if len(serialized) == 1:
                true_full_duplicates.append({"attackTx": h, "victim": next(iter(victims)), "row_count": len(rows)})
            else:
                # same attackTx + same victim, but rows differ -- find exactly which
                # top-level fields (and which extra sub-fields) differ, so it's clear
                # whether this is a stale re-run or a genuinely different oracle match.
                diff_fields = []
                base = rows[0]
                for other in rows[1:]:
                    for key in set(base.keys()) | set(other.keys()):
                        if key in ("attacker_details", "oracle_details", "victim_details"):
                            sub_base = base.get(key, {}) or {}
                            sub_other = other.get(key, {}) or {}
                            for subkey in set(sub_base.keys()) | set(sub_other.keys()):
                                if sub_base.get(subkey) != sub_other.get(subkey):
                                    diff_fields.append(f"{key}.{subkey}")
                        elif base.get(key) != other.get(key):
                            diff_fields.append(key)
                legitimate_multi_victim.append({
                    "attackTx": h, "distinct_victims": 1, "row_count": len(rows),
                    "differing_fields": sorted(set(diff_fields)),
                })

    return {
        "total_duplicated_hashes": len(dup_hashes),
        "total_duplicated_rows": sum(attack_tx_counts[h] for h in dup_hashes),
        "legitimate_multi_victim_count": len(legitimate_multi_victim),
        "legitimate_multi_victim_examples": legitimate_multi_victim,
        "true_full_duplicate_count": len(true_full_duplicates),
        "true_full_duplicate_examples": true_full_duplicates[:5],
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
        check_attacker_details(e.get("attacker_details", {}), flags)
        check_victim_details_is_empty(e.get("victim_details", {}), flags)
        check_oracle_details(e.get("oracle_details", {}), flags, dataset)

    print(f"Total entries: {total}\n")
    print("Flag counts (lower is better; 0 = fully clean):")
    if not flags:
        print("  No issues flagged.")
    for k, v in sorted(flags.items()):
        pct = (v / total * 100) if total else 0
        marker = " <-- CHECK THIS" if pct > 5 or "UNEXPECTED" in k or "SHOULD_HAVE" in k else ""
        print(f"  {k}: {v} ({pct:.1f}%){marker}")

    dup_info = check_duplicates(entries)
    print(f"\nDuplicate attackTx check:")
    print(f"  Total duplicated hashes: {dup_info['total_duplicated_hashes']} "
          f"({dup_info['total_duplicated_rows']} rows total)")
    print(f"  Legitimate (different victim/borrower per row): "
          f"{dup_info['legitimate_multi_victim_count']}")
    if dup_info["legitimate_multi_victim_examples"]:
        for ex in dup_info["legitimate_multi_victim_examples"]:
            print(f"    {ex}")
    print(f"  TRUE full duplicates (identical row repeated -- should likely be deduped): "
          f"{dup_info['true_full_duplicate_count']}"
          + (" <-- CHECK THIS" if dup_info['true_full_duplicate_count'] > 0 else ""))
    if dup_info["true_full_duplicate_examples"]:
        print(f"    examples: {dup_info['true_full_duplicate_examples']}")

    print(f"\n--- {min(SAMPLE_SIZE, total)} sample entries ---")
    for i, e in enumerate(entries[:SAMPLE_SIZE]):
        ad = e.get("attacker_details", {})
        od = e.get("oracle_details", {})
        print(f"\n[{dataset} sample {i+1}] hash={e.get('hash')}")
        print(f"  attacker_details: status={ad.get('status')} input_len={len(ad.get('input','') or '')} "
              f"nonce={ad.get('nonce')} value={ad.get('value')} gas={ad.get('gas')} "
              f"gasUsed={ad.get('gasUsed')} timestamp={ad.get('timestamp')} "
              f"from={ad.get('from')} to={ad.get('to')}")
        if dataset == "liquidation_oracle_displacement":
            print(f"  oracle_details:   hash={od.get('hash')} status={od.get('status')} "
                  f"input_len={len(od.get('input','') or '')} timestamp={od.get('timestamp')} "
                  f"from={od.get('from')} to={od.get('to')} "
                  f"delta_blocks={od.get('extra',{}).get('oracle_delta_blocks')} "
                  f"same_block={od.get('extra',{}).get('oracle_same_block')}")


if __name__ == "__main__":
    for name, path in FILES.items():
        verify(name, path)