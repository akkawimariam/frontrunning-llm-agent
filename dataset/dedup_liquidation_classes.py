"""
dedup_label6_vs_label7_attacker_hashes.py
=========================================
Prefer Label 7 over Label 6 when the same attacker tx hash appears in both.

Removes Label-6 entries whose attacker hash(es) also appear as attacker
hashes under Label 7. Label-7 entries are kept unchanged.

Writes:
  - updated unified_dataset_all_8_labels.json (in place)
  - label6_removed_due_to_label7_overlap.json  (full removed entries for restore)
  - label6_vs_label7_dedup_audit.json
"""

from __future__ import annotations
import sys as _sys, pathlib as _pl  # repository bootstrap: put paths.py and all section folders on sys.path
_sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / 'paths.py').exists())))
import paths as _paths; _paths.add_to_sys_path()

import json
import os
from collections import Counter
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Set

SCRIPT_DIR = str(__import__('paths').DATASET)
UNIFIED = os.path.join(SCRIPT_DIR, "unified_dataset_all_8_labels.json")
REMOVED_ENTRIES = os.path.join(
    SCRIPT_DIR, "label6_removed_due_to_label7_overlap.json"
)
AUDIT = os.path.join(SCRIPT_DIR, "label6_vs_label7_dedup_audit.json")


def _norm_hash(h: Any) -> Optional[str]:
    if not isinstance(h, str):
        return None
    h = h.strip().lower()
    if not h or h in ("0x", "none", "null"):
        return None
    if not h.startswith("0x"):
        return None
    return h


def attacker_hashes(entry: Dict) -> Set[str]:
    out: Set[str] = set()
    for h in (
        _norm_hash(entry.get("attackTx")),
        _norm_hash((entry.get("attacker_details") or {}).get("hash"))
        if isinstance(entry.get("attacker_details"), dict)
        else None,
    ):
        if h:
            out.add(h)
    for tx in entry.get("attacker_transactions") or []:
        if isinstance(tx, dict):
            h = _norm_hash(tx.get("hash"))
            if h:
                out.add(h)
    return out


def main() -> None:
    print(f"Loading {UNIFIED} ...")
    with open(UNIFIED, "r", encoding="utf-8") as f:
        entries: List[Dict] = json.load(f)
    n_before = len(entries)
    before_counts = Counter(int(e["label"]) for e in entries if e.get("label") is not None)
    print(f"  n={n_before:,}")
    print(f"  label counts: {dict(sorted(before_counts.items()))}")

    label7_attacker: Set[str] = set()
    for e in entries:
        if e.get("label") == 7:
            label7_attacker |= attacker_hashes(e)
    print(f"  unique Label-7 attacker hashes: {len(label7_attacker):,}")

    removed_meta: List[Dict] = []
    removed_entries: List[Dict] = []
    kept: List[Dict] = []
    for i, e in enumerate(entries):
        if e.get("label") == 6:
            ahashes = attacker_hashes(e)
            overlap = sorted(ahashes & label7_attacker)
            if overlap:
                removed_meta.append({
                    "entry_index_before": i,
                    "attackTx": e.get("attackTx"),
                    "overlapping_attacker_hashes": overlap,
                    "label_kept_as": 7,
                })
                removed_entries.append(e)
                continue
        kept.append(e)

    after_counts = Counter(int(e["label"]) for e in kept if e.get("label") is not None)
    print(f"\nRemoved {len(removed_meta):,} Label-6 entries (prefer Label 7)")
    print(f"  n_after={len(kept):,}")
    print(f"  label counts after: {dict(sorted(after_counts.items()))}")

    print(f"\nWriting removed Label-6 entries -> {REMOVED_ENTRIES}")
    with open(REMOVED_ENTRIES, "w", encoding="utf-8") as f:
        json.dump(removed_entries, f, ensure_ascii=False)
    print(f"  saved {len(removed_entries):,} entries")

    print(f"Writing updated unified dataset -> {UNIFIED}")
    with open(UNIFIED, "w", encoding="utf-8") as f:
        json.dump(kept, f, ensure_ascii=False)
    print("  done.")

    # Verify no remaining L6/L7 attacker overlap
    l7 = set()
    for e in kept:
        if e.get("label") == 7:
            l7 |= attacker_hashes(e)
    remaining = 0
    for e in kept:
        if e.get("label") == 6 and (attacker_hashes(e) & l7):
            remaining += 1
    print(f"Post-check remaining L6 entries with L7 attacker hash: {remaining}")

    audit = {
        "run_at_utc": datetime.now(timezone.utc).isoformat(),
        "policy": "If attacker hash appears in both label 6 and 7, keep only label 7.",
        "unified_path": UNIFIED,
        "removed_entries_path": REMOVED_ENTRIES,
        "n_before": n_before,
        "n_after": len(kept),
        "n_removed_label6": len(removed_meta),
        "label_counts_before": {str(k): v for k, v in sorted(before_counts.items())},
        "label_counts_after": {str(k): v for k, v in sorted(after_counts.items())},
        "n_unique_label7_attacker_hashes": len(label7_attacker),
        "post_check_remaining_l6_with_l7_attacker_hash": remaining,
        "removed_examples": removed_meta[:50],
        "removed_all_attackTx": [r.get("attackTx") for r in removed_meta],
    }
    with open(AUDIT, "w", encoding="utf-8") as f:
        json.dump(audit, f, indent=2, ensure_ascii=False)
    print(f"Wrote audit: {AUDIT}")


if __name__ == "__main__":
    main()
