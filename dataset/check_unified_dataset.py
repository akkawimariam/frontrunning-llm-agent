"""
check_unified_hash_overlaps.py
==============================
Load unified_dataset_all_8_labels.json and report transaction-hash overlaps:

  A) WITHIN A SINGLE ENTRY
     - attacker hash == victim hash (same entry)
     - duplicate attacker hashes inside one entry (attacker_transactions)
     - duplicate victim hashes inside one entry (rare; usually one victim)

  B) WITHIN THE SAME LABEL (across entries)
     - same hash used as ATTACKER in 2+ entries of that label
     - same hash used as VICTIM in 2+ entries of that label
     - same hash used as ATTACKER in one entry and VICTIM in another
       (still same label)

  C) ACROSS DIFFERENT LABELS
     - same hash appears under two+ labels, with role breakdown
       (attacker vs victim vs profit vs oracle)

Roles extracted per entry (when present / non-empty):
  attacker: attackTx, attacker_details.hash, attacker_transactions[].hash
  victim:   victimTx, victim_details.hash
  profit:   profitTx, profits_details.hash          (label 1 mainly)
  oracle:   oracle_details.hash                     (label 6 mainly)

Usage (from this folder or thesis root):
    py check_unified_hash_overlaps.py
    py check_unified_hash_overlaps.py --dataset "path\\to\\unified_dataset_all_8_labels.json"
    py check_unified_hash_overlaps.py --max-examples 20
"""

from __future__ import annotations
import sys as _sys, pathlib as _pl  # repository bootstrap: put paths.py and all section folders on sys.path
_sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / 'paths.py').exists())))
import paths as _paths; _paths.add_to_sys_path()

import argparse
import json
import os
from collections import Counter, defaultdict
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Set, Tuple

SCRIPT_DIR = str(__import__('paths').DATASET)
DEFAULT_DATASET = os.path.join(SCRIPT_DIR, "unified_dataset_all_8_labels.json")
DEFAULT_REPORT = os.path.join(SCRIPT_DIR, "unified_hash_overlap_report.json")

LABEL_NAMES = {
    0: "displacement",
    1: "insertion",
    2: "suppression",
    3: "nft_mint_sniping",
    4: "nft_buy_displacement",
    5: "nft_auction_reactive_overbid",
    6: "liquidation_oracle_displacement",
    7: "liquidation_atomic_sandwich",
}


def _norm_hash(h: Any) -> Optional[str]:
    if not isinstance(h, str):
        return None
    h = h.strip().lower()
    if not h or h in ("0x", "none", "null"):
        return None
    if not h.startswith("0x"):
        return None
    return h


def _dict_hash(d: Any) -> Optional[str]:
    if not isinstance(d, dict):
        return None
    return _norm_hash(d.get("hash"))


def extract_role_hashes(entry: Dict) -> Dict[str, Set[str]]:
    """Return role -> set of tx hashes for this entry."""
    roles: Dict[str, Set[str]] = {
        "attacker": set(),
        "victim": set(),
        "profit": set(),
        "oracle": set(),
    }

    for h in (
        _norm_hash(entry.get("attackTx")),
        _dict_hash(entry.get("attacker_details")),
    ):
        if h:
            roles["attacker"].add(h)

    for tx in entry.get("attacker_transactions") or []:
        if isinstance(tx, dict):
            h = _norm_hash(tx.get("hash"))
            if h:
                roles["attacker"].add(h)

    for h in (
        _norm_hash(entry.get("victimTx")),
        _dict_hash(entry.get("victim_details")),
    ):
        if h:
            roles["victim"].add(h)

    for h in (
        _norm_hash(entry.get("profitTx")),
        _dict_hash(entry.get("profits_details")),
    ):
        if h:
            roles["profit"].add(h)

    h = _dict_hash(entry.get("oracle_details"))
    if h:
        roles["oracle"].add(h)

    return roles


def label_name(lbl: Any) -> str:
    try:
        i = int(lbl)
        return f"{i} ({LABEL_NAMES.get(i, 'unknown')})"
    except (TypeError, ValueError):
        return str(lbl)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default=DEFAULT_DATASET)
    ap.add_argument("--out", default=DEFAULT_REPORT,
                    help="JSON report path")
    ap.add_argument("--max-examples", type=int, default=15,
                    help="Max example hashes printed per category in console")
    args = ap.parse_args()

    print("=" * 72)
    print("UNIFIED DATASET HASH OVERLAP DIAGNOSTIC")
    print("=" * 72)
    print(f"\nLoading: {args.dataset}")
    with open(args.dataset, "r", encoding="utf-8") as f:
        entries = json.load(f)
    print(f"  Loaded {len(entries):,} entries")

    # ------------------------------------------------------------------
    # Index: hash -> list of (entry_index, label, role)
    # ------------------------------------------------------------------
    hash_index: Dict[str, List[Tuple[int, int, str]]] = defaultdict(list)
    label_counts = Counter()

    # A) within-entry issues
    within_entry_attacker_eq_victim: List[Dict] = []
    within_entry_dup_attacker: List[Dict] = []
    within_entry_attacker_eq_profit: List[Dict] = []
    within_entry_attacker_eq_oracle: List[Dict] = []

    for i, e in enumerate(entries):
        lbl = e.get("label")
        if lbl is None:
            continue
        lbl = int(lbl)
        label_counts[lbl] += 1
        roles = extract_role_hashes(e)

        # within-entry: attacker ∩ victim
        both = roles["attacker"] & roles["victim"]
        if both:
            within_entry_attacker_eq_victim.append({
                "entry_index": i,
                "label": lbl,
                "label_name": LABEL_NAMES.get(lbl),
                "shared_hashes": sorted(both),
                "attackTx": e.get("attackTx"),
                "victimTx": e.get("victimTx"),
            })

        # within-entry: duplicate attacker hashes from multiple sources
        # (attacker_transactions may repeat attackTx — report only if
        # attacker_transactions has internal dups)
        atx_list = []
        for tx in e.get("attacker_transactions") or []:
            if isinstance(tx, dict):
                h = _norm_hash(tx.get("hash"))
                if h:
                    atx_list.append(h)
        if len(atx_list) != len(set(atx_list)):
            within_entry_dup_attacker.append({
                "entry_index": i,
                "label": lbl,
                "label_name": LABEL_NAMES.get(lbl),
                "attacker_transactions_hashes": atx_list,
                "duplicate_hashes": sorted({
                    h for h in atx_list if atx_list.count(h) > 1
                }),
            })

        both_ap = roles["attacker"] & roles["profit"]
        if both_ap:
            within_entry_attacker_eq_profit.append({
                "entry_index": i,
                "label": lbl,
                "shared_hashes": sorted(both_ap),
            })
        both_ao = roles["attacker"] & roles["oracle"]
        if both_ao:
            within_entry_attacker_eq_oracle.append({
                "entry_index": i,
                "label": lbl,
                "shared_hashes": sorted(both_ao),
            })

        for role, hashes in roles.items():
            for h in hashes:
                hash_index[h].append((i, lbl, role))

    # ------------------------------------------------------------------
    # B) same-label overlaps across entries
    # C) cross-label overlaps
    # ------------------------------------------------------------------
    # For each hash, summarize by label and role
    same_label_attacker_multi: Dict[int, List[Dict]] = defaultdict(list)
    same_label_victim_multi: Dict[int, List[Dict]] = defaultdict(list)
    same_label_attacker_and_victim: Dict[int, List[Dict]] = defaultdict(list)
    cross_label_overlaps: List[Dict] = []

    for h, occs in hash_index.items():
        # unique (entry_index, label, role) already listed; group
        by_label: Dict[int, Dict[str, Set[int]]] = defaultdict(
            lambda: defaultdict(set)
        )
        for idx, lbl, role in occs:
            by_label[lbl][role].add(idx)

        labels_present = sorted(by_label.keys())

        # same-label analysis
        for lbl, role_map in by_label.items():
            att_entries = role_map.get("attacker", set())
            vic_entries = role_map.get("victim", set())
            if len(att_entries) >= 2:
                same_label_attacker_multi[lbl].append({
                    "hash": h,
                    "n_entries": len(att_entries),
                    "entry_indices": sorted(att_entries)[:50],
                })
            if len(vic_entries) >= 2:
                same_label_victim_multi[lbl].append({
                    "hash": h,
                    "n_entries": len(vic_entries),
                    "entry_indices": sorted(vic_entries)[:50],
                })
            # attacker in one entry, victim in another (or same — already covered)
            if att_entries and vic_entries:
                # only interesting if at least one pair of distinct entries,
                # OR same entry (within-entry already tracked — still list
                # cross-entry A/V of same label)
                if att_entries != vic_entries or len(att_entries | vic_entries) >= 2:
                    same_label_attacker_and_victim[lbl].append({
                        "hash": h,
                        "attacker_entry_indices": sorted(att_entries)[:50],
                        "victim_entry_indices": sorted(vic_entries)[:50],
                        "same_entry_also": bool(att_entries & vic_entries),
                    })

        # cross-label
        if len(labels_present) >= 2:
            label_role_summary = {}
            for lbl in labels_present:
                label_role_summary[str(lbl)] = {
                    "label_name": LABEL_NAMES.get(lbl),
                    "roles": {
                        role: sorted(idxs)[:30]
                        for role, idxs in by_label[lbl].items()
                        if idxs
                    },
                    "role_names": sorted(by_label[lbl].keys()),
                }
            cross_label_overlaps.append({
                "hash": h,
                "labels": labels_present,
                "label_names": [LABEL_NAMES.get(l) for l in labels_present],
                "by_label": label_role_summary,
            })

    # ------------------------------------------------------------------
    # Console report
    # ------------------------------------------------------------------
    def show(title: str, items: List, key_fn=None):
        print(f"\n--- {title} ---")
        print(f"  count: {len(items):,}")
        for item in items[: args.max_examples]:
            if key_fn:
                print(f"  {key_fn(item)}")
            else:
                print(f"  {item}")
        if len(items) > args.max_examples:
            print(f"  ... ({len(items) - args.max_examples:,} more; see JSON report)")

    print("\n" + "=" * 72)
    print("ENTRY COUNTS BY LABEL")
    print("=" * 72)
    for lbl in sorted(label_counts):
        print(f"  {label_name(lbl)}: {label_counts[lbl]:,}")

    print("\n" + "=" * 72)
    print("A) WITHIN A SINGLE ENTRY")
    print("=" * 72)
    show(
        "Attacker hash == Victim hash (same entry)",
        within_entry_attacker_eq_victim,
        lambda x: (
            f"label={x['label']} idx={x['entry_index']} "
            f"shared={x['shared_hashes']}"
        ),
    )
    # breakdown by label
    by_lbl = Counter(x["label"] for x in within_entry_attacker_eq_victim)
    if by_lbl:
        print("  by label:")
        for lbl, c in sorted(by_lbl.items()):
            print(f"    {label_name(lbl)}: {c:,}")

    show(
        "Duplicate hashes inside attacker_transactions list",
        within_entry_dup_attacker,
        lambda x: (
            f"label={x['label']} idx={x['entry_index']} "
            f"dups={x['duplicate_hashes']}"
        ),
    )
    show(
        "Attacker hash == Profit hash (same entry)",
        within_entry_attacker_eq_profit,
        lambda x: f"label={x['label']} idx={x['entry_index']} shared={x['shared_hashes']}",
    )
    show(
        "Attacker hash == Oracle hash (same entry)",
        within_entry_attacker_eq_oracle,
        lambda x: f"label={x['label']} idx={x['entry_index']} shared={x['shared_hashes']}",
    )

    print("\n" + "=" * 72)
    print("B) WITHIN THE SAME LABEL (across entries)")
    print("=" * 72)
    for lbl in sorted(set(label_counts) | set(same_label_attacker_multi)
                      | set(same_label_victim_multi)
                      | set(same_label_attacker_and_victim)):
        print(f"\n  Label {label_name(lbl)}:")
        a = same_label_attacker_multi.get(lbl, [])
        v = same_label_victim_multi.get(lbl, [])
        av = same_label_attacker_and_victim.get(lbl, [])
        print(f"    hashes used as ATTACKER in 2+ entries: {len(a):,}")
        for item in a[: args.max_examples]:
            print(f"      {item['hash']}  n_entries={item['n_entries']}  "
                  f"idxs={item['entry_indices'][:8]}")
        if len(a) > args.max_examples:
            print(f"      ... ({len(a) - args.max_examples:,} more)")

        print(f"    hashes used as VICTIM in 2+ entries:   {len(v):,}")
        for item in v[: args.max_examples]:
            print(f"      {item['hash']}  n_entries={item['n_entries']}  "
                  f"idxs={item['entry_indices'][:8]}")
        if len(v) > args.max_examples:
            print(f"      ... ({len(v) - args.max_examples:,} more)")

        print(f"    hashes used as ATTACKER in some entries AND VICTIM in "
              f"some (same label): {len(av):,}")
        for item in av[: args.max_examples]:
            print(
                f"      {item['hash']}  "
                f"attacker_idxs={item['attacker_entry_indices'][:5]}  "
                f"victim_idxs={item['victim_entry_indices'][:5]}  "
                f"same_entry_also={item['same_entry_also']}"
            )
        if len(av) > args.max_examples:
            print(f"      ... ({len(av) - args.max_examples:,} more)")

    print("\n" + "=" * 72)
    print("C) ACROSS DIFFERENT LABELS")
    print("=" * 72)
    print(f"  hashes appearing under 2+ labels: {len(cross_label_overlaps):,}")

    # pair summary: (label_a, role_a) <-> (label_b, role_b)
    pair_role_counts = Counter()
    label_pair_counts = Counter()
    for item in cross_label_overlaps:
        labs = item["labels"]
        for i, la in enumerate(labs):
            for lb in labs[i + 1:]:
                label_pair_counts[(min(la, lb), max(la, lb))] += 1
                roles_a = item["by_label"][str(la)]["role_names"]
                roles_b = item["by_label"][str(lb)]["role_names"]
                for ra in roles_a:
                    for rb in roles_b:
                        pair_role_counts[
                            (min(la, lb), max(la, lb), ra, rb)
                        ] += 1

    print("\n  Label-pair overlap counts (how many shared hashes):")
    for (la, lb), c in sorted(label_pair_counts.items(), key=lambda x: -x[1]):
        print(f"    {label_name(la)}  <->  {label_name(lb)}: {c:,} hashes")

    print("\n  Label-pair × role breakdown (top 40):")
    for (la, lb, ra, rb), c in sorted(
        pair_role_counts.items(), key=lambda x: -x[1]
    )[:40]:
        print(
            f"    {label_name(la)}[{ra}]  <->  {label_name(lb)}[{rb}]: "
            f"{c:,} hashes"
        )

    print(f"\n  Example cross-label hashes (up to {args.max_examples}):")
    for item in cross_label_overlaps[: args.max_examples]:
        bits = []
        for lbl_s, info in item["by_label"].items():
            bits.append(
                f"L{lbl_s}/{info['label_name']}:{','.join(info['role_names'])}"
            )
        print(f"    {item['hash']}  |  {' ; '.join(bits)}")
    if len(cross_label_overlaps) > args.max_examples:
        print(f"    ... ({len(cross_label_overlaps) - args.max_examples:,} more)")

    # ------------------------------------------------------------------
    # JSON report
    # ------------------------------------------------------------------
    report = {
        "run_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": args.dataset,
        "n_entries": len(entries),
        "label_counts": {str(k): v for k, v in sorted(label_counts.items())},
        "within_entry": {
            "attacker_eq_victim": {
                "count": len(within_entry_attacker_eq_victim),
                "by_label": dict(Counter(
                    x["label"] for x in within_entry_attacker_eq_victim
                )),
                "examples": within_entry_attacker_eq_victim[:500],
            },
            "dup_attacker_transactions": {
                "count": len(within_entry_dup_attacker),
                "examples": within_entry_dup_attacker[:500],
            },
            "attacker_eq_profit": {
                "count": len(within_entry_attacker_eq_profit),
                "examples": within_entry_attacker_eq_profit[:200],
            },
            "attacker_eq_oracle": {
                "count": len(within_entry_attacker_eq_oracle),
                "examples": within_entry_attacker_eq_oracle[:200],
            },
        },
        "within_label": {
            str(lbl): {
                "attacker_hash_in_2plus_entries": {
                    "count": len(same_label_attacker_multi.get(lbl, [])),
                    "examples": same_label_attacker_multi.get(lbl, [])[:200],
                },
                "victim_hash_in_2plus_entries": {
                    "count": len(same_label_victim_multi.get(lbl, [])),
                    "examples": same_label_victim_multi.get(lbl, [])[:200],
                },
                "hash_as_attacker_and_victim_across_entries": {
                    "count": len(same_label_attacker_and_victim.get(lbl, [])),
                    "examples": same_label_attacker_and_victim.get(lbl, [])[:200],
                },
            }
            for lbl in sorted(label_counts)
        },
        "cross_label": {
            "n_hashes_in_2plus_labels": len(cross_label_overlaps),
            "label_pair_counts": {
                f"{a}-{b}": c
                for (a, b), c in sorted(label_pair_counts.items())
            },
            "label_pair_role_counts": {
                f"{a}[{ra}]-{b}[{rb}]": c
                for (a, b, ra, rb), c in sorted(pair_role_counts.items())
            },
            "examples": cross_label_overlaps[:2000],
        },
        "notes": {
            "attacker_sources": [
                "attackTx",
                "attacker_details.hash",
                "attacker_transactions[].hash",
            ],
            "victim_sources": ["victimTx", "victim_details.hash"],
            "profit_sources": ["profitTx", "profits_details.hash"],
            "oracle_sources": ["oracle_details.hash"],
            "label_7_note": (
                "Label 7 is atomic (attacker==victim==profit by design in "
                "detector docs); within-entry attacker==victim may be expected "
                "to be zero if victim_details is empty — check aligner."
            ),
        },
    }

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(f"\nWrote full report:\n  {args.out}")


if __name__ == "__main__":
    main()
