"""
build_entry_windows.py — Restructure each labeled entry into a single
chronologically-ordered transaction stream with per-transaction role
tags (attacker / victim / profit / oracle / normal).

For every entry:
  1. Collect all role-tagged transactions present on the entry:
       - attacker_details          -> role "attacker" (labels 0,3,4,5,6,7)
       - attacker_transactions[]   -> role "attacker", EVERY entry in the
                                      list (label 2's flood; all legs are
                                      genuine attack participants, not
                                      just first/last)
       - victim_details            -> role "victim"   (labels 0,1,3,4,5;
                                      absent for 6/7)
       - profits_details           -> role "profit"   (label 1 ONLY;
                                      must be a list of exactly length 1.
                                      Non-label-1 entries with non-empty
                                      profits_details / profitTx RAISE.)
       - oracle_details            -> role "oracle"   (label 6 only)
  2. Collect normal_transactions -> role "normal".
  3. Dedup by hash WITHIN the entry: if a normal_transactions entry's
     hash matches any role-tagged transaction's hash, the normal copy is
     DROPPED and the role-tagged version is kept (a real attack/victim/
     profit/oracle tx should never also appear as "normal").
  4. Merge everything into one list, sorted chronologically by
     (blockNumber, transactionIndex).
  5. Emit a window object with a `roles` summary (hashes) + the full
     ordered `transactions` list, each carrying its `role`.

Usage:
    python preprocess.py --input /path/to/unified_dataset_all_8_labels.json \
                         --output /path/to/entry_windows.json \
                         --stats-output /path/to/entry_windows_stats.json

Optional remediation for known Label-0 profit contamination (30 rows in
the Aug 2026 unified corpus that carry Insertion-shaped profits_details
while labeled Displacement). Without --drop-label0-profit-anomalies the
hard-fail rule below will stop the build on those rows:
    python preprocess.py ... --drop-label0-profit-anomalies \
        --anomaly-audit-output label0_profit_anomaly_drops.json
"""
import sys as _sys, pathlib as _pl  # repository bootstrap: put paths.py and all section folders on sys.path
_sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / 'paths.py').exists())))
import paths as _paths; _paths.add_to_sys_path()

import json
import argparse
from collections import defaultdict
from datetime import datetime, timezone


# Dict-shaped role detail fields only. profits_details is intentionally
# NOT in this loop: upstream stores it as a list, and only Label 1 may
# ingest it (see collect_profit_transaction).
DICT_ROLE_DETAIL_FIELDS = [
    ("attacker_details", "attacker"),
    ("victim_details", "victim"),
    ("oracle_details", "oracle"),
]


class ProfitIngestError(ValueError):
    """Raised when profits_details / profitTx violate the locked schema."""


def sort_key(tx):
    """Sort key tolerant of missing blockNumber/transactionIndex (treat
    missing as 0 so such entries sort first rather than raising)."""
    return (tx.get("blockNumber") or 0, tx.get("transactionIndex") or 0)


def _hash_norm(h):
    if h is None:
        return None
    if isinstance(h, str):
        return h.lower()
    return h


def _profits_details_nonempty(pd):
    if isinstance(pd, list):
        return len(pd) > 0
    if isinstance(pd, dict):
        return bool(pd.get("hash"))
    return pd is not None


def collect_profit_transaction(entry):
    """Label-1-only profit ingest with hard shape checks.

    Locked schema (evaluate_model.LABEL_ALLOWED_ROLES):
      - Label 1: profit_tx allowed; profits_details must be a list of
        exactly length 1 whose sole element is a dict with hash.
      - Any other label: profit_tx must stay null; non-empty
        profits_details or a set profitTx is a hard error (do not
        silently skip — that is how this bug stayed invisible).

    Returns:
      (tx_dict, "profit") or None if label != 1 and no profit fields.
    """
    label = entry.get("label")
    pd = entry.get("profits_details")
    profit_tx_field = entry.get("profitTx")

    if label == 1:
        if not isinstance(pd, list):
            raise ProfitIngestError(
                f"Label 1 entry requires profits_details as a list of "
                f"exactly length 1; got type={type(pd).__name__!r} "
                f"(attackTx={entry.get('attackTx')!r})"
            )
        if len(pd) != 1:
            raise ProfitIngestError(
                f"Label 1 entry requires profits_details length == 1; "
                f"got len={len(pd)} (attackTx={entry.get('attackTx')!r}). "
                f"Refusing to guess a canonical profit_tx."
            )
        profit_tx = pd[0]
        if not isinstance(profit_tx, dict) or not profit_tx.get("hash"):
            raise ProfitIngestError(
                f"Label 1 profits_details[0] must be a dict with a non-empty "
                f"hash; got {type(profit_tx).__name__!r} "
                f"(attackTx={entry.get('attackTx')!r})"
            )
        if not profit_tx_field:
            raise ProfitIngestError(
                f"Label 1 entry missing top-level profitTx "
                f"(attackTx={entry.get('attackTx')!r})"
            )
        if _hash_norm(profit_tx_field) != _hash_norm(profit_tx["hash"]):
            raise ProfitIngestError(
                f"Label 1 profitTx {profit_tx_field!r} != "
                f"profits_details[0].hash {profit_tx['hash']!r} "
                f"(attackTx={entry.get('attackTx')!r})"
            )
        return (profit_tx, "profit")

    # Non-Label-1: never ingest profit. Non-empty profit fields are
    # schema violations — raise so the pipeline cannot silently pass.
    if _profits_details_nonempty(pd) or profit_tx_field:
        raise ProfitIngestError(
            f"Label {label} must not carry profit fields "
            f"(locked schema: profit_tx only for Label 1). "
            f"profits_details non-empty={_profits_details_nonempty(pd)}, "
            f"profitTx={profit_tx_field!r}, "
            f"attackTx={entry.get('attackTx')!r}. "
            f"Remediate (drop / relabel / strip) before rebuild."
        )
    return None


def collect_role_transactions(entry):
    """
    Returns:
      role_txs: list of (tx_dict, role_str) for every real role-tagged
                transaction found on this entry (skips empty/placeholder
                detail dicts, e.g. label 6/7's empty victim_details).
      role_hash_map: dict hash -> role, for dedup lookups.
    """
    role_txs = []
    role_hash_map = {}

    for field, role in DICT_ROLE_DETAIL_FIELDS:
        d = entry.get(field)
        if isinstance(d, dict) and d.get("hash"):
            role_txs.append((d, role))
            role_hash_map[d["hash"]] = role

    # Label 2's flood: every attacker_transactions entry is a genuine
    # attack participant, tagged "attacker" individually.
    for tx in entry.get("attacker_transactions") or []:
        if isinstance(tx, dict) and tx.get("hash"):
            role_txs.append((tx, "attacker"))
            role_hash_map[tx["hash"]] = "attacker"

    profit = collect_profit_transaction(entry)
    if profit is not None:
        tx, role = profit
        role_txs.append((tx, role))
        role_hash_map[tx["hash"]] = role

    return role_txs, role_hash_map


def is_label0_profit_anomaly(entry):
    """True iff label==0 and profits_details is a non-empty list (the
    known Aug 2026 contamination shape: Insertion-like third leg on a
    Displacement label)."""
    if entry.get("label") != 0:
        return False
    pd = entry.get("profits_details")
    return isinstance(pd, list) and len(pd) > 0


def drop_label0_profit_anomalies(dataset):
    """Remove Label-0 rows with non-empty profits_details.

    Returns (cleaned_dataset, audit_records).
    """
    kept = []
    audit = []
    for i, entry in enumerate(dataset):
        if is_label0_profit_anomaly(entry):
            pd = entry.get("profits_details") or []
            audit.append({
                "source_index": i,
                "label": entry.get("label"),
                "attackTx": entry.get("attackTx"),
                "victimTx": entry.get("victimTx"),
                "profitTx": entry.get("profitTx"),
                "profits_details_len": len(pd) if isinstance(pd, list) else None,
                "remediation": "dropped",
                "reason": (
                    "Label 0 with non-empty profits_details violates locked "
                    "schema (profit_tx only for Label 1). Rows are "
                    "Insertion-shaped sandwiches mislabeled or contaminated "
                    "as Displacement; dropped rather than relabeled without "
                    "phase-4 re-validation."
                ),
            })
            continue
        kept.append(entry)
    return kept, audit


def build_window(entry, entry_index):
    label = entry.get("label")
    role_txs, role_hash_map = collect_role_transactions(entry)

    normals = entry.get("normal_transactions") or []

    merged = []
    dropped_normal_dup_count = 0
    seen_hashes = set()

    # Add role-tagged transactions first (always kept).
    for tx, role in role_txs:
        h = tx.get("hash")
        if h in seen_hashes:
            # A transaction appearing in two role slots at once (e.g.
            # duplicated across attacker_details and attacker_transactions)
            # -- keep the first tag, skip the duplicate entry itself.
            continue
        seen_hashes.add(h)
        merged.append({**tx, "role": role})

    # Add normals, dropping any whose hash collides with a role-tagged tx.
    normal_seen_hashes = set()
    for tx in normals:
        h = tx.get("hash")
        if h is not None and h in role_hash_map:
            dropped_normal_dup_count += 1
            continue
        if h is not None and h in normal_seen_hashes:
            # within-normals duplicate (shouldn't happen per sampling
            # design, but guard anyway) -- keep first occurrence only
            dropped_normal_dup_count += 1
            continue
        if h is not None:
            normal_seen_hashes.add(h)
        merged.append({**tx, "role": "normal"})

    merged.sort(key=sort_key)

    # Dedup hashes when building attacker_tx_all -- attacker_transactions
    # can duplicate attacker_details' own hash even outside Label 2 (seen
    # in real Label 0 data: attacker_transactions[0] == attacker_details).
    # attacker_tx_all should only reflect GENUINELY DISTINCT attacker legs.
    seen_attacker_hashes = []
    for tx, r in role_txs:
        if r == "attacker" and tx["hash"] not in seen_attacker_hashes:
            seen_attacker_hashes.append(tx["hash"])

    roles_summary = {
        "attacker_tx": seen_attacker_hashes[0] if seen_attacker_hashes else None,
        "attacker_tx_all": seen_attacker_hashes if len(seen_attacker_hashes) > 1 else None,
        "victim_tx": next((tx["hash"] for tx, r in role_txs if r == "victim"), None),
        "profit_tx": next((tx["hash"] for tx, r in role_txs if r == "profit"), None),
        "oracle_tx": next((tx["hash"] for tx, r in role_txs if r == "oracle"), None),
    }

    # Schema guard: Label 1 must have profit_tx; non-1 must not.
    if label == 1 and not roles_summary["profit_tx"]:
        raise ProfitIngestError(
            f"Label 1 window built without profit_tx "
            f"(attackTx={entry.get('attackTx')!r})"
        )
    if label != 1 and roles_summary["profit_tx"]:
        raise ProfitIngestError(
            f"Label {label} window unexpectedly has profit_tx="
            f"{roles_summary['profit_tx']!r}"
        )

    block_numbers = [tx.get("blockNumber") for tx in merged if tx.get("blockNumber") is not None]

    window = {
        "window_id": f"w_entry{entry_index}",
        "label": label,
        "grouping_key": {
            "block_start": min(block_numbers) if block_numbers else None,
            "block_end": max(block_numbers) if block_numbers else None,
        },
        "roles": roles_summary,
        "transactions": merged,
    }

    diag = {
        "label": label,
        "num_role_txs": len(role_txs),
        "num_normals_input": len(normals),
        "num_normals_dropped_dup": dropped_normal_dup_count,
        "num_transactions_final": len(merged),
    }
    return window, diag


def build_all_windows(dataset):
    windows = []
    stats = {
        "total_entries": len(dataset),
        "entries_by_label": defaultdict(int),
        "avg_window_size_by_label": defaultdict(list),
        "total_normals_dropped_as_role_duplicates": 0,
        "entries_with_no_role_txs": 0,  # would indicate a real problem
        "entries_with_no_normals": 0,
        "window_size_distribution": defaultdict(int),
        "role_presence_by_label": defaultdict(lambda: defaultdict(int)),
    }

    for i, entry in enumerate(dataset):
        window, diag = build_window(entry, i)
        windows.append(window)

        label_str = str(diag["label"])
        stats["entries_by_label"][label_str] += 1
        stats["avg_window_size_by_label"][label_str].append(diag["num_transactions_final"])
        stats["total_normals_dropped_as_role_duplicates"] += diag["num_normals_dropped_dup"]
        stats["window_size_distribution"][diag["num_transactions_final"]] += 1

        if diag["num_role_txs"] == 0:
            stats["entries_with_no_role_txs"] += 1
        if diag["num_normals_input"] == 0:
            stats["entries_with_no_normals"] += 1

        for role_key in ("attacker_tx", "victim_tx", "profit_tx", "oracle_tx"):
            if window["roles"].get(role_key) is not None:
                stats["role_presence_by_label"][label_str][role_key] += 1

    stats["entries_by_label"] = dict(stats["entries_by_label"])
    stats["window_size_distribution"] = dict(sorted(stats["window_size_distribution"].items()))
    stats["role_presence_by_label"] = {
        k: dict(v) for k, v in stats["role_presence_by_label"].items()
    }

    avg_by_label = {}
    for label_str, sizes in stats["avg_window_size_by_label"].items():
        avg_by_label[label_str] = {
            "mean": round(sum(sizes) / len(sizes), 2) if sizes else 0,
            "min": min(sizes) if sizes else 0,
            "max": max(sizes) if sizes else 0,
            "count": len(sizes),
        }
    stats["avg_window_size_by_label"] = avg_by_label

    stats["built_at_utc"] = datetime.now(timezone.utc).isoformat()
    return windows, stats


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="Path to unified_dataset_all_8_labels.json")
    parser.add_argument("--output", required=True, help="Path to write entry_windows.json")
    parser.add_argument("--stats-output", required=True, help="Path to write entry_windows_stats.json")
    parser.add_argument(
        "--drop-label0-profit-anomalies",
        action="store_true",
        help=(
            "Drop Label-0 entries that carry non-empty profits_details "
            "(known schema contamination) before building windows. "
            "Without this flag those rows hard-fail via ProfitIngestError."
        ),
    )
    parser.add_argument(
        "--anomaly-audit-output",
        default=None,
        help="Optional path to write JSON audit of dropped Label-0 anomalies.",
    )
    parser.add_argument(
        "--compact-json",
        action="store_true",
        help="Write entry_windows.json without indentation (much smaller/faster).",
    )
    args = parser.parse_args()

    print(f"Loading dataset from {args.input} ...")
    with open(args.input, "r", encoding="utf-8") as f:
        dataset = json.load(f)
    print(f"  {len(dataset)} entries loaded")

    audit = []
    if args.drop_label0_profit_anomalies:
        dataset, audit = drop_label0_profit_anomalies(dataset)
        print(f"  Dropped {len(audit)} Label-0 profit anomalies; {len(dataset)} remain")
        if args.anomaly_audit_output:
            with open(args.anomaly_audit_output, "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "remediation": "drop",
                        "n_dropped": len(audit),
                        "dropped": audit,
                        "rationale": (
                            "All inspected anomalies are 3-leg sandwich-ordered "
                            "(attacker < victim < profit) with profit fields, "
                            "i.e. Insertion-shaped while labeled Displacement. "
                            "Not present in phase-4 trusted L0/L1 sets. Dropped "
                            "rather than silently stripping profit or relabeling "
                            "without re-validation."
                        ),
                    },
                    f,
                    indent=2,
                )
            print(f"  Wrote anomaly audit to {args.anomaly_audit_output}")

    print("Building chronologically-ordered, role-tagged windows...")
    windows, stats = build_all_windows(dataset)
    stats["label0_profit_anomalies_dropped"] = len(audit)

    print(f"\nWriting {len(windows)} windows to {args.output} ...")
    with open(args.output, "w", encoding="utf-8") as f:
        if args.compact_json:
            json.dump(windows, f, separators=(",", ":"))
        else:
            json.dump(windows, f, indent=2)

    print(f"Writing stats to {args.stats_output} ...")
    with open(args.stats_output, "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)

    print("\n--- SUMMARY ---")
    print(f"Total entries:                  {stats['total_entries']}")
    print(f"Entries by label:               {stats['entries_by_label']}")
    print(f"Entries with NO role txs found: {stats['entries_with_no_role_txs']}  (should be 0 -- investigate if not)")
    print(f"Entries with no normals at all: {stats['entries_with_no_normals']}")
    print(f"Normals dropped as role dups:    {stats['total_normals_dropped_as_role_duplicates']}")
    print(f"Avg window size by label:       {stats['avg_window_size_by_label']}")
    print(f"Role presence by label:         {stats['role_presence_by_label']}")
    l1_profit = stats["role_presence_by_label"].get("1", {}).get("profit_tx", 0)
    l1_n = stats["entries_by_label"].get("1", 0)
    print(f"Label 1 profit_tx presence:     {l1_profit}/{l1_n} (must equal)")


def _self_test():
    """Hard-fail and Label-1 ingest sanity checks."""
    # Label 1 happy path
    ok = {
        "label": 1,
        "attackTx": "0xa",
        "profitTx": "0xc",
        "attacker_details": {"hash": "0xa", "blockNumber": 1, "transactionIndex": 1},
        "victim_details": {"hash": "0xb", "blockNumber": 1, "transactionIndex": 2},
        "profits_details": [{"hash": "0xc", "blockNumber": 1, "transactionIndex": 3}],
        "normal_transactions": [],
    }
    w, _ = build_window(ok, 0)
    assert w["roles"]["profit_tx"] == "0xc"
    assert any(t["role"] == "profit" for t in w["transactions"])

    # Label 1 wrong length -> raise
    bad_len = dict(ok, profits_details=[{"hash": "0xc"}, {"hash": "0xd"}])
    try:
        build_window(bad_len, 1)
        raise AssertionError("expected ProfitIngestError for len!=1")
    except ProfitIngestError:
        pass

    # Label 0 with profit -> raise
    l0 = {
        "label": 0,
        "attackTx": "0xa",
        "profitTx": "0xc",
        "attacker_details": {"hash": "0xa", "blockNumber": 1, "transactionIndex": 1},
        "victim_details": {"hash": "0xb", "blockNumber": 1, "transactionIndex": 2},
        "profits_details": [{"hash": "0xc"}],
        "normal_transactions": [],
    }
    try:
        build_window(l0, 2)
        raise AssertionError("expected ProfitIngestError for L0 profit")
    except ProfitIngestError:
        pass

    # Drop remediation
    cleaned, audit = drop_label0_profit_anomalies([ok, l0])
    assert len(cleaned) == 1 and len(audit) == 1
    print("preprocess self-test PASSED")


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "--self-test":
        _self_test()
    else:
        main()
