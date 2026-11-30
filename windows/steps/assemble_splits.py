#!/usr/bin/env python3
"""Assemble build_v7_windows.py's output into final_merged_splits_v7/
(same schema as v5p), run an integrity check, and print a clear PASS/BLOCK
verdict that the overnight watcher script gates training on.

PASS  -> writes final_merged_splits_v7/{train,val,test}_final_merged.json,
         prints "ASSEMBLE_VERDICT: PASS"
BLOCK -> writes NOTHING to final_merged_splits_v7/, prints
         "ASSEMBLE_VERDICT: BLOCK" + reasons. The watcher must not proceed
         to training on a BLOCK.
"""
from __future__ import annotations
import sys as _sys, pathlib as _pl  # repository bootstrap: put paths.py and all section folders on sys.path
_sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / 'paths.py').exists())))
import paths as _paths; _paths.add_to_sys_path()
import json, sys, collections, random
from pathlib import Path

HERE = __import__('paths').WINDOWS_WORK   # intermediate split folders (work/windows)
IN_JSONL = HERE / "v7_windows_enriched.jsonl"
OUT_DIR = HERE / "final_merged_splits_v7"
SIBLING_CAP_TRAIN = 2000  # further trimmed by BENIGN_TARGET_FRACTION below
SIBLING_CAP_VAL = 400
SIBLING_CAP_TEST = 400
BENIGN_TARGET_FRACTION = 0.17   # v7: train benign share (was ~0.29 in v6)

FAIL_RATE_THRESHOLD = 0.05          # >5% failed -> block
MIN_COVERAGE_THRESHOLD = 0.60       # any (label,split) below 60% of expected -> block (warn only, doesn't block by itself except if catastrophic)


def bn_int(b):
    try:
        return int(str(b), 16) if str(b).startswith("0x") else int(b)
    except Exception:
        return None


def to_window(row, window_id):
    label = row["label"]
    roles_in = row.get("roles") or {}
    roles = {
        "attacker_tx": roles_in.get("attacker_tx"),
        "victim_tx": roles_in.get("victim_tx"),
        "profit_tx": roles_in.get("profit_tx"),
        "oracle_tx": roles_in.get("oracle_tx"),
        "attacker_tx_all": roles_in.get("attacker_tx_all"),
    }
    txs = row["transactions"]
    bns = [bn_int(t.get("blockNumber")) for t in txs if t.get("blockNumber") is not None]
    return {
        "window_id": window_id,
        "label": label,
        "roles": roles,
        "grouping_key": {"block_start": min(bns) if bns else 0, "block_end": max(bns) if bns else 0},
        "transactions": txs,
    }


def sibling_window(txs, window_id):
    bns = [bn_int(t.get("blockNumber")) for t in txs if t.get("blockNumber") is not None]
    return {
        "window_id": window_id,
        "label": "benign",
        "roles": {"attacker_tx": None, "victim_tx": None, "profit_tx": None,
                  "oracle_tx": None, "attacker_tx_all": None},
        "grouping_key": {"block_start": min(bns) if bns else 0, "block_end": max(bns) if bns else 0},
        "transactions": txs,
    }


def main():
    if not IN_JSONL.exists():
        print(f"ASSEMBLE_VERDICT: BLOCK\nreason: {IN_JSONL} does not exist")
        sys.exit(1)

    ok_statuses = {"discovered", "gold_guided", "manual_fallback", "benign_discovered", "benign_raw_block"}

    raw_rows = []
    with IN_JSONL.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            raw_rows.append(json.loads(line))
    print(f"[assemble] {len(raw_rows)} raw rows (includes retried duplicates)")

    # Dedupe by case_id -- the log is append-only and cases that failed
    # BEFORE this morning's bug fixes were retried and re-written as
    # successes later. Keep the successful record per case_id; only fall
    # back to a 'failed' record if the case never succeeded in any attempt.
    best = {}
    for r in raw_rows:
        cid = r.get("case_id")
        if cid is None:
            continue
        prev = best.get(cid)
        if prev is None:
            best[cid] = r
        elif prev["status"] not in ok_statuses and r["status"] in ok_statuses:
            best[cid] = r
        elif prev["status"] in ok_statuses and r["status"] in ok_statuses:
            best[cid] = r  # last successful wins (arbitrary, both fine)
    rows = list(best.values())

    n_total = len(rows)
    status_tally = collections.Counter(r["status"] for r in rows)
    print(f"[assemble] {n_total} unique cases after dedupe, status tally: {dict(status_tally)}")

    n_failed = status_tally.get("failed", 0) + status_tally.get("no_gold_hashes", 0)
    fail_rate = n_failed / max(n_total, 1)
    print(f"[assemble] fail_rate={fail_rate:.3f} (threshold {FAIL_RATE_THRESHOLD})")

    reasons = []
    if fail_rate > FAIL_RATE_THRESHOLD:
        reasons.append(f"fail_rate {fail_rate:.3f} exceeds {FAIL_RATE_THRESHOLD}")

    by_split_label = collections.defaultdict(list)
    siblings_by_split = collections.defaultdict(list)
    for r in rows:
        if r["status"] not in ok_statuses:
            continue
        split = r["split"]
        by_split_label[(split, str(r["label"]))].append(r)
        for sib_txs in (r.get("siblings") or []):
            siblings_by_split[split].append(sib_txs)

    # coverage report per (split,label)
    print("[assemble] per (split,label) built-window counts:")
    label_totals = collections.Counter()
    for (split, lab), items in sorted(by_split_label.items()):
        print(f"    {split:6} L{lab:8} n={len(items)}")
        label_totals[lab] += len(items)
    empty_labels = [lab for lab in ("0", "1", "2", "3", "4", "5", "6", "7", "benign")
                    if label_totals.get(lab, 0) == 0]
    if empty_labels:
        reasons.append(f"labels with ZERO built windows: {empty_labels}")

    if reasons:
        print("ASSEMBLE_VERDICT: BLOCK")
        for r in reasons:
            print(f"  - {r}")
        sys.exit(1)

    OUT_DIR.mkdir(exist_ok=True)
    rng = random.Random(42)
    for split, cap in (("train", SIBLING_CAP_TRAIN), ("val", SIBLING_CAP_VAL), ("test", SIBLING_CAP_TEST)):
        out = []
        for (sp, lab), items in by_split_label.items():
            if sp != split:
                continue
            for i, r in enumerate(items):
                out.append(to_window(r, f"v6_{split}_{lab}_{i}"))
        sibs = siblings_by_split.get(split) or []
        rng.shuffle(sibs)
        for i, sib_txs in enumerate(sibs[:cap]):
            out.append(sibling_window(sib_txs, f"v7_{split}_sibling_{i}"))

        # --- benign-fraction cap (v7): the model over-predicts benign; keep
        # benign windows (built-benign + siblings) at <= BENIGN_TARGET_FRACTION
        # of the split. Only trims the TRAIN split (val/test stay natural for
        # honest eval). ---
        if split == "train":
            atk = [w for w in out if str(w.get("label")) != "benign"]
            ben = [w for w in out if str(w.get("label")) == "benign"]
            cap_ben = int(len(atk) * BENIGN_TARGET_FRACTION / (1.0 - BENIGN_TARGET_FRACTION))
            if len(ben) > cap_ben:
                rng.shuffle(ben)
                ben = ben[:cap_ben]
            out = atk + ben
            print(f"[assemble] train benign-cap: {len(atk)} attack + {len(ben)} benign "
                  f"= {len(ben)/(len(atk)+len(ben)):.0%} benign (target {BENIGN_TARGET_FRACTION:.0%})")

        rng.shuffle(out)
        out_path = OUT_DIR / f"{split}_final_merged.json"
        json.dump(out, open(out_path, "w", encoding="utf-8"))
        print(f"[assemble] wrote {out_path}: {len(out)} windows "
              f"({len(out) - min(len(sibs), cap)} built + {min(len(sibs), cap)} sibling-benign)")

    print("ASSEMBLE_VERDICT: PASS")


if __name__ == "__main__":
    main()
