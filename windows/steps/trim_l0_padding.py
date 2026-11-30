"""Trim out-of-range padding from L0 windows only (2026-09-22, per-user
request): keep every ROLE transaction (attacker_tx/victim_tx/profit_tx/
oracle_tx) untouched, drop any NORMAL (padding) transaction whose
blockNumber falls outside [core_lo - MARGIN, core_hi + MARGIN], where
core_lo/core_hi is the role transactions' own block range. Does NOT
rebuild windows from RPC -- purely removes existing entries from the
already-packed transaction list, so it's a subtractive, safe edit: the
role transactions and their relationships are never touched.

MARGIN=3 matches the ladder's first (and most common) tier
[3, 6, 10, 15] and what the user confirmed they already know about the
attacker/victim pair's own spacing.

Only label "0" is touched -- every other label already showed 0% windows
straying past 6 blocks (check_normal_tx_spread.py), so there's nothing to
trim there.

In:  final_merged_splits_v15_size_rebalanced/{train,val,test}_final_merged.json
Out: final_merged_splits_v16_l0_trimmed/{train,val,test}_final_merged.json
"""
from __future__ import annotations
import sys as _sys, pathlib as _pl  # repository bootstrap: put paths.py and all section folders on sys.path
_sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / 'paths.py').exists())))
import paths as _paths; _paths.add_to_sys_path()
import json
from pathlib import Path
from collections import Counter

HERE = __import__('paths').WINDOWS_WORK   # intermediate split folders (work/windows)
SRC = HERE / "final_merged_splits_v15_size_rebalanced"
OUT = HERE / "final_merged_splits_v16_l0_trimmed"
MARGIN = 3
ROLE_KEYS = ("attacker_tx", "victim_tx", "profit_tx", "oracle_tx")
MIN_TX_AFTER_TRIM = 2  # sanity floor; report if anything drops below this


def bn_int(b):
    try:
        return int(str(b), 16) if str(b).startswith("0x") else int(b)
    except Exception:
        return None


def trim_window(w):
    roles = w.get("roles") or {}
    role_hashes = {(roles.get(k) or "").lower() for k in ROLE_KEYS if roles.get(k)}
    txs = w.get("transactions") or []
    role_bns = [bn_int(t.get("blockNumber")) for t in txs
                if (t.get("hash") or "").lower() in role_hashes and bn_int(t.get("blockNumber")) is not None]
    if not role_bns:
        return w, 0  # no role tx found, nothing to anchor a trim on -- leave untouched
    core_lo, core_hi = min(role_bns), max(role_bns)
    lo, hi = core_lo - MARGIN, core_hi + MARGIN
    kept, dropped = [], 0
    for t in txs:
        h = (t.get("hash") or "").lower()
        bn = bn_int(t.get("blockNumber"))
        if h in role_hashes or bn is None or lo <= bn <= hi:
            kept.append(t)
        else:
            dropped += 1
    if dropped == 0:
        return w, 0
    new_w = dict(w)
    new_w["transactions"] = kept
    new_bns = [bn_int(t.get("blockNumber")) for t in kept if bn_int(t.get("blockNumber")) is not None]
    gk = dict(w.get("grouping_key") or {})
    if new_bns:
        gk["block_start"], gk["block_end"] = min(new_bns), max(new_bns)
    new_w["grouping_key"] = gk
    return new_w, dropped


def main():
    rows = {}
    for split in ("train", "val", "test"):
        rows[split] = json.load(open(SRC / f"{split}_final_merged.json", encoding="utf-8"))

    total_dropped_tx = 0
    windows_touched = 0
    size_after = Counter()
    below_floor = []
    new_rows = {}
    for split in rows:
        out_rows = []
        for w in rows[split]:
            if str(w.get("label")) != "0":
                out_rows.append(w)
                continue
            new_w, dropped = trim_window(w)
            if dropped:
                windows_touched += 1
                total_dropped_tx += dropped
                n_after = len(new_w["transactions"])
                size_after[n_after] += 1
                if n_after < MIN_TX_AFTER_TRIM:
                    below_floor.append((new_w.get("window_id"), n_after))
            out_rows.append(new_w)
        new_rows[split] = out_rows

    print(f"L0 windows touched: {windows_touched}")
    print(f"total normal tx dropped: {total_dropped_tx}")
    print(f"resulting window-size distribution (touched windows only): {dict(sorted(size_after.items()))}")
    if below_floor:
        print(f"WARNING: {len(below_floor)} windows dropped below {MIN_TX_AFTER_TRIM} tx: {below_floor[:10]}")
    else:
        print(f"no window dropped below the {MIN_TX_AFTER_TRIM}-tx floor")

    # ---- safety assertions ----
    for split in rows:
        n0, n1 = len(rows[split]), len(new_rows[split])
        assert n0 == n1, f"{split}: row count changed {n0} -> {n1}"
        ids0 = {w.get("window_id") for w in rows[split]}
        ids1 = {w.get("window_id") for w in new_rows[split]}
        assert ids0 == ids1, f"{split}: window_id set changed"
        # every role tx must still be present in every L0 window
        for w0, w1 in zip(
            sorted(rows[split], key=lambda w: w.get("window_id")),
            sorted(new_rows[split], key=lambda w: w.get("window_id")),
        ):
            if str(w0.get("label")) != "0":
                assert w0 == w1, f"{split}: non-L0 window {w0.get('window_id')} was modified"
                continue
            roles = w1.get("roles") or {}
            role_hashes = {(roles.get(k) or "").lower() for k in ROLE_KEYS if roles.get(k)}
            kept_hashes = {(t.get("hash") or "").lower() for t in (w1.get("transactions") or [])}
            assert role_hashes <= kept_hashes, f"{split}: role tx missing after trim in {w1.get('window_id')}"
        # other labels' counts unchanged
        c0 = Counter(str(w.get("label")) for w in rows[split])
        c1 = Counter(str(w.get("label")) for w in new_rows[split])
        assert c0 == c1, f"{split}: label counts changed {c0} -> {c1}"

    OUT.mkdir(exist_ok=True)
    for split in new_rows:
        json.dump(new_rows[split], open(OUT / f"{split}_final_merged.json", "w", encoding="utf-8"))
    print(f"[trim] wrote {OUT}")


if __name__ == "__main__":
    main()
