"""Cap L2 window size at LIVE_PACK_MAX_TX=20 (build_v6_windows.py's own
packer ceiling) -- the flood fix (rebuild_l2_flood_cases.py) correctly forces
every real attacker_tx_all leg into the window via _pack_with_forced_legs,
which intentionally EXCEEDS max_tx when the flood itself is bigger than 20
(that's the function's whole point: never drop a required leg). Live
inference has no gold legs to force, so it can never produce a window bigger
than 20 -- training on a 32-tx window when live tops out at 20 is a real
train/live shape mismatch for exactly the densest floods. Found only 2 L2
windows affected (32 tx, 28 tx; every other L2 window was already <=20).

Policy: sort transactions chronologically (blockNumber, transactionIndex),
keep the first 20, but GUARANTEE the canonical roles.attacker_tx survives
(swap it in for the last kept transaction if the slice would have dropped
it) -- so the window stays coherent (roles.attacker_tx always points at a
transaction that's actually present). Then:
  - roles.attacker_tx_all trimmed to only the hashes still present (so it
    keeps meaning "the flood as shown in this window", not a stale
    ground-truth list referencing hashes no longer in `transactions` --
    that mismatch is exactly what the flood-loss bug looked like before it
    was fixed, so this keeps the same invariant intact under the new cap).
  - tx roles re-tagged (same logic as materialize_attacker_cluster_roles.py).
  - grouping_key recomputed from the surviving transactions (expected
    unchanged -- every L2 flood is single-block).

In:  final_merged_splits_v21_l2_flood_fixed/
Out: final_merged_splits_v22_l2_capped/
"""
import sys as _sys, pathlib as _pl  # repository bootstrap: put paths.py and all section folders on sys.path
_sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / 'paths.py').exists())))
import paths as _paths; _paths.add_to_sys_path()
import json
import collections
from pathlib import Path

HERE = __import__('paths').WINDOWS_WORK   # intermediate split folders (work/windows)
SRC = HERE / "final_merged_splits_v21_l2_flood_fixed"
OUT = HERE / "final_merged_splits_v22_l2_capped"
SPLITS = ("train", "val", "test")
MAX_TX = 20
ROLE_FIELD_TO_TAG = {"attacker_tx": "attacker", "victim_tx": "victim", "profit_tx": "profit", "oracle_tx": "oracle"}


def norm(h):
    return (h or "").lower()


def retag_roles(w):
    roles = w.get("roles") or {}
    tag_by_hash = {}
    for field, tag in ROLE_FIELD_TO_TAG.items():
        h = norm(roles.get(field))
        if h:
            tag_by_hash[h] = tag
    for h in (roles.get("attacker_tx_all") or []):
        if isinstance(h, str):
            h = norm(h)
            if h and h not in tag_by_hash:
                tag_by_hash[h] = "attacker"
    for t in w["transactions"]:
        t["role"] = tag_by_hash.get(norm(t.get("hash")), "normal")


def cap_window(w):
    txs = w["transactions"]
    if len(txs) <= MAX_TX:
        return False
    roles = w.get("roles") or {}
    canonical = norm(roles.get("attacker_tx"))

    ordered = sorted(txs, key=lambda t: ((t.get("blockNumber") or 0), (t.get("transactionIndex") or 0)))
    kept = ordered[:MAX_TX]
    kept_hashes = {norm(t.get("hash")) for t in kept}
    if canonical and canonical not in kept_hashes:
        # swap the canonical attacker_tx in for the last kept item
        replacement = next(t for t in ordered if norm(t.get("hash")) == canonical)
        kept[-1] = replacement

    kept.sort(key=lambda t: ((t.get("blockNumber") or 0), (t.get("transactionIndex") or 0)))
    w["transactions"] = kept

    present = {norm(t.get("hash")) for t in kept}
    old_all = roles.get("attacker_tx_all") or []
    new_all = [h for h in old_all if norm(h) in present]
    roles["attacker_tx_all"] = new_all
    w["roles"] = roles

    retag_roles(w)
    bns = [t.get("blockNumber") for t in kept if t.get("blockNumber") is not None]
    if bns:
        w["grouping_key"] = {"block_start": min(bns), "block_end": max(bns)}
    return True


def main():
    rows = {s: json.load(open(SRC / f"{s}_final_merged.json", encoding="utf-8")) for s in SPLITS}
    n0 = {s: len(rows[s]) for s in SPLITS}
    label_counts0 = {s: collections.Counter(str(w.get("label")) for w in rows[s]) for s in SPLITS}
    ids_before = {w["window_id"] for s in SPLITS for w in rows[s]}

    capped = []
    for s in SPLITS:
        for w in rows[s]:
            if str(w.get("label")) != "2":
                continue
            before_n = len(w["transactions"])
            if cap_window(w):
                capped.append((w["window_id"], s, before_n, len(w["transactions"]),
                                len(w["roles"].get("attacker_tx_all") or [])))

    print(f"[cap] capped {len(capped)} L2 windows to <= {MAX_TX} tx:")
    for wid, s, before_n, after_n, flood_n in capped:
        print(f"    {wid} ({s}): {before_n} -> {after_n} tx, attacker_tx_all now {flood_n} hashes")

    # ---- safety assertions ----
    n1 = {s: len(rows[s]) for s in SPLITS}
    assert n1 == n0, f"split sizes changed: {n0} -> {n1}"
    lc1 = {s: collections.Counter(str(w.get("label")) for w in rows[s]) for s in SPLITS}
    assert lc1 == label_counts0, f"label counts changed: {label_counts0} -> {lc1}"
    ids_after = {w["window_id"] for s in SPLITS for w in rows[s]}
    assert ids_before == ids_after, "window_id set changed"
    for s in SPLITS:
        for w in rows[s]:
            if str(w.get("label")) == "2":
                assert len(w["transactions"]) <= MAX_TX, f"{w['window_id']} still over cap"
                canonical = norm((w.get("roles") or {}).get("attacker_tx"))
                present = {norm(t.get("hash")) for t in w["transactions"]}
                assert canonical in present, f"{w['window_id']} lost its canonical attacker_tx"

    OUT.mkdir(exist_ok=True)
    for s in SPLITS:
        json.dump(rows[s], open(OUT / f"{s}_final_merged.json", "w", encoding="utf-8"))
    print(f"\n[cap] wrote {OUT}")


if __name__ == "__main__":
    main()
