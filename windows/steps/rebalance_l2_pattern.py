"""Rebalance L2's attacker_tx gas-signature sub-pattern across train/val/test
(2026-09-22 consistency-check fix, follow-up to rebalance_l7_splits.py).

Found: L2's attacker_tx is an out-of-gas revert (gasUsed == gas exactly) in
97.5% of TRAIN windows but 0% of TEST and only 18.6% of VAL -- almost the
exact opposite sub-population. Traced back to final_merged_splits_v7 (predates
this session). This is a strong candidate for why the model learned
"L2 = failure": it saw almost nothing else. The correct signature (per the
user's own correction this session) is high_gas_efficiency, not failure.

Fix: same method as rebalance_l7_splits.py -- move only windows, never split
one, only ever move a window whose grouping_key is a GLOBAL SINGLETON (exists
in exactly one window in the whole dataset), and keep every split's total
size AND its total L2 count exactly fixed by swapping "exact" L2 windows for
"nonexact" L2 windows 1-for-1 between train and each of val/test. No other
label is touched.

In:  final_merged_splits_v13_l7_rebalanced/{train,val,test}_final_merged.json
Out: final_merged_splits_v14_l2_pattern_rebalanced/{train,val,test}_final_merged.json
"""
from __future__ import annotations
import sys as _sys, pathlib as _pl  # repository bootstrap: put paths.py and all section folders on sys.path
_sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / 'paths.py').exists())))
import paths as _paths; _paths.add_to_sys_path()
import json, random
from pathlib import Path
from collections import Counter, defaultdict

HERE = __import__('paths').WINDOWS_WORK   # intermediate split folders (work/windows)
SRC = HERE / "final_merged_splits_v13_l7_rebalanced"
OUT = HERE / "final_merged_splits_v14_l2_pattern_rebalanced"
SEED = 17
LABEL = "2"


def num(x):
    try:
        return int(x, 16) if isinstance(x, str) and x.startswith("0x") else int(x or 0)
    except Exception:
        return 0


def gk(w):
    g = w.get("grouping_key") or {}
    if isinstance(g, dict):
        return (g.get("block_start"), g.get("block_end"))
    return g


def pattern(w):
    """'exact' = attacker_tx gasUsed==gas (out-of-gas revert, the over-represented
    TRAIN pattern), 'nonexact' = anything else (the correct high-efficiency-success
    signature, over-represented in VAL/TEST). Unpacked/missing attacker_tx counts
    as 'nonexact' (never seen as the problem pattern)."""
    roles = w.get("roles") or {}
    by_h = {(t.get("hash") or "").lower(): t for t in (w.get("transactions") or [])}
    a = by_h.get((roles.get("attacker_tx") or "").lower())
    if not a:
        return "nonexact"
    gu, gl = num(a.get("gasUsed")), num(a.get("gas"))
    return "exact" if (gu and gl and gu == gl) else "nonexact"


def main():
    random.seed(SEED)
    rows = {}
    for split in ("train", "val", "test"):
        rows[split] = json.load(open(SRC / f"{split}_final_merged.json", encoding="utf-8"))

    key_count = Counter()
    for s in rows:
        for w in rows[s]:
            key_count[gk(w)] += 1
    is_singleton = lambda w: key_count[gk(w)] == 1

    l2 = {s: [w for w in rows[s] if str(w.get("label")) == LABEL] for s in rows}
    n_l2 = {s: len(l2[s]) for s in rows}
    before = {s: Counter(pattern(w) for w in l2[s]) for s in rows}
    print("before:", {s: (n_l2[s], dict(before[s])) for s in rows})

    total_l2 = sum(n_l2.values())
    total_exact = sum(before[s]["exact"] for s in rows)
    r = total_exact / total_l2
    raw = {s: r * n_l2[s] for s in rows}
    floor = {s: int(raw[s]) for s in rows}
    remainder = total_exact - sum(floor.values())
    order = sorted(rows, key=lambda s: -(raw[s] - floor[s]))
    target_exact = dict(floor)
    for s in order[:remainder]:
        target_exact[s] += 1
    print("target exact:", {s: (target_exact[s], f"{target_exact[s]/n_l2[s]:.1%}") for s in rows})

    delta = {s: target_exact[s] - before[s]["exact"] for s in rows}
    print("delta (need MORE exact if +):", delta)
    assert sum(delta.values()) == 0

    donors = [s for s in rows if delta[s] < 0]
    receivers = [s for s in rows if delta[s] > 0]
    assert len(donors) == 1, f"expected one donor, got {donors}"
    donor = donors[0]

    donor_exact_singleton = [w for w in l2[donor] if pattern(w) == "exact" and is_singleton(w)]
    random.shuffle(donor_exact_singleton)
    need_total = sum(delta[s] for s in receivers)
    assert len(donor_exact_singleton) >= need_total, (
        f"not enough singleton 'exact' L2 windows in {donor} "
        f"({len(donor_exact_singleton)} < {need_total})"
    )

    moves_out_of_donor = []  # (window, dest_split) -- 'exact' windows leaving donor
    idx = 0
    for s in receivers:
        for _ in range(delta[s]):
            moves_out_of_donor.append((donor_exact_singleton[idx], s))
            idx += 1
    moved_exact_ids = {id(w) for w, _ in moves_out_of_donor}

    moves_into_donor = []  # (window, src_split) -- 'nonexact' windows leaving each receiver
    for s in receivers:
        need = delta[s]
        pool = [w for w in l2[s] if pattern(w) == "nonexact" and is_singleton(w)]
        random.shuffle(pool)
        assert len(pool) >= need, f"{s}: not enough singleton 'nonexact' L2 windows ({len(pool)} < {need})"
        chosen = pool[:need]
        for w in chosen:
            moves_into_donor.append((w, s))

    moved_out_by_receiver = defaultdict(set)
    for w, src in moves_into_donor:
        moved_out_by_receiver[src].add(id(w))

    # ---- apply, at the FULL-ROW level (not just the l2[] subsets) ----
    new_rows = {s: [] for s in rows}
    for w in rows[donor]:
        if id(w) not in moved_exact_ids:
            new_rows[donor].append(w)
    for w, _src in moves_into_donor:
        new_rows[donor].append(w)
    for s in receivers:
        for w in rows[s]:
            if id(w) not in moved_out_by_receiver[s]:
                new_rows[s].append(w)
        for w, dest in moves_out_of_donor:
            if dest == s:
                new_rows[s].append(w)

    # ---- safety assertions ----
    n0 = {s: len(rows[s]) for s in rows}
    n1 = {s: len(new_rows[s]) for s in rows}
    assert n1 == n0, f"split sizes changed: {n0} -> {n1}"
    ids_before = {w.get("window_id") for s in rows for w in rows[s]}
    ids_after = {w.get("window_id") for s in rows for w in new_rows[s]}
    assert ids_before == ids_after, "window_id set changed"
    assert sum(len(new_rows[s]) for s in rows) == len(ids_after), "duplicate window_id introduced"

    l2_after = {s: [w for w in new_rows[s] if str(w.get("label")) == LABEL] for s in rows}
    n_l2_after = {s: len(l2_after[s]) for s in rows}
    assert n_l2_after == n_l2, f"L2 counts per split changed: {n_l2} -> {n_l2_after}"
    after = {s: Counter(pattern(w) for w in l2_after[s]) for s in rows}
    print("after:", {s: (n_l2_after[s], dict(after[s]), f"{after[s]['exact']/n_l2_after[s]:.1%} exact") for s in rows})
    assert sum(after[s]["exact"] for s in rows) == total_exact

    # ---- every other label's per-split count must be untouched ----
    for s in rows:
        c0 = Counter(str(w.get("label")) for w in rows[s])
        c1 = Counter(str(w.get("label")) for w in new_rows[s])
        assert c0 == c1, f"{s}: label counts changed {c0} -> {c1}"

    OUT.mkdir(exist_ok=True)
    for s in rows:
        json.dump(new_rows[s], open(OUT / f"{s}_final_merged.json", "w", encoding="utf-8"))
    print(f"[rebalance] wrote {OUT}")


if __name__ == "__main__":
    main()
