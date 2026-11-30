"""Rebalance L7's train/val/test share (2026-09-22 consistency-check fix).

Found: L7 is 8.91% of train but only 7.51%/7.41% of val/test (every other
label is within 0.5pp across splits). Traced back through v7/v10/v11/v12 --
present unchanged since before this session, not something the recent
role-fix/discovery-match work introduced.

Fix: move whole windows (never split a window) between splits so all three
land on the same global L7 ratio, while keeping each split's TOTAL size
exactly fixed (swap L7-for-non-L7 both ways). Leakage safety: grouping_key
(block_start/block_end) already crosses splits for 290/14134 keys in the
current data (pre-existing, not this script's concern) -- but this script
only ever MOVES a window whose grouping_key is a GLOBAL SINGLETON (appears
in exactly one window in the entire dataset), so it cannot possibly create
a new cross-split leak or break up an existing cluster.

In:  final_merged_splits_v12_roles_fixed/{train,val,test}_final_merged.json
Out: final_merged_splits_v13_l7_rebalanced/{train,val,test}_final_merged.json
"""
from __future__ import annotations
import sys as _sys, pathlib as _pl  # repository bootstrap: put paths.py and all section folders on sys.path
_sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / 'paths.py').exists())))
import paths as _paths; _paths.add_to_sys_path()
import json, random
from pathlib import Path
from collections import Counter, defaultdict

HERE = __import__('paths').WINDOWS_WORK   # intermediate split folders (work/windows)
SRC = HERE / "final_merged_splits_v12_roles_fixed"
OUT = HERE / "final_merged_splits_v13_l7_rebalanced"
SEED = 17


def gk(w):
    g = w.get("grouping_key") or {}
    if isinstance(g, dict):
        return (g.get("block_start"), g.get("block_end"))
    return g


def main():
    random.seed(SEED)
    rows = {}
    for split in ("train", "val", "test"):
        rows[split] = json.load(open(SRC / f"{split}_final_merged.json", encoding="utf-8"))

    n0 = {s: len(rows[s]) for s in rows}
    l7_0 = {s: sum(1 for w in rows[s] if str(w.get("label")) == "7") for s in rows}
    total_l7 = sum(l7_0.values())
    total_n = sum(n0.values())
    print("before:", {s: (n0[s], l7_0[s], f"{l7_0[s]/n0[s]:.2%}") for s in rows})

    # ---- global singleton grouping_keys (safe to move without touching any cluster) ----
    key_count = Counter()
    for s in rows:
        for w in rows[s]:
            key_count[gk(w)] += 1
    is_singleton = lambda w: key_count[gk(w)] == 1

    # ---- target L7 counts (largest-remainder method, exact global ratio) ----
    r = total_l7 / total_n
    raw = {s: r * n0[s] for s in rows}
    floor = {s: int(raw[s]) for s in rows}
    remainder = total_l7 - sum(floor.values())
    order = sorted(rows, key=lambda s: -(raw[s] - floor[s]))
    target_l7 = dict(floor)
    for s in order[:remainder]:
        target_l7[s] += 1
    print("target L7:", {s: (target_l7[s], f"{target_l7[s]/n0[s]:.2%}") for s in rows})

    delta = {s: target_l7[s] - l7_0[s] for s in rows}  # + means needs MORE L7 (receiver), - means donor
    print("delta:", delta)
    assert sum(delta.values()) == 0

    donors = [s for s in rows if delta[s] < 0]
    receivers = [s for s in rows if delta[s] > 0]
    assert len(donors) == 1, f"expected exactly one donor split, got {donors}"
    donor = donors[0]

    # ---- pick singleton L7 rows from the donor split, one pool per receiver ----
    donor_l7_singleton = [w for w in rows[donor] if str(w.get("label")) == "7" and is_singleton(w)]
    random.shuffle(donor_l7_singleton)
    need_total = sum(delta[s] for s in receivers)
    assert len(donor_l7_singleton) >= need_total, (
        f"not enough singleton L7 windows in {donor} ({len(donor_l7_singleton)} < {need_total})"
    )

    moves_out_of_donor = []  # (window, dest_split)
    idx = 0
    for s in receivers:
        for _ in range(delta[s]):
            moves_out_of_donor.append((donor_l7_singleton[idx], s))
            idx += 1
    moved_l7_ids = {id(w) for w, _ in moves_out_of_donor}

    # ---- pick singleton non-L7 rows from each receiver to send back to the donor,
    # stratified by that receiver's own non-L7 label mix so no OTHER label's
    # split ratio drifts. ----
    moves_into_donor = []  # (window, )
    for s in receivers:
        need = delta[s]
        pool = [w for w in rows[s] if str(w.get("label")) != "7" and is_singleton(w)]
        by_label = defaultdict(list)
        for w in pool:
            by_label[str(w.get("label"))].append(w)
        for lst in by_label.values():
            random.shuffle(lst)
        # proportional allocation across labels present in this split's non-L7 pool
        label_totals = Counter(str(w.get("label")) for w in rows[s] if str(w.get("label")) != "7")
        total_non_l7 = sum(label_totals.values())
        alloc = {}
        used = 0
        labels_sorted = sorted(label_totals, key=lambda l: -label_totals[l])
        for lbl in labels_sorted:
            a = round(need * label_totals[lbl] / total_non_l7)
            a = min(a, len(by_label[lbl]))
            alloc[lbl] = a
            used += a
        # fix rounding drift
        diff = need - used
        li = 0
        while diff != 0 and labels_sorted:
            lbl = labels_sorted[li % len(labels_sorted)]
            if diff > 0 and alloc[lbl] < len(by_label[lbl]):
                alloc[lbl] += 1
                diff -= 1
            elif diff < 0 and alloc[lbl] > 0:
                alloc[lbl] -= 1
                diff += 1
            li += 1
            if li > 10000:
                break
        chosen = []
        for lbl, a in alloc.items():
            chosen.extend(by_label[lbl][:a])
        assert len(chosen) == need, f"{s}: picked {len(chosen)} non-L7 rows, needed {need}"
        for w in chosen:
            moves_into_donor.append((w, s))

    moved_nonl7_ids = {id(w) for w, _ in moves_into_donor}

    # ---- apply: build new split lists ----
    new_rows = {s: [] for s in rows}
    # donor: drop moved-out L7 rows, add moved-in non-L7 rows
    for w in rows[donor]:
        if id(w) not in moved_l7_ids:
            new_rows[donor].append(w)
    for w, _src in moves_into_donor:
        new_rows[donor].append(w)
    # receivers: drop their moved-out non-L7 rows, add their assigned L7 rows
    moved_out_by_receiver = defaultdict(set)
    for w, src in moves_into_donor:
        moved_out_by_receiver[src].add(id(w))
    for s in receivers:
        for w in rows[s]:
            if id(w) not in moved_out_by_receiver[s]:
                new_rows[s].append(w)
        for w, dest in moves_out_of_donor:
            if dest == s:
                new_rows[s].append(w)

    # ---- safety assertions ----
    n1 = {s: len(new_rows[s]) for s in rows}
    assert n1 == n0, f"split sizes changed: {n0} -> {n1}"
    all_ids_before = set()
    for s in rows:
        for w in rows[s]:
            all_ids_before.add(w.get("window_id"))
    all_ids_after = set()
    for s in rows:
        for w in new_rows[s]:
            all_ids_after.add(w.get("window_id"))
    assert all_ids_before == all_ids_after, "window_id set changed -- windows lost or duplicated"
    total_wids = sum(len(new_rows[s]) for s in rows)
    assert total_wids == len(all_ids_after), "duplicate window_id introduced (window in 2 splits)"
    l7_1 = {s: sum(1 for w in new_rows[s] if str(w.get("label")) == "7") for s in rows}
    print("after:", {s: (n1[s], l7_1[s], f"{l7_1[s]/n1[s]:.2%}") for s in rows})
    assert sum(l7_1.values()) == total_l7

    OUT.mkdir(exist_ok=True)
    for s in rows:
        json.dump(new_rows[s], open(OUT / f"{s}_final_merged.json", "w", encoding="utf-8"))
    print(f"[rebalance] wrote {OUT}")

    # ---- full distribution report, all labels ----
    label_order = ["0", "1", "2", "3", "4", "5", "6", "7", "benign"]
    print()
    print("label".ljust(8), "train%".rjust(8), "val%".rjust(8), "test%".rjust(8), "maxdev".rjust(8))
    for lbl in label_order:
        pcts = {}
        for s in rows:
            c = sum(1 for w in new_rows[s] if str(w.get("label")) == lbl)
            pcts[s] = c / n1[s] * 100
        dev = max(abs(pcts["val"] - pcts["train"]), abs(pcts["test"] - pcts["train"]))
        print(lbl.ljust(8), f"{pcts['train']:7.2f}%", f"{pcts['val']:7.2f}%", f"{pcts['test']:7.2f}%", f"{dev:6.2f}pp")


if __name__ == "__main__":
    main()
