"""Trim benign to 2500 and L4 to 2000 (2026-09-22, per-user request), then
re-split ONLY those two labels' kept windows proportionally across
train/val/test (same ~70.3/14.9/14.8% ratio as every other label). Every
other label's windows and split assignment are left exactly as they are.

Benign removal priority (least valuable first, protecting the hard-won
work):
  tier A (remove first): structurally empty -- no near-miss signal at all
  tier B (remove next):  ONLY the generic/broad auction-rebid-pair shape,
                          and NOT one of the 750 newly-mined real hard
                          negatives (those are protected regardless of
                          which structural shape they happen to match)
  tier C (protected, never removed unless the target is unreachable
          without it): the 750 mined hard negatives (window_id starts
          with "benign_l6_liq_"/"benign_l34_mint_"/"benign_l5_auction_"),
          plus any window hitting a SPECIFIC near-miss shape (liquidation
          selector, mint selector, gas-efficiency cluster, sandwich
          bracket, atomic-bundle -- the rare, valuable categories)

L4 removal: no value hierarchy applies (all are confirmed real attack
windows) -- seeded random selection.

In:  final_merged_splits_v18_with_hardnegs/{train,val,test}_final_merged.json
Out: final_merged_splits_v19_trimmed/{train,val,test}_final_merged.json
"""
from __future__ import annotations
import sys as _sys, pathlib as _pl  # repository bootstrap: put paths.py and all section folders on sys.path
_sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / 'paths.py').exists())))
import paths as _paths; _paths.add_to_sys_path()
import json, random
from pathlib import Path
from collections import Counter

HERE = __import__('paths').WINDOWS_WORK   # intermediate split folders (work/windows)
SRC = HERE / "final_merged_splits_v18_with_hardnegs"
OUT = HERE / "final_merged_splits_v19_trimmed"
SEED = 17
BENIGN_TARGET = 2500
L4_TARGET = 2000

import router as cr


def is_mined(w):
    return str(w.get("window_id") or "").startswith("benign_")


def benign_tier(w):
    txs = [t for t in (w.get("transactions") or []) if isinstance(t, dict)]
    if is_mined(w):
        return "C"
    specific = (
        any(cr._selector(t) in cr.LIQUIDATION_SELECTORS for t in txs)
        or any(cr._selector(t) in cr.MINT_SELECTOR_HINTS for t in txs)
        or cr._gas_efficiency_cluster(txs) >= 2
        or cr._sandwich_bracket(txs)
        or cr._atomic_bundle_tx(txs)
    )
    if specific:
        return "C"
    if cr._auction_rebid_pair(txs):
        return "B"
    return "A"


def main():
    rng = random.Random(SEED)
    rows = {}
    for split in ("train", "val", "test"):
        rows[split] = json.load(open(SRC / f"{split}_final_merged.json", encoding="utf-8"))
    n0 = {s: len(rows[s]) for s in rows}
    total0 = sum(n0.values())
    ratio = {s: n0[s] / total0 for s in rows}
    print("split ratios:", {s: f"{ratio[s]:.1%}" for s in rows})

    # ---- pool benign and L4 across all splits; keep everything else untouched ----
    all_benign, all_l4, kept_other = [], [], {s: [] for s in rows}
    for s in rows:
        for w in rows[s]:
            lbl = str(w.get("label"))
            if lbl == "benign":
                all_benign.append(w)
            elif lbl == "4":
                all_l4.append(w)
            else:
                kept_other[s].append(w)

    print(f"benign pool: {len(all_benign)} -> target {BENIGN_TARGET}")
    print(f"L4 pool: {len(all_l4)} -> target {L4_TARGET}")

    # ---- benign: tier-priority removal ----
    tiers = {"A": [], "B": [], "C": []}
    for w in all_benign:
        tiers[benign_tier(w)].append(w)
    for t in tiers:
        rng.shuffle(tiers[t])
    print(f"benign tiers: A(empty)={len(tiers['A'])} B(generic-only)={len(tiers['B'])} C(protected)={len(tiers['C'])}")

    need_remove = len(all_benign) - BENIGN_TARGET
    removed = 0
    kept_benign = []
    remove_order = ["A", "B", "C"]
    remove_from = {"A": 0, "B": 0, "C": 0}
    for t in remove_order:
        avail = len(tiers[t])
        take = min(avail, need_remove - removed)
        if take > 0:
            remove_from[t] = take
            removed += take
        if removed >= need_remove:
            break
    print(f"removing: {remove_from} (total {removed}, needed {need_remove})")
    for t in remove_order:
        pool = tiers[t]
        n_remove = remove_from[t]
        kept_benign.extend(pool[n_remove:])  # keep the rest
    assert len(kept_benign) == BENIGN_TARGET, f"{len(kept_benign)} != {BENIGN_TARGET}"

    # ---- L4: seeded random removal ----
    l4_shuffled = list(all_l4)
    rng.shuffle(l4_shuffled)
    kept_l4 = l4_shuffled[:L4_TARGET]
    assert len(kept_l4) == L4_TARGET

    # ---- re-split kept benign + kept L4 proportionally, largest-remainder ----
    def resplit(pool, label_name):
        rng.shuffle(pool)
        n = len(pool)
        raw = {s: ratio[s] * n for s in rows}
        floor = {s: int(raw[s]) for s in rows}
        remainder = n - sum(floor.values())
        order = sorted(rows, key=lambda s: -(raw[s] - floor[s]))
        target = dict(floor)
        for s in order[:remainder]:
            target[s] += 1
        print(f"{label_name} re-split target:", target)
        out = {}
        idx = 0
        for s in rows:
            out[s] = pool[idx: idx + target[s]]
            idx += target[s]
        assert idx == n
        return out

    benign_split = resplit(kept_benign, "benign")
    l4_split = resplit(kept_l4, "L4")

    new_rows = {}
    for s in rows:
        new_rows[s] = kept_other[s] + benign_split[s] + l4_split[s]

    # ---- safety assertions ----
    ids_before = {w.get("window_id") for s in rows for w in rows[s]}
    ids_after = {w.get("window_id") for s in new_rows for w in new_rows[s]}
    assert ids_after <= ids_before, "new window_id appeared that wasn't in the source"
    total_after = sum(len(new_rows[s]) for s in new_rows)
    assert total_after == len(ids_after), "duplicate window_id in output"
    c_after = Counter()
    for s in new_rows:
        c_after.update(Counter(str(w.get("label")) for w in new_rows[s]))
    print("final label counts:", dict(c_after))
    assert c_after["benign"] == BENIGN_TARGET
    assert c_after["4"] == L4_TARGET
    # every other label's count unchanged
    c_before = Counter()
    for s in rows:
        c_before.update(Counter(str(w.get("label")) for w in rows[s]))
    for lbl in c_before:
        if lbl in ("benign", "4"):
            continue
        assert c_before[lbl] == c_after[lbl], f"label {lbl} count changed"

    n1 = {s: len(new_rows[s]) for s in new_rows}
    print("split sizes before -> after:", {s: (n0[s], n1[s]) for s in rows})

    OUT.mkdir(exist_ok=True)
    for s in new_rows:
        json.dump(new_rows[s], open(OUT / f"{s}_final_merged.json", "w", encoding="utf-8"))
    print(f"[trim] wrote {OUT}")


if __name__ == "__main__":
    main()
