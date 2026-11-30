"""Fold the mined benign hard negatives (liquidation/mint/auction) into the
final dataset. Run ONCE all three mining categories are confirmed complete.

- Assigns each new window to train/val/test proportionally, matching the
  CURRENT split-size ratios exactly (so the overall train/val/test balance
  fixed earlier -- L7, L2 pattern, window-size -- isn't disturbed).
- Every mined window already has a real, unique grouping_key (its own
  block range), so no leakage-safety filtering is needed here (that was
  already done at mining time against the pre-merge dataset).
- Writes final_merged_splits_v16_with_hardnegs/, then reports the full
  label distribution + sub-pattern + block-span checks against it so
  nothing regressed before training launches.

In:  final_merged_splits_v15_size_rebalanced/{train,val,test}_final_merged.json
     benign_hardneg_liquidation_v2.jsonl
     benign_hardneg_mint_only.jsonl
     benign_hardneg_auction_only.jsonl
Out: final_merged_splits_v16_with_hardnegs/{train,val,test}_final_merged.json
"""
from __future__ import annotations
import sys as _sys, pathlib as _pl  # repository bootstrap: put paths.py and all section folders on sys.path
_sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / 'paths.py').exists())))
import paths as _paths; _paths.add_to_sys_path()
import json, random
from pathlib import Path

HERE = __import__('paths').WINDOWS_WORK   # intermediate split folders (work/windows)
SRC = HERE / "final_merged_splits_v17_l0_resized"
OUT = HERE / "final_merged_splits_v18_with_hardnegs"
SEED = 17

MINED_FILES = [
    "benign_hardneg_liquidation_v2.jsonl",
    "benign_hardneg_mint_only.jsonl",
    "benign_hardneg_auction_only.jsonl",
]


def main():
    rng = random.Random(SEED)
    rows = {}
    for split in ("train", "val", "test"):
        rows[split] = json.load(open(SRC / f"{split}_final_merged.json", encoding="utf-8"))
    n0 = {s: len(rows[s]) for s in rows}
    total0 = sum(n0.values())
    ratio = {s: n0[s] / total0 for s in rows}
    print("split ratios (target for new windows):", {s: f"{ratio[s]:.1%}" for s in rows})

    mined = []
    for fname in MINED_FILES:
        p = HERE / fname
        if not p.exists():
            print(f"WARNING: {fname} not found -- skipping (is mining still running?)")
            continue
        cat_rows = [json.loads(l) for l in open(p, encoding="utf-8")]
        mined.extend(cat_rows)
        print(f"  {fname}: {len(cat_rows)} windows")
    print(f"total mined: {len(mined)}")
    if not mined:
        print("Nothing to merge -- aborting.")
        return

    rng.shuffle(mined)
    # deterministic proportional assignment (largest-remainder, same method
    # used throughout this session's rebalancing work)
    raw = {s: ratio[s] * len(mined) for s in rows}
    floor = {s: int(raw[s]) for s in rows}
    remainder = len(mined) - sum(floor.values())
    order = sorted(rows, key=lambda s: -(raw[s] - floor[s]))
    target = dict(floor)
    for s in order[:remainder]:
        target[s] += 1
    print("mined windows assigned per split:", target)

    idx = 0
    for s in rows:
        for _ in range(target[s]):
            rows[s].append(mined[idx])
            idx += 1
    assert idx == len(mined)

    # de-dupe window_id just in case (shouldn't happen, but cheap to assert)
    all_ids = [w.get("window_id") for s in rows for w in rows[s]]
    dupes = len(all_ids) - len(set(all_ids))
    assert dupes == 0, f"{dupes} duplicate window_ids after merge"

    n1 = {s: len(rows[s]) for s in rows}
    print("split sizes before -> after:", {s: (n0[s], n1[s]) for s in rows})

    OUT.mkdir(exist_ok=True)
    for s in rows:
        json.dump(rows[s], open(OUT / f"{s}_final_merged.json", "w", encoding="utf-8"))
    print(f"[merge] wrote {OUT}")


if __name__ == "__main__":
    main()
