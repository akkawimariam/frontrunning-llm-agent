#!/usr/bin/env python3
"""
Full, proper fix for the L0 train/test bug (two confirmed issues, fixed together):

1. Size: train-L0 was uniformly padded to 9 transactions; honest windows vary
   2-9. Fixed by resizing every L0 window (regardless of split) to a natural
   size drawn from the known-honest reference distribution, keeping the
   temporally-closest real bystanders (same approach validated in v8).

2. Split stratification (the dominant bug): the original train/val/test split
   was never stratified by victim-tx revert status. True rate (verified
   against the original 3,039-entry Torres-derived source): 86.9% revert.
   Old split: train 99.6%, val ~93%, test 4.7% -- wildly skewed, in opposite
   directions. Combined pool already matches truth (nothing was lost), so
   this is fixed by re-splitting on revert status, not by mining new data.

Pipeline: pool all 2,000 L0 windows from v7 train+val+test -> resize all of
them to natural size -> re-split stratified by revert status into the SAME
target sizes as before (1401/299/300) so nothing else about the setup
changes -> other 8 labels + benign copied through unchanged (already
confirmed train/test-consistent).

Out: final_merged_splits_v9/
"""
import sys as _sys, pathlib as _pl  # repository bootstrap: put paths.py and all section folders on sys.path
_sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / 'paths.py').exists())))
import paths as _paths; _paths.add_to_sys_path()
import json, random
from pathlib import Path
from collections import Counter

HERE = __import__('paths').WINDOWS_WORK   # intermediate split folders (work/windows)
random.seed(42)


def victim_reverted(w):
    roles = w.get("roles") or {}
    vic_h = (roles.get("victim_tx") or "").lower()
    vic = next((t for t in w.get("transactions", []) if (t.get("hash") or "").lower() == vic_h), None)
    return vic is not None and str(vic.get("status")) in ("0", "0x0")


def resize_window(w, target_total):
    roles = w.get("roles") or {}
    atk_h = (roles.get("attacker_tx") or "").lower()
    vic_h = (roles.get("victim_tx") or "").lower()
    txs = w.get("transactions") or []
    core = [t for t in txs if (t.get("hash") or "").lower() in (atk_h, vic_h)]
    bystanders = [t for t in txs if (t.get("hash") or "").lower() not in (atk_h, vic_h)]
    if len(core) != 2:
        return w
    n_keep = max(0, target_total - 2)
    if n_keep >= len(bystanders):
        kept = bystanders
    else:
        atk = next((t for t in core if (t.get("hash") or "").lower() == atk_h), core[0])
        ab, ai = atk.get("blockNumber") or 0, atk.get("transactionIndex") or 0
        kept = sorted(bystanders, key=lambda t: abs((t.get("blockNumber") or 0) - ab) * 100000
                                                 + abs((t.get("transactionIndex") or 0) - ai))[:n_keep]
    new_txs = sorted(core + kept, key=lambda t: (t.get("blockNumber") or 0, t.get("transactionIndex") or 0))
    nw = dict(w)
    nw["transactions"] = new_txs
    return nw


def main():
    sd = HERE / "final_merged_splits_v7"
    out = HERE / "final_merged_splits_v9"
    out.mkdir(exist_ok=True)

    train = json.load(open(sd / "train_final_merged.json", encoding="utf-8"))
    val = json.load(open(sd / "val_final_merged.json", encoding="utf-8"))
    test = json.load(open(sd / "test_final_merged.json", encoding="utf-8"))

    # non-L0 windows: unchanged, keep their original split (already verified
    # train/test-consistent for every other label)
    other_train = [w for w in train if str(w.get("label")) != "0"]
    other_val = [w for w in val if str(w.get("label")) != "0"]
    other_test = [w for w in test if str(w.get("label")) != "0"]

    # pool ALL L0 windows across all three original splits
    l0_pool = ([w for w in train if str(w.get("label")) == "0"]
              + [w for w in val if str(w.get("label")) == "0"]
              + [w for w in test if str(w.get("label")) == "0"])
    print(f"pooled L0 windows: {len(l0_pool)} (train={sum(1 for w in train if str(w.get('label'))=='0')}, "
          f"val={sum(1 for w in val if str(w.get('label'))=='0')}, "
          f"test={sum(1 for w in test if str(w.get('label'))=='0')})")

    # ---- fix 1: resize everyone to a natural size, drawn from the known-honest
    # reference distribution (old test-L0's real tx-count shape) ----
    old_test_l0 = [w for w in test if str(w.get("label")) == "0"]
    size_counts = Counter(len(w.get("transactions") or []) for w in old_test_l0)
    sizes, weights = zip(*sorted(size_counts.items()))
    print(f"natural-size reference distribution: {dict(zip(sizes, weights))}")

    resized_pool = []
    before = Counter(len(w.get("transactions") or []) for w in l0_pool)
    for w in l0_pool:
        target = random.choices(sizes, weights=weights, k=1)[0]
        resized_pool.append(resize_window(w, target))
    after = Counter(len(w.get("transactions") or []) for w in resized_pool)
    print(f"tx-count BEFORE resize: {dict(sorted(before.items()))}")
    print(f"tx-count AFTER resize:  {dict(sorted(after.items()))}")

    # ---- fix 2: re-split stratified by victim-revert status, same target sizes ----
    reverted = [w for w in resized_pool if victim_reverted(w)]
    succeeded = [w for w in resized_pool if not victim_reverted(w)]
    print(f"revert status in pool: {len(reverted)} reverted ({len(reverted)/len(resized_pool):.1%}), "
          f"{len(succeeded)} succeeded")
    random.shuffle(reverted)
    random.shuffle(succeeded)

    targets = {
        "train": sum(1 for w in train if str(w.get("label")) == "0"),
        "val": sum(1 for w in val if str(w.get("label")) == "0"),
        "test": sum(1 for w in test if str(w.get("label")) == "0"),
    }
    total = sum(targets.values())

    r_i = s_i = 0
    new_l0 = {"train": [], "val": [], "test": []}
    for split, n_target in targets.items():
        n_rev = round(n_target * len(reverted) / total)
        n_succ = n_target - n_rev
        new_l0[split] = reverted[r_i:r_i + n_rev] + succeeded[s_i:s_i + n_succ]
        r_i += n_rev
        s_i += n_succ
        random.shuffle(new_l0[split])
        rr = sum(1 for w in new_l0[split] if victim_reverted(w))
        print(f"  new {split}: {len(new_l0[split])} L0 windows, {rr} reverted ({rr/len(new_l0[split]):.1%})")

    new_train = other_train + new_l0["train"]
    new_val = other_val + new_l0["val"]
    new_test = other_test + new_l0["test"]
    random.shuffle(new_train)
    random.shuffle(new_val)
    random.shuffle(new_test)

    json.dump(new_train, open(out / "train_final_merged.json", "w", encoding="utf-8"))
    json.dump(new_val, open(out / "val_final_merged.json", "w", encoding="utf-8"))
    json.dump(new_test, open(out / "test_final_merged.json", "w", encoding="utf-8"))
    print(f"\nwrote -> {out}  (train={len(new_train)}, val={len(new_val)}, test={len(new_test)})")


if __name__ == "__main__":
    main()
