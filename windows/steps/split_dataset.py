#!/usr/bin/env python3
"""
Global Leak-Safe Chronological Split Script (train/val/test)
================================================================
Splits the (downsampled) window dataset into train/val/test using a
PER-LABEL chronological cut (unchanged from the original design -- still
needed because several labels are heavily concentrated in specific eras
of the block range), but now with GLOBAL, CROSS-LABEL connected
components for boundary correction, using TWO linking rules instead of
one:

  1. HASH OVERLAP: two windows link if they share >=1 transaction hash
     (the original rule -- but now checked GLOBALLY across all labels,
     not scoped per-label).
  2. BLOCK-RANGE OVERLAP: two windows link if their [block_start,
     block_end] ranges overlap by >=1 block, even with ZERO shared
     hashes.

WHY THIS CHANGED FROM THE ORIGINAL DESIGN (evidence, not guesswork):
  - A diagnostic (diagnose_split_risks.py) found real, label-dependent
    block-range overlap without hash overlap: 60.5% of Label 3's windows
    and 45.0% of Label 4's windows are chronologically entangled with a
    neighbor sharing zero transaction hashes -- invisible to the
    original hash-only component logic.
  - The same diagnostic found 2,784 transaction hashes shared ACROSS
    labels (2,610 of them between Labels 6 and 7 specifically) --
    invisible to the original PER-LABEL component scoping, since it
    never compared windows from different labels against each other.
  - A follow-up diagnostic (diagnose_component_sizes.py) checked whether
    switching to "any block overlap" linking would cause runaway
    component-size explosions (a real risk demonstrated on synthetic
    data: a chain of windows each overlapping only their immediate
    neighbor by 1 block can transitively collapse into one giant
    component). On the REAL dataset this did not happen: max component
    size only grew from 49 (hash-only) to 58 (any-overlap), with zero
    components anywhere near a size that would starve any label's
    val/test split. Any-overlap linking was confirmed safe to use here,
    not assumed safe.

WHAT STAYED THE SAME:
  - Per-label 70/15/15 chronological cut (sort by block midpoint within
    each label, cut independently -- still correct given labels'
    differing temporal concentration).
  - Component-majority-vote assignment across a cut boundary (a whole
    component goes entirely to whichever split the majority of its
    windows' chronological position would put it in).
  - Final global hash-overlap leak verification after splitting (now
    logically redundant with the global component step, but kept as an
    independent, from-scratch check -- a real bug in the component logic
    would still be caught here rather than only trusted because the
    same code produced both).

Usage:
    python split_dataset.py --input entry_windows_downsampled.json --output-dir splits/

Produces: splits/train.json, splits/val.json, splits/test.json,
          splits/split_summary.json
"""
import sys as _sys, pathlib as _pl  # repository bootstrap: put paths.py and all section folders on sys.path
_sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / 'paths.py').exists())))
import paths as _paths; _paths.add_to_sys_path()

import json
import argparse
import os
from collections import defaultdict

LABEL_FIELD = "label"
TRANSACTIONS_FIELD = "transactions"
HASH_FIELD = "hash"
BLOCK_FIELD = "blockNumber"
WINDOW_ID_FIELD = "window_id"

TRAIN_FRAC = 0.70
VAL_FRAC = 0.15
TEST_FRAC = 0.15


def load_windows(path):
    with open(path, "r") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError(f"Expected JSON list, got {type(data)}")
    return data


def get_window_id(w, idx):
    return w.get(WINDOW_ID_FIELD, f"idx_{idx}")


def block_range(window):
    """(min_block, max_block) from this window's transactions, or None
    if no transaction has usable block data."""
    txs = window.get(TRANSACTIONS_FIELD, [])
    blocks = [t.get(BLOCK_FIELD) for t in txs if t.get(BLOCK_FIELD) is not None]
    if not blocks:
        return None
    return (min(blocks), max(blocks))


def block_midpoint(window):
    br = block_range(window)
    if br is None:
        return None
    return (br[0] + br[1]) // 2


def window_hashes(window):
    return {t.get(HASH_FIELD) for t in window.get(TRANSACTIONS_FIELD, []) if t.get(HASH_FIELD)}


class UnionFind:
    def __init__(self, ids):
        self.parent = {i: i for i in ids}

    def find(self, x):
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[ra] = rb


def build_global_components(all_windows):
    """
    Builds connected components GLOBALLY (across all labels), linking
    two windows if they share a transaction hash OR their block ranges
    overlap by >=1 block. This is the key change from the original
    per-label, hash-only design -- see module docstring for the evidence
    behind both changes (global scope, and the added overlap rule).

    Returns: dict window_id -> component_id (an arbitrary representative
    window_id per component, from union-find).
    """
    wid_to_window = {}
    all_ids = []
    for i, w in enumerate(all_windows):
        wid = get_window_id(w, i)
        wid_to_window[wid] = w
        all_ids.append(wid)

    uf = UnionFind(all_ids)

    # --- Rule 1: hash overlap, GLOBAL (not scoped per label) ---
    hash_to_wids = defaultdict(list)
    for wid, w in wid_to_window.items():
        for h in window_hashes(w):
            hash_to_wids[h].append(wid)
    for h, wids in hash_to_wids.items():
        if len(wids) < 2:
            continue
        first = wids[0]
        for other in wids[1:]:
            uf.union(first, other)

    # --- Rule 2: block-range overlap (any overlap >=1 block), GLOBAL ---
    # Confirmed safe on the real dataset via diagnose_component_sizes.py
    # (max component size 49 -> 58, no runaway components) before being
    # adopted here -- not assumed safe.
    entries = []
    for wid, w in wid_to_window.items():
        br = block_range(w)
        if br is not None:
            entries.append((br[0], br[1], wid))
    entries.sort(key=lambda e: e[0])

    active = []
    for start, end, wid in entries:
        active = [(s, e, w) for (s, e, w) in active if e >= start]
        for (s, e, w) in active:
            # any overlap at all (>=1 block) links -- confirmed safe at
            # this dataset's scale, see module docstring
            if s <= end and start <= e:
                uf.union(wid, w)
        active.append((start, end, wid))

    wid_to_component = {wid: uf.find(wid) for wid in all_ids}
    return wid_to_component, wid_to_window


def assign_components_to_splits(all_windows, wid_to_component, wid_to_window):
    """
    For each GLOBAL component, determine which split the majority of its
    windows' chronological position (block midpoint, within that
    window's OWN label's overall range) would put it in, and assign the
    entire component there.

    Per-label cut points are computed first (same as the original
    design: each label independently sorted and cut at 70/15/15), THEN
    components (which may span multiple labels, e.g. a 6<->7 component)
    are resolved by majority vote across ALL their member windows'
    individual label-relative positions -- so a cross-label component
    doesn't get assigned using one label's cut points while containing
    windows from another label.
    """
    windows_by_label = defaultdict(list)
    for i, w in enumerate(all_windows):
        wid = get_window_id(w, i)
        windows_by_label[str(w.get(LABEL_FIELD))].append((wid, w))

    # Per-label cut points, exactly as in the original design.
    cut_points_by_label = {}
    no_pos_by_label = defaultdict(set)
    for label, wid_w_pairs in windows_by_label.items():
        with_pos = []
        for wid, w in wid_w_pairs:
            mid = block_midpoint(w)
            if mid is None:
                no_pos_by_label[label].add(wid)
            else:
                with_pos.append((mid, wid))
        with_pos.sort(key=lambda x: x[0])
        n = len(with_pos)
        if n == 0:
            cut_points_by_label[label] = (None, None)
            continue
        train_end_idx = int(n * TRAIN_FRAC)
        val_end_idx = int(n * (TRAIN_FRAC + VAL_FRAC))
        train_cut = with_pos[train_end_idx - 1][0] if train_end_idx > 0 else with_pos[0][0]
        val_cut = with_pos[val_end_idx - 1][0] if val_end_idx > 0 else train_cut
        cut_points_by_label[label] = (train_cut, val_cut)

    # Group windows by component.
    component_to_wids = defaultdict(list)
    for wid, comp_id in wid_to_component.items():
        component_to_wids[comp_id].append(wid)

    train, val, test = [], [], []
    train_ids, val_ids, test_ids = [], [], []

    for comp_id, wids in component_to_wids.items():
        votes = {"train": 0, "val": 0, "test": 0}
        for wid in wids:
            w = wid_to_window[wid]
            label = str(w.get(LABEL_FIELD))
            if wid in no_pos_by_label.get(label, set()):
                votes["train"] += 1  # can't be chronologically placed -> train
                continue
            train_cut, val_cut = cut_points_by_label.get(label, (None, None))
            mid = block_midpoint(w)
            if train_cut is None or mid is None:
                votes["train"] += 1
                continue
            if mid <= train_cut:
                votes["train"] += 1
            elif mid <= val_cut:
                votes["val"] += 1
            else:
                votes["test"] += 1

        split_name = max(votes, key=votes.get)
        target_list, target_ids = {
            "train": (train, train_ids), "val": (val, val_ids), "test": (test, test_ids)
        }[split_name]
        for wid in wids:
            target_list.append(wid_to_window[wid])
            target_ids.append(wid)

    return train, val, test


def compute_summary(all_windows, train, val, test):
    def by_label(dataset):
        counts = defaultdict(int)
        for w in dataset:
            counts[str(w.get(LABEL_FIELD))] += 1
        return counts

    total_by_label = by_label(all_windows)
    train_by_label = by_label(train)
    val_by_label = by_label(val)
    test_by_label = by_label(test)

    summary = {}
    for label in sorted(total_by_label.keys(), key=lambda x: (len(x), x)):
        total = total_by_label[label]
        tr = train_by_label.get(label, 0)
        va = val_by_label.get(label, 0)
        te = test_by_label.get(label, 0)
        summary[label] = {
            "total": total,
            "train": tr, "val": va, "test": te,
            "train_pct": round(100 * tr / total, 2) if total else 0,
            "val_pct": round(100 * va / total, 2) if total else 0,
            "test_pct": round(100 * te / total, 2) if total else 0,
        }
    return summary


def verify_no_leakage(train, val, test):
    """
    Independent, from-scratch verification -- deliberately NOT reusing
    the component logic above, so a bug in build_global_components
    couldn't also hide itself from this check. Verifies BOTH hash
    overlap AND block-range overlap across every pair of splits.
    """
    def hashes_in(dataset):
        s = set()
        for w in dataset:
            s |= window_hashes(w)
        return s

    def ranges_in(dataset):
        return [block_range(w) for w in dataset if block_range(w) is not None]

    train_hashes, val_hashes, test_hashes = hashes_in(train), hashes_in(val), hashes_in(test)
    hash_leaks = {
        "train_val": len(train_hashes & val_hashes),
        "train_test": len(train_hashes & test_hashes),
        "val_test": len(val_hashes & test_hashes),
    }

    def range_overlap_count(ranges_a, ranges_b):
        # O(n log n) sweep across the two sorted range lists rather than
        # O(n*m) -- important at this dataset's scale.
        events = sorted([(r[0], r[1], "a") for r in ranges_a] +
                         [(r[0], r[1], "b") for r in ranges_b])
        active_a, active_b = [], []
        count = 0
        for start, end, which in events:
            active_a = [(s, e) for (s, e) in active_a if e >= start]
            active_b = [(s, e) for (s, e) in active_b if e >= start]
            if which == "a":
                for (s, e) in active_b:
                    if s <= end and start <= e:
                        count += 1
                active_a.append((start, end))
            else:
                for (s, e) in active_a:
                    if s <= end and start <= e:
                        count += 1
                active_b.append((start, end))
        return count

    train_ranges, val_ranges, test_ranges = ranges_in(train), ranges_in(val), ranges_in(test)
    range_leaks = {
        "train_val": range_overlap_count(train_ranges, val_ranges),
        "train_test": range_overlap_count(train_ranges, test_ranges),
        "val_test": range_overlap_count(val_ranges, test_ranges),
    }

    return hash_leaks, range_leaks


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                      formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    print(f"Loading windows from {args.input} ...")
    all_windows = load_windows(args.input)
    print(f"  Loaded {len(all_windows)} total windows.")

    print("\nBuilding GLOBAL (cross-label) connected components "
          "(hash overlap OR block-range overlap)...")
    wid_to_component, wid_to_window = build_global_components(all_windows)
    num_components = len(set(wid_to_component.values()))
    print(f"  {num_components} components across the full dataset.")

    print("\nAssigning components to train/val/test by per-label chronological "
          "majority vote...")
    train, val, test = assign_components_to_splits(all_windows, wid_to_component, wid_to_window)

    summary = compute_summary(all_windows, train, val, test)

    print("\n--- FINAL SPLIT SUMMARY (per label) ---")
    print(f"{'label':>8}  {'total':>8}  {'train':>8}  {'val':>8}  {'test':>8}  "
          f"{'train%':>7}  {'val%':>7}  {'test%':>7}")
    for label, s in summary.items():
        print(f"{label:>8}  {s['total']:>8}  {s['train']:>8}  {s['val']:>8}  "
              f"{s['test']:>8}  {s['train_pct']:>7}  {s['val_pct']:>7}  {s['test_pct']:>7}")

    print(f"\nOverall: train={len(train)}  val={len(val)}  test={len(test)}  "
          f"total={len(train)+len(val)+len(test)}")

    print("\nVerifying no leakage across splits (independent, from-scratch check -- "
          "both hash overlap AND block-range overlap)...")
    hash_leaks, range_leaks = verify_no_leakage(train, val, test)

    any_leak = any(hash_leaks.values()) or any(range_leaks.values())
    if any_leak:
        print("  WARNING: leakage detected!")
        print(f"    Hash overlap:  train<->val={hash_leaks['train_val']}  "
              f"train<->test={hash_leaks['train_test']}  val<->test={hash_leaks['val_test']}")
        print(f"    Range overlap: train<->val={range_leaks['train_val']}  "
              f"train<->test={range_leaks['train_test']}  val<->test={range_leaks['val_test']}")
        print("  This should not happen given global component assignment -- if it "
              "does, investigate build_global_components before trusting the split.")
    else:
        print("  Confirmed: zero hash overlap AND zero block-range overlap between "
              "any two splits.")

    for name, dataset in [("train", train), ("val", val), ("test", test)]:
        path = os.path.join(args.output_dir, f"{name}.json")
        with open(path, "w") as f:
            json.dump(dataset, f)
        print(f"Wrote {len(dataset)} windows to {path}")

    summary["_leak_check"] = {
        "hash_overlap": hash_leaks,
        "range_overlap": range_leaks,
        "clean": not any_leak,
    }
    summary_path = os.path.join(args.output_dir, "split_summary.json")
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Wrote split summary to {summary_path}")


if __name__ == "__main__":
    main()