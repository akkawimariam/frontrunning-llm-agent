#!/usr/bin/env python3
"""
downsample_and_resplit_v2.py
================================
EXTENDS the original downsample_and_resplit.py (which only downsampled
Label 1 and Label 6) to support capping ANY set of labels, via a
repeatable --label-target LABEL:TARGET argument. Needed because a real
check of the pooled (train+val+test) label distribution showed:

    Label 0 (Displacement):       3039
    Label 1 (Insertion):          3000
    Label 2 (Suppression):        1486
    Label 6 (Oracle Displacement): 3000

The user's own direct, hands-on prior experience (on an earlier, simpler
3-class version of this task) suggested a much more even balance was
needed for stable training. Since that experience was on a 3-class
problem and this is now a 9-class problem, the exact prior numbers
aren't assumed to transfer directly -- but the general direction (0/1/6
are disproportionately large relative to the rest of the label set) is
worth testing. This run targets --label-target 0:2000 --label-target
1:2000 --label-target 6:2000 as a first trial, per direct discussion.

The ORIGINAL script only capped labels 1 and 6 (hardcoded), which
cannot express "also cap label 0" -- hence this generalized version.
Everything else (stratified era x window-size sampling methodology,
pooling across train+val+test before downsampling, re-split using the
original split_dataset.py logic, independent leak verification) is
IDENTICAL to the original script -- only the label-selection mechanism
was generalized from two hardcoded labels to an arbitrary list.

USAGE (this cycle's first trial):

    py downsample_and_resplit_v2.py \
        --train-file final_merged_splits_v2/train_final_merged.json \
        --val-file final_merged_splits_v2/val_final_merged.json \
        --test-file final_merged_splits_v2/test_final_merged.json \
        --output-dir final_merged_splits_v3 \
        --label-target 0:2000 \
        --label-target 1:2000 \
        --label-target 6:2000 \
        --n-eras 10 \
        --seed 0
"""
import sys as _sys, pathlib as _pl  # repository bootstrap: put paths.py and all section folders on sys.path
_sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / 'paths.py').exists())))
import paths as _paths; _paths.add_to_sys_path()

import argparse
import json
import random
import sys
from collections import defaultdict


def load_windows(path):
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError(f"Expected a JSON list of windows in {path}, got {type(data)}")
    return data


def norm_label(w):
    raw = w.get("label")
    if isinstance(raw, str) and raw.strip().lower() == "benign":
        return "benign"
    return int(raw)


SIZE_BIN_EDGES = [2, 6, 11, 16, 21, 26, 31, 39]


def window_block_range(w):
    blocks = [t.get("blockNumber") for t in w.get("transactions", []) if t.get("blockNumber") is not None]
    if not blocks:
        return None
    return (min(blocks), max(blocks))


def size_bin_index(size):
    for i in range(len(SIZE_BIN_EDGES) - 1):
        if SIZE_BIN_EDGES[i] <= size < SIZE_BIN_EDGES[i + 1]:
            return i
    return len(SIZE_BIN_EDGES) - 2


def era_bin_index(block_mid, global_min, global_max, n_eras):
    if global_max == global_min:
        return 0
    span = global_max - global_min
    frac = (block_mid - global_min) / span
    idx = int(frac * n_eras)
    return min(idx, n_eras - 1)


def stratify_windows(windows, n_eras):
    ranges = []
    for w in windows:
        br = window_block_range(w)
        mid = (br[0] + br[1]) // 2 if br else None
        ranges.append(mid)

    valid_mids = [m for m in ranges if m is not None]
    if not valid_mids:
        raise ValueError("No window has usable block data -- cannot stratify by era.")
    global_min, global_max = min(valid_mids), max(valid_mids)

    strata = defaultdict(list)
    no_block_data = []
    for w, mid in zip(windows, ranges):
        n_txs = len(w.get("transactions", []))
        size_idx = size_bin_index(n_txs)
        if mid is None:
            no_block_data.append(w)
            continue
        era_idx = era_bin_index(mid, global_min, global_max, n_eras)
        strata[(era_idx, size_idx)].append(w)

    return strata, no_block_data, (global_min, global_max)


def proportional_sample(strata, target_total, rng):
    grand_total = sum(len(v) for v in strata.values())
    if grand_total == 0:
        return [], {}

    raw_targets = {}
    for key, windows in strata.items():
        share = len(windows) / grand_total
        raw_targets[key] = round(target_total * share)
    for key in raw_targets:
        raw_targets[key] = min(raw_targets[key], len(strata[key]))

    sampled = []
    per_stratum_actual = {}
    for key, windows in strata.items():
        n = raw_targets[key]
        chosen = rng.sample(windows, n) if n > 0 else []
        sampled.extend(chosen)
        per_stratum_actual[key] = n

    drift = target_total - len(sampled)
    if drift != 0:
        strata_by_size_desc = sorted(strata.keys(), key=lambda k: -len(strata[k]))
        if drift > 0:
            for key in strata_by_size_desc:
                if drift <= 0:
                    break
                available = [w for w in strata[key] if w not in sampled]
                take = min(drift, len(available))
                if take > 0:
                    extra = rng.sample(available, take)
                    sampled.extend(extra)
                    per_stratum_actual[key] += take
                    drift -= take
        else:
            drift = -drift
            for key in strata_by_size_desc:
                if drift <= 0:
                    break
                in_stratum_sampled = [w for w in sampled if w in strata[key]]
                remove_n = min(drift, len(in_stratum_sampled))
                if remove_n > 0:
                    to_remove = set(id(w) for w in rng.sample(in_stratum_sampled, remove_n))
                    sampled = [w for w in sampled if id(w) not in to_remove]
                    per_stratum_actual[key] -= remove_n
                    drift -= remove_n

    return sampled, per_stratum_actual


def downsample_label(pooled_windows, label_value, target, n_eras, rng):
    """UNCHANGED logic from the original script -- label_value is now
    passed as whatever type norm_label() returns (int for 0-7, str for
    "benign"), just called in a loop over an arbitrary list of
    (label, target) pairs now instead of two hardcoded calls."""
    matching = [w for w in pooled_windows if norm_label(w) == label_value]
    other = [w for w in pooled_windows if norm_label(w) != label_value]

    print(f"\nLabel {label_value}: {len(matching)} pooled windows, target={target}")
    if len(matching) <= target:
        print(f"  Already at or below target -- no downsampling needed for this label.")
        return pooled_windows

    strata, no_block_data, (gmin, gmax) = stratify_windows(matching, n_eras)
    print(f"  {len(strata)} non-empty (era, size) strata found (block range {gmin}-{gmax}).")
    if no_block_data:
        print(f"  WARNING: {len(no_block_data)} windows have no usable block data, "
              f"excluded from stratified sampling.")

    sampled, per_stratum_actual = proportional_sample(strata, target, rng)
    print(f"  Sampled {len(sampled)} windows (target was {target}).")

    return other + sampled


def parse_label_target(s):
    """Parses 'LABEL:TARGET' strings, e.g. '0:2000' -> (0, 2000),
    'benign:2000' -> ('benign', 2000). Supports int labels 0-7 and the
    literal string 'benign', matching norm_label()'s output types."""
    if ":" not in s:
        raise argparse.ArgumentTypeError(f"Expected LABEL:TARGET format, got {s!r}")
    label_str, target_str = s.split(":", 1)
    label_str = label_str.strip()
    try:
        target = int(target_str.strip())
    except ValueError:
        raise argparse.ArgumentTypeError(f"Target must be an integer, got {target_str!r} in {s!r}")
    if label_str.lower() == "benign":
        label = "benign"
    else:
        try:
            label = int(label_str)
        except ValueError:
            raise argparse.ArgumentTypeError(f"Label must be an int 0-7 or 'benign', got {label_str!r} in {s!r}")
    return (label, target)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--train-file", required=True)
    parser.add_argument("--val-file", required=True)
    parser.add_argument("--test-file", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--label-target", type=parse_label_target, action="append", required=True,
                         help="Repeatable. Format LABEL:TARGET, e.g. --label-target 0:2000 "
                              "--label-target 1:2000 --label-target 6:2000. Any label 0-7 or "
                              "'benign' can be capped this way, generalizing the original script's "
                              "hardcoded Label 1/6-only behavior. Labels NOT listed here are left "
                              "completely untouched at their current pooled count.")
    parser.add_argument("--n-eras", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--split-script-dir", default=".",
                         help="Directory containing your original split_dataset.py, "
                              "imported directly for the re-split step.")
    args = parser.parse_args()

    sys.path.insert(0, args.split_script_dir)
    try:
        import split_dataset as sd
    except ImportError as e:
        print(f"FATAL: could not import split_dataset.py from {args.split_script_dir} ({e}). "
              "Make sure your original split_dataset.py is in that directory.")
        sys.exit(1)

    rng = random.Random(args.seed)

    print("=" * 70)
    print("STEP 1: Pooling all windows across current train/val/test")
    print("=" * 70)
    train_windows = load_windows(args.train_file)
    val_windows = load_windows(args.val_file)
    test_windows = load_windows(args.test_file)
    pooled = train_windows + val_windows + test_windows
    print(f"Pooled total: {len(pooled)} windows "
          f"(train={len(train_windows)}, val={len(val_windows)}, test={len(test_windows)})")

    label_counts_before = defaultdict(int)
    for w in pooled:
        label_counts_before[norm_label(w)] += 1
    print(f"\nLabel distribution BEFORE downsampling (pooled):")
    for label, count in sorted(label_counts_before.items(), key=lambda kv: str(kv[0])):
        print(f"  {label}: {count}")

    print("\n" + "=" * 70)
    print(f"STEP 2: Stratified downsampling ({len(args.label_target)} label(s) targeted)")
    print("=" * 70)
    for label_value, target in args.label_target:
        pooled = downsample_label(pooled, label_value, target, args.n_eras, rng)

    label_counts_after = defaultdict(int)
    for w in pooled:
        label_counts_after[norm_label(w)] += 1
    print(f"\nLabel distribution AFTER downsampling (pooled, before re-split):")
    for label, count in sorted(label_counts_after.items(), key=lambda kv: str(kv[0])):
        print(f"  {label}: {count}")
    print(f"\nNew pooled total: {len(pooled)} windows "
          f"(was {len(train_windows)+len(val_windows)+len(test_windows)})")

    print("\n" + "=" * 70)
    print("STEP 3: Re-splitting using your ORIGINAL split_dataset.py logic "
          "(per-label chronological 70/15/15 + global leak-safe components)")
    print("=" * 70)

    wid_to_component, wid_to_window = sd.build_global_components(pooled)
    num_components = len(set(wid_to_component.values()))
    print(f"  {num_components} components across the re-pooled dataset.")

    new_train, new_val, new_test = sd.assign_components_to_splits(pooled, wid_to_component, wid_to_window)

    summary = sd.compute_summary(pooled, new_train, new_val, new_test)
    print("\n--- NEW SPLIT SUMMARY (per label) ---")
    print(f"{'label':>8}  {'total':>8}  {'train':>8}  {'val':>8}  {'test':>8}  "
          f"{'train%':>7}  {'val%':>7}  {'test%':>7}")
    for label, s in summary.items():
        print(f"{label:>8}  {s['total']:>8}  {s['train']:>8}  {s['val']:>8}  "
              f"{s['test']:>8}  {s['train_pct']:>7}  {s['val_pct']:>7}  {s['test_pct']:>7}")

    print(f"\nOverall: train={len(new_train)}  val={len(new_val)}  test={len(new_test)}  "
          f"total={len(new_train)+len(new_val)+len(new_test)}")

    print("\nVerifying no leakage (independent, from-scratch check, same as original)...")
    hash_leaks, range_leaks = sd.verify_no_leakage(new_train, new_val, new_test)
    any_leak = any(hash_leaks.values()) or any(range_leaks.values())
    if any_leak:
        print("  WARNING: leakage detected!")
        print(f"    Hash overlap:  {hash_leaks}")
        print(f"    Range overlap: {range_leaks}")
    else:
        print("  Confirmed: zero hash overlap AND zero block-range overlap between any two splits.")

    import os
    os.makedirs(args.output_dir, exist_ok=True)
    for name, dataset in [("train", new_train), ("val", new_val), ("test", new_test)]:
        path = os.path.join(args.output_dir, f"{name}_final_merged.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(dataset, f)
        print(f"Wrote {len(dataset)} windows to {path}")

    summary["_leak_check"] = {"hash_overlap": hash_leaks, "range_overlap": range_leaks, "clean": not any_leak}
    summary_path = os.path.join(args.output_dir, "resplit_summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"Wrote resplit summary to {summary_path}")


if __name__ == "__main__":
    main()