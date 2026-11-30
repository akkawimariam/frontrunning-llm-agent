"""Training windows (Section 4.2): discovered windows, benign sources, down-sampling, splits, trimming.

The final output of this pipeline is shipped as data/training_windows.zip (15,361 windows: 10,791 train /
2,290 validation / 2,280 test, 2,500 of them benign). The steps below are the scripts that produced it, in
the order they were run; intermediate folders (work/windows/final_merged_splits_*) are not shipped. The
window-building steps need an archive node (ETH_RPC_URL); the rest are CPU-only transformations.

  entry          dataset entry -> chronological, role-tagged entry window         (unified dataset after dedup)
  downsample     stratified (era x window size) down-sampling of L0, L1, L6 to 2,000 cases each (seed 0)
                 + chronological 70/15/15 split per label with global connected components
                 (shared transaction hash or overlapping block range -> same split)      [uses split_dataset.py]
  cases          every case rebuilt with the live builders (windows/builders.py) over look-backs 3/6/10/15
                 blocks (L3: 6/10/15/20): discovered -> gold-guided packing -> widened look-back ->
                 manual fallback; also emits up to two benign sibling windows per case; prompt cap 20 tx
  enrich         token transfers of the rebuilt windows from receipts
  assemble       assemble the rebuilt windows into splits (+ integrity check)
  trim_context   per-label cap on context transactions = smallest p90 across the three splits
  resplit_l0     L0 re-split stratified by victim-revert status
  match_forced   gold-guided / fallback windows trimmed to the median context size of discovered windows
  roles          attacker-cluster role tags materialised in the stored windows
  rebalance_l7 / rebalance_l2 / rebalance_size / trim_l0 / rebalance_size (second pass)
                 rebalancing swaps (only windows with a unique block-range key move) and L0 padding trim
  hardneg_mine   mined near-miss benign windows (liquidation-, mint- and auction-like; seed 17, 250 per type)
  hardneg_merge  merge the mined near-misses into the splits
  trim_benign_l4 benign -> 2,500 windows, L4 -> 2,000
  rebalance_l5   L5 attacker/victim block-gap sub-pattern
  l2_flood       L2 cases rebuilt so that every flood leg is inside the window
  l2_cap         oversized L2 windows capped at 20 transactions (as live)
  tiers          knowledge tier per training row (28 % tier 0, 24 % each tier 1-3; seed 17)
                 -> data/training_windows/{train,val,test}_raft.json
  split_ids      write the split assignment (IDs only) to windows/splits/

The screened benign pool (902 windows sampled across the labelled period, rejected if they contain a labelled
attack transaction or are scored as an attack by the heuristic weights of Section 3.4) was sourced once
before these steps and is part of the shipped data; its sourcing script is not included (see NOTES).

usage: python windows/build_training_windows.py <step> [args]     (see each step script for its arguments)
"""
import sys as _sys, pathlib as _pl  # repository bootstrap: put paths.py and all section folders on sys.path
_sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / 'paths.py').exists())))
import paths as _paths; _paths.add_to_sys_path()

import csv
import json

from run_step import dispatch

S = "windows/steps/"
W = str(_paths.WINDOWS_WORK)
STEPS = {
    "entry": (S + "entry_windows.py", ["--input", str(_paths.DATASET / "unified_dataset_all_8_labels.json"),
                                       "--output", W + "/entry_windows.json", "--stats-output", W + "/entry_windows_stats.json"], False, ""),
    "downsample": (S + "downsample_and_split.py", [], False, "see its --help (label targets 0:2000 1:2000 6:2000)"),
    "cases": (S + "build_case_windows.py", [], False, "RPC; --splits-dir <v5p splits> --out v6_windows.jsonl"),
    "enrich": (S + "enrich_case_windows.py", [], False, "RPC"),
    "assemble": (S + "assemble_splits.py", [], False, ""),
    "trim_context": (S + "trim_context.py", [], False, ""),
    "resplit_l0": (S + "resplit_l0.py", [], False, ""),
    "match_forced": (S + "match_forced_to_discovered.py", [], False, ""),
    "roles": (S + "materialize_attacker_roles.py", [], False, ""),
    "rebalance_l7": (S + "rebalance_l7.py", [], False, ""),
    "rebalance_l2": (S + "rebalance_l2_pattern.py", [], False, ""),
    "rebalance_size": (S + "rebalance_window_size.py", [], False, "run twice (see NOTES)"),
    "trim_l0": (S + "trim_l0_padding.py", [], False, ""),
    "hardneg_mine": (S + "mine_hard_negatives.py", [], False, "RPC"),
    "hardneg_merge": (S + "merge_hard_negatives.py", [], False, ""),
    "trim_benign_l4": (S + "trim_benign_and_l4.py", [], False, ""),
    "rebalance_l5": (S + "rebalance_l5_blockgap.py", [], False, ""),
    "l2_flood": (S + "rebuild_l2_flood_cases.py", [], False, "RPC"),
    "l2_cap": (S + "cap_l2_window_size.py", [], False, ""),
    "tiers": (S + "assign_tiers.py", [], False, "-> data/training_windows"),
}


def write_split_ids():
    """windows/splits/split_assignment.csv: window_id, split, label, knowledge tier (no transactions)."""
    out = _paths.SPLITS_DIR / "split_assignment.csv"
    n = 0
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["window_id", "split", "label", "raft_tier"])
        for split, p in (("train", _paths.TRAIN_FILE), ("val", _paths.VAL_FILE), ("test", _paths.TEST_FILE)):
            for row in json.load(open(p, encoding="utf-8")):
                w.writerow([row["window_id"], split, row["label"], row.get("raft_tier", "")])
                n += 1
    ids225 = [r["window_id"] for r in json.load(open(_paths.TEST_SUBSET_225, encoding="utf-8"))]
    (_paths.SPLITS_DIR / "test_subset_225_ids.txt").write_text("\n".join(ids225) + "\n", encoding="utf-8")
    print(f"wrote {n} rows -> {out}; {len(ids225)} ids -> test_subset_225_ids.txt")


if __name__ == "__main__":
    _paths.ensure(_paths.WINDOWS_WORK)
    if len(_sys.argv) > 1 and _sys.argv[1] == "split_ids":
        write_split_ids()
    else:
        dispatch(STEPS, __doc__)
