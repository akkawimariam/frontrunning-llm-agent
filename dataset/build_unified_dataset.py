"""Unified dataset (Section 3.3): merge, de-duplicate, class assignment, final checks.

Inputs (written by the mining stage, Section 3.2, or placed by hand):
  work/dataset/final_labeled_enriched_dataset_4_label1_token_transfers.json   classic types L0-L2
      (Torres et al. dataset enriched as in our earlier work; dataset/enrich_classic_labels.py fills
       missing token transfers from receipts)
  work/mining/nft/aligned_output/nft_*_with_normals.json                        L3, L4, L5
  work/mining/liquidation/aligned_output/liquidation_*_with_normals.json        L6, L7

Steps (each runs the original script unchanged):
  merge     concatenate L0-L2, L3, L4, L5, L6, L7 into one schema           -> unified_dataset_all_8_labels.json
            (oracle displacements without a retrievable oracle update and duplicate liquidation events were
             already dropped by mining/liq_align.py; buy displacement keeps at most five victims per transfer
             in the detector, MAX_VICTIMS_PER_TRANSFER = 5)
  dedup     a liquidation accepted by both liquidation detectors is assigned to the swap-funded back-run (L7):
            the L6 entry is removed                                          -> label6_removed_due_to_label7_overlap.json
  check     no transaction hash under two classes, no transaction in two roles of one entry
                                                                             -> unified_hash_overlap_report.json
Expected totals: 212,605 entries; per class 3,039 / 196,691 / 1,486 / 1,515 / 2,371 / 442 / 5,643 / 1,418.

NOTE: the heuristic analysis (heuristics/) and the verification sample (validation/) were run on the merged file
BEFORE the L6/L7 de-duplication (5,982 L6 entries); keep a copy of the merged file if you rerun them.

usage: python dataset/build_unified_dataset.py all | merge | dedup | check | enrich
"""
import sys as _sys, pathlib as _pl  # repository bootstrap: put paths.py and all section folders on sys.path
_sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / 'paths.py').exists())))
import paths as _paths; _paths.add_to_sys_path()

from run_step import dispatch

STEPS = {
    "enrich": ("dataset/enrich_classic_labels.py", [], False, "optional: token transfers of L0-L2 via RPC (ETH_RPC_URL)"),
    "merge": ("dataset/merge_datasets.py", [], True, "concatenate the six sources"),
    "dedup": ("dataset/dedup_liquidation_classes.py", [], True, "L6 entries that are also L7 -> L7"),
    "check": ("dataset/check_unified_dataset.py", [], True, "integrity report"),
}

if __name__ == "__main__":
    _paths.ensure(_paths.DATASET)
    dispatch(STEPS, __doc__)
