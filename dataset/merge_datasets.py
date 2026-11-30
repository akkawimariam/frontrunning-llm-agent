"""
Combine the 6 dataset files into one unified dataset (all 8 labels).

All inputs live in this script's folder (0- Datasets/).
"""
import sys as _sys, pathlib as _pl  # repository bootstrap: put paths.py and all section folders on sys.path
_sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / 'paths.py').exists())))
import paths as _paths; _paths.add_to_sys_path()

import json
import os

SCRIPT_DIR = str(__import__('paths').DATASET)          # unified dataset outputs (work/dataset)
_NFT_DIR = str(__import__('paths').MINING / 'nft')
_LIQ_DIR = str(__import__('paths').MINING / 'liquidation')

DATASET_FILES = {
    "baseline_0_1_2": os.path.join(
        SCRIPT_DIR,
        "final_labeled_enriched_dataset_4_label1_token_transfers.json",
    ),
    "nft_mint_sniping_3": os.path.join(
        _NFT_DIR, "aligned_output", "nft_mint_sniping_with_normals.json"
    ),
    "nft_buy_displacement_4": os.path.join(
        _NFT_DIR, "aligned_output", "nft_buy_displacement_with_normals.json"
    ),
    "nft_auction_overbid_5": os.path.join(
        _NFT_DIR, "aligned_output", "nft_auction_overbid_with_normals.json"
    ),
    "liquidation_oracle_displacement_6": os.path.join(
        _LIQ_DIR, "aligned_output", "liquidation_oracle_displacement_with_normals.json"
    ),
    "liquidation_atomic_sandwich_7": os.path.join(
        _LIQ_DIR, "aligned_output", "liquidation_atomic_sandwich_with_normals.json"
    ),
}

OUTPUT_FILE = os.path.join(SCRIPT_DIR, "unified_dataset_all_8_labels.json")


def combine_datasets():
    combined = []
    label_counts = {}

    for name, path in DATASET_FILES.items():
        if not os.path.isfile(path):
            raise FileNotFoundError(f"Missing dataset file for {name}: {path}")
        print(f"Loading {name} from {path} ...")
        with open(path, 'r', encoding='utf-8') as f:
            data = json.load(f)

        print(f"  {len(data)} entries loaded")
        combined.extend(data)

        for entry in data:
            lbl = entry.get('label')
            label_counts[lbl] = label_counts.get(lbl, 0) + 1

    print(f"\nTotal combined entries: {len(combined)}")
    print("Entries per label:")
    for lbl in sorted(label_counts, key=lambda x: (x is None, x)):
        print(f"  label {lbl}: {label_counts[lbl]:,}")

    with open(OUTPUT_FILE, 'w', encoding='utf-8') as f:
        json.dump(combined, f, ensure_ascii=False)

    print(f"\nSaved combined dataset to: {OUTPUT_FILE}")
    return combined


if __name__ == "__main__":
    combine_datasets()