# Data

## `training_windows.zip` (49.5 MB)

The windows on which the model was trained, validated and tested (Section 4.2). Unzip into `data/`:

```
data/training_windows/train_raft.json                 10,791 windows
data/training_windows/val_raft.json                    2,290 windows
data/training_windows/test_raft.json                   2,280 windows
```

The archive also holds `test_raft_strat225_std.json`, a 225-window subset of the test split from development; nothing in
the paper uses it. The fixed stratified subset of 225 **validation** windows that decides which rule texts are kept
(Section 4.4.2) is listed in `windows/splits/val_subset_225_ids.txt`;
`python agent/feedback/gate_rule_texts.py subset` writes its windows to `data/training_windows/`.

### Counts per class

| Class | Train | Validation | Test | Total |
|---|---|---|---|---|
| L0 Displacement | 1,408 | 296 | 296 | 2,000 |
| L1 Insertion | 1,407 | 297 | 296 | 2,000 |
| L2 Suppression | 1,045 | 221 | 220 | 1,486 |
| L3 NFT mint sniping | 1,065 | 227 | 223 | 1,515 |
| L4 NFT buy displacement | 1,405 | 298 | 297 | 2,000 |
| L5 NFT auction reactive overbid | 311 | 65 | 66 | 442 |
| L6 Liquidation oracle displacement | 1,397 | 303 | 300 | 2,000 |
| L7 Liquidation swap-funded back-run | 996 | 211 | 211 | 1,418 |
| Benign | 1,757 | 372 | 371 | 2,500 |
| **Total** | **10,791** | **2,290** | **2,280** | **15,361** |

Attack windows: 12,861. Benign: 902 screened-pool windows, 848 neighbouring (sibling) windows, 750 mined
near-miss windows. Knowledge tiers of the training rows: tier 0 3,078 (28.5 %), tier 1 2,573, tier 2 2,585,
tier 3 2,555.

### Schema

Each file is a JSON list of windows:

| Field | Meaning |
|---|---|
| `window_id` | unique id (also in `windows/splits/split_assignment.csv`) |
| `label` | 0-7 (attack class, codes as in the paper) or `"benign"` |
| `roles` | `attacker_tx`, `victim_tx`, `profit_tx`, `oracle_tx` (hash or null) and `attacker_tx_all` (all attacker legs, e.g. a suppression flood) |
| `grouping_key` | `block_start`, `block_end` of the window |
| `raft_tier` | knowledge tier (0-3) attached to this row during training; evaluation forces one tier for all rows |
| `transactions` | the window's real transactions, in chain order |

Each transaction: `hash`, `from`, `to`, `blockNumber`, `transactionIndex`, `timestamp`, `nonce`, `gas`,
`gasPrice`, `gasUsed`, `value`, `status`, `input` (full calldata), `token_transfers`, and `role`
(`attacker` / `victim` / `profit` / `oracle` / `normal`). Roles are training targets only. The prompt removes
them, removes the EIP-1559 fee fields, replaces the calldata with its length and 4-byte selector, and keeps at
most 10 token transfers per non-role transaction (`rag/prompt_format.py`, `training/window_filtering.py`).

## Mined attacks (Zenodo)

Available on Zenodo: [10.5281/zenodo.24691756](https://doi.org/10.5281/zenodo.24691756).

`mined_new_types.zip` holds the cases of the five new patterns in the unified dataset, 11,389 entries:
L3 mint sniping 1,515, L4 buy displacement 2,371, L5 auction reactive overbid 442,
L6 oracle displacement 5,643, L7 swap-funded back-run 1,418.

339 of the L7 attacks also satisfy the oracle-displacement definition. They were counted as L6 in the heuristic
analysis (Section 3.6) and the manual verification sample (5,982 L6 cases) and assigned to L7 in the final
dataset (`dataset/dedup_liquidation_classes.py`).

Each entry has one schema, whose main fields are `hash, label, attacker, victim, attackTx, victimTx, profitTx,
attacker_details, victim_details, oracle_details, profits_details, attacker_transactions, outOfGas`. Each
`*_details` object has `hash, from, to, gasPrice, timestamp, blockNumber, input, nonce, transactionIndex, value,
status, gas, gasUsed, token_transfers, extra`. The liquidation classes have an empty `victim_details` (the victim,
the borrower, sends no transaction); `oracle_details` holds the Chainlink update of an oracle displacement.

**Classic types (L0-L2, 201,216 entries) are not redistributed.** They come from the dataset of Torres et al.
(USENIX Security 2021, https://github.com/christoftorres/Frontrunner-Jones) extended with the attacks found by
Zhang et al. (2023). Obtain them from those sources; `dataset/enrich_classic_labels.py` adds the token transfers and
`dataset/build_unified_dataset.py` merges them with the mined types into the 212,605-entry unified dataset. The
training windows of L0-L2 used by the model are included in `training_windows.zip`.

## LoRA adapter (not included)

`lora_adapter/` (98 MB): `adapter_config.json`, `adapter_model.safetensors`, tokenizer files and chat template of
the fine-tuned model (checkpoint 1,200, the lowest validation loss). Base model:
`meta-llama/Llama-3.2-3B-Instruct`. It is not part of this repository or of the
Zenodo record; `training/train_qlora.py` trains it from `training_windows.zip`. Place the files in `models/adapter/`.
