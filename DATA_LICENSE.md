# Data licence

The data in this repository and on Zenodo (the training windows in `data/training_windows.zip`, the split
assignment in `windows/splits/`, the manual verification results in `validation/manual_verification_results.csv`,
the knowledge base in `rag/knowledge_base/`, the heuristic results in `heuristics/results/`, the figure data in
`figures/data/`, and the mined attacks on Zenodo, `mined_new_types.zip` and `label6_removed_due_to_label7_overlap.zip`) are licensed under the
**Creative Commons Attribution 4.0 International licence (CC BY 4.0)**:
https://creativecommons.org/licenses/by/4.0/

When you use the data, cite the paper (see `README.md`).

* The classic-type entries (displacement, insertion, suppression) of Torres et al. (USENIX Security 2021) and
  Zhang et al. (2023) are not redistributed here, except as part of the training windows; please also cite
  those works.
* All transactions are public Ethereum mainnet data. The labels describe on-chain behaviour, not intent, and
  should not be used to accuse individual addresses.

The source code is licensed under the MIT licence (`LICENSE`). The fine-tuned LoRA adapter (Zenodo) is a
derivative of Llama 3.2 and is distributed under the Llama 3.2 Community License; it is not covered by MIT or
CC BY 4.0.
