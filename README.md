# Detecting Front-Running Attacks on Ethereum with Large Language Models: A Retrieval-Augmented Real-Time Agent

Code and data for the paper of the same title. Five front-running types from NFT markets (mint sniping, buy
displacement, auction reactive overbid) and lending liquidations (oracle displacement, swap-funded back-run) are
formalised with transparent heuristics and mined from Ethereum mainnet. Together with the three classic types
(displacement, insertion, suppression) they form a unified dataset of 212,605 labelled attacks. The heuristics of
all eight types are optimised, validated and analysed, and the results form a tiered knowledge base.
Llama-3.2-3B-Instruct is fine-tuned with QLoRA to classify windows of real transactions into the eight attack
classes and benign activity, with that knowledge retrieved into the prompt. The model runs inside an agent that
checks its alarms with an on-chain log tool and with guard rules learned from its own confirmed mistakes, names
the transactions behind each label with a role resolver, and keeps pace with live blocks.

**Citation** (placeholder, to be completed on publication)

```bibtex
@article{akkawi_frontrunning_llm_agent,
  title   = {Detecting Front-Running Attacks on Ethereum with Large Language Models: A Retrieval-Augmented Real-Time Agent},
  author  = {Akkawi, Mariam and Mershad, Khaleel},
  journal = {Blockchain: Research and Applications},
  year    = {TBD},
  doi     = {TBD}
}
```

## Paper sections and code

| Paper section | Folder | Entry script |
|---|---|---|
| 3.2 Mining NFT attacks (L3-L5) | `mining/` | `nft_collect_events.py` → `nft_fetch_blocks.py` → `nft_mint_sniping.py`, `nft_buy_displacement.py`, `nft_auction_overbid.py` → `nft_align.py` |
| 3.2 Mining liquidation attacks (L6, L7) | `mining/` | `liq_collect_events.py` → `liq_fetch_blocks.py` → `liq_health_factors.py` → `liq_oracle_displacement.py`, `liq_swap_funded_backrun.py` → `liq_align.py` |
| 3.3 Unified dataset | `dataset/` | `build_unified_dataset.py` |
| 3.4 Heuristic set and frequencies | `heuristics/` | `heuristic_definitions.py`, `activation_frequencies.py`, `frequencies_to_weights.py` |
| 3.4.2 Weight optimisation, Monte Carlo | `heuristics/` | `optimize_weights.py`, `monte_carlo.py` |
| 3.4.3 Mutual information | `heuristics/` | `mutual_information.py` |
| 4.1 RAG module | `rag/` | `router.py` (eight signals), `prompt_builder.py` (tiers 0-3), `knowledge_base/` |
| 4.2 Training windows | `windows/` | `builders.py`, `build_training_windows.py` |
| 4.3 Fine-tuning | `training/` | `train_qlora.py` (+ `loss.py`, `configs/training.yaml`) |
| 4.4.1 Agent | `agent/` | `agent.py` (log tool `log_tool.py`, guard rules `guard_rules.py`, role resolver `role_resolver.py`) |
| 4.4.2 Feedback loop | `agent/` | `feedback_loop.py` (auditor `auditor.py`, rules in `agent/rules/`); alarm review procedure and review-file fields: [`docs/REVIEW_PROCEDURE.md`](docs/REVIEW_PROCEDURE.md) |
| 4.4.3 Real-time pipeline | `agent/` | `realtime.py` (live), `realtime_replay.py` (recorded blocks) |
| 5.2 Manual verification | `validation/` | `sample_for_verification.py`, results `manual_verification_results.csv` |
| 5.2 / 6.2 Comparison with published detectors | `validation/` | `compare_bose.py`, `compare_qin.py` |
| 5.2 / 6.2.3 Comparison with ordinary activity | `validation/` | `compare_ordinary_activity.py` |
| 6.4 Model performance | `evaluation/` | `evaluate_model.py` |
| 6.5 Detection agent, evidence | `evaluation/` | `evaluate_agent.py`, `feedback_cycle_scores.py`, `evidence_metrics.py` |
| 6.5.4 Real-time performance | `evaluation/` | `realtime_benchmark.py` |
| 6.6 Ablations | `evaluation/` | `ablation_components.py`, `ablation_knowledge.py` |
| 6.7 Baselines | `evaluation/` | `baseline_frace.py`, `mcnemar.py` |
| Figures 6-22 | `figures/` | `collect_figure_data.py`, `make_figures.py` |

`paths.py` holds every file location (overridable through environment variables) and `common/` holds the
Ethereum RPC client and the recorded-RPC replay used by several stages. Settings are documented in `configs/`
(`training.yaml` is read by the training launcher; the other files list the constants used in the code).

## Setup

Tested environment (the one used for the paper): Windows 11, Python 3.14, PyTorch 2.13 (CUDA 13.0),
Transformers 5.14, PEFT 0.19, bitsandbytes 0.49, FlashAttention 2.8, scikit-learn 1.9, web3 7.16, on one
NVIDIA RTX A4500 (20 GB) with an Intel Xeon w3-2435 and 32 GB RAM.

```bash
python -m venv .venv
pip install -r requirements.txt
```

Copy `.env.example` to `.env` and set the variables you need (export them in your shell; the code reads the
process environment):

| Variable | Needed for |
|---|---|
| `ETH_RPC_URL` | archive-node JSON-RPC endpoint: block fetching, receipts, health factors, live detection, receipt caches |
| `ETH_LOGS_RPC_URL` | endpoint for `eth_getLogs` event scans (falls back to `ETH_RPC_URL`) |
| `HF_TOKEN` | access to the gated `meta-llama/Llama-3.2-3B-Instruct` base model on Hugging Face |
| `FRL_ADAPTER_DIR` | location of the LoRA adapter (default `models/adapter`) |
| `FRL_DATA_DIR`, `FRL_WORK_DIR`, `FRL_MODELS_DIR`, `FRL_BASE_MODEL` | optional overrides of the default locations |

Data and model files:

```bash
# training windows (in this repository)
python -c "import zipfile; zipfile.ZipFile('data/training_windows.zip').extractall('data')"
```

The mined attacks are on Zenodo: [10.5281/zenodo.24691756](https://doi.org/10.5281/zenodo.24691756). The LoRA adapter will be released on Zenodo (DOI to be added); put the adapter files in
`models/adapter/`. The trained role resolver is in `models/role_resolver/`.

Everything a run writes (mining outputs, model generations, receipt caches, results, figures) goes to `work/`,
which is not part of the repository.

## Reproducing the paper, stage by stage

The stages that query the chain need `ETH_RPC_URL` (and a lot of time: the mining scans took days). Stages
marked GPU need the base model and the adapter.

1. **Mining (Section 3.2)**
   ```bash
   python mining/nft_collect_events.py && python mining/nft_fetch_blocks.py
   python mining/nft_mint_sniping.py && python mining/nft_buy_displacement.py && python mining/nft_auction_overbid.py
   python mining/nft_align.py && python mining/nft_verify_aligned.py
   python mining/liq_collect_events.py && python mining/liq_fetch_blocks.py && python mining/liq_health_factors.py
   python mining/liq_oracle_displacement.py && python mining/liq_swap_funded_backrun.py
   python mining/liq_align.py && python mining/liq_verify_aligned.py
   ```
2. **Unified dataset (Section 3.3)**: put the classic-type file (`final_labeled_enriched_dataset_4_label1_token_transfers.json`)
   in `work/dataset/`, then `python dataset/build_unified_dataset.py all`.
3. **Heuristic analysis (Section 3.4)**, on the merged file before the L6/L7 de-duplication:
   ```bash
   python heuristics/activation_frequencies.py && python heuristics/frequencies_to_weights.py
   python heuristics/optimize_weights.py          # about 13.5 h; final run in heuristics/results/
   python heuristics/monte_carlo.py
   python heuristics/mutual_information.py
   ```
4. **Validation (Sections 5.2, 6.2)**: `python validation/sample_for_verification.py`, `python validation/compare_bose.py`,
   `python validation/compare_qin.py`, `python validation/compare_ordinary_activity.py all`.
5. **Training windows (Section 4.2)**: `python windows/build_training_windows.py --help` lists the steps in order
   (the result is `data/training_windows.zip`).
6. **Fine-tuning (Section 4.3, GPU)**: `python training/train_qlora.py`.
7. **Model evaluation (Section 6.4, GPU)**, one condition per run, for example
   `python evaluation/evaluate_model.py --adapter-dir models/adapter --conditions tier2 --out work/model_outputs/v23_tier2.json`
   (repeat for tier0, tier1, tier3 and corrupt2 as listed in `evaluation/ablation_knowledge.py`), then
   `python evaluation/ablation_knowledge.py`.
8. **Agent (Sections 4.4, 6.5)**: fetch the receipt caches once (`python evaluation/evaluate_agent.py fetch-test-receipts`,
   `fetch-val-receipts`, `fetch-benign-liq`), then `python evaluation/evaluate_agent.py all`,
   `python evaluation/feedback_cycle_scores.py`, `python evaluation/evidence_metrics.py all`,
   `python evaluation/ablation_components.py --base-raw <base-model generations>`.
   To classify your own windows: `python agent/agent.py --windows my_windows.jsonl`.
9. **Feedback loop (Section 4.4.2)**: `python agent/feedback_loop.py --help`.
10. **Real-time (Sections 4.4.3, 6.5.4, GPU)**: `python evaluation/realtime_benchmark.py --help` gives the replay and
    live commands and the metric steps.
11. **Baselines (Section 6.7)**: `python evaluation/baseline_frace.py all`.
12. **Figures**: `python figures/collect_figure_data.py && python figures/make_figures.py` (the shipped
    `figures/data/` already holds the values of the reported run).

## Data and models

| Item | Where |
|---|---|
| Training windows (15,361 windows, splits, labels, role targets, knowledge tiers) | `data/training_windows.zip` (this repository), described in `data/README.md` |
| Split assignment (IDs only) | `windows/splits/` |
| Manual verification results | `validation/manual_verification_results.csv` |
| Knowledge base, learned rule texts | `rag/knowledge_base/` |
| Guard rules (22 final, 8 replay) | `agent/rules/` |
| Final heuristic weights and analysis reports | `heuristics/results/` |
| Role resolver | `models/role_resolver/` |
| LoRA adapter (checkpoint 1,200) | Zenodo: [DOI to be added] |
| Mined attacks of the five new types (11,389 entries) | Zenodo: [10.5281/zenodo.24691756](https://doi.org/10.5281/zenodo.24691756) |
| Classic types L0-L2 | not redistributed: from Torres et al. and Zhang et al., merged by `dataset/build_unified_dataset.py` |

## Responsible use

The labels describe on-chain behaviour, not intent, and should not be used to accuse individual addresses.

## Licence

* **Code:** MIT (`LICENSE`).
* **Data** (training windows, splits, verification results, knowledge base, heuristic results, unified dataset on
  Zenodo): CC BY 4.0 (`DATA_LICENSE.md`).
* **Fine-tuned adapter** (Zenodo): a derivative of Llama 3.2, distributed under the Llama 3.2 Community License
  and its Acceptable Use Policy. Built with Llama.
* The labels of the classic types (displacement, insertion, suppression) build on the datasets of Torres et al.
  (USENIX Security 2021) and Zhang et al. (2023); please cite them as well.
