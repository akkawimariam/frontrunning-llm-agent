# Detecting Front-Running and Related Transaction-Ordering Attacks on Ethereum with Large Language Models: A Retrieval-Augmented Real-Time Agent

Code and data for the paper of the same title. Five patterns of transaction-ordering competition, three on NFT markets
(mint sniping, buy displacement, auction overbid) and two on lending liquidations (oracle displacement, swap-funded
back-run), are defined with transparent heuristics and mined from Ethereum mainnet. Together with the three classic
front-running types (displacement, insertion, suppression) they form a unified dataset of 212,605 labelled entries.
The heuristics of all eight classes are optimised, validated and analysed, and the results form a tiered knowledge base.
Llama-3.2-3B-Instruct is fine-tuned with QLoRA to classify windows of real transactions into the eight classes and
benign activity, with that knowledge retrieved into the prompt. The model runs inside an agent that checks its alarms
with an on-chain log tool and with 21 guard rules learned from its own confirmed mistakes, names the transactions behind
each label with a role resolver, and keeps pace with live blocks.

For brevity, all eight classes are called attack classes, without implying that a victim was harmed.

| Main result (2,280 test windows unless noted) | Value |
|---|---|
| Accuracy, model alone / final agent (evaluation path) / final agent (deployed path) | 91.71 % / 95.57 % / 95.31 % |
| False alarms on benign windows, same systems | 17.3 % / 4.0 % / 3.8 % |
| Live run, 1,199 blocks: mean decision time / blocks decided within 12 s | 7.9 s / 94.7 % |
| Timed replay of the same 1,199 blocks: mean decision time / blocks decided within 12 s | 6.0 s / 99.3 % |

**Citation** (the journal reference will follow on publication)

```bibtex
@unpublished{akkawi_frontrunning_llm_agent,
  title   = {Detecting Front-Running and Related Transaction-Ordering Attacks on Ethereum with Large Language Models: A Retrieval-Augmented Real-Time Agent},
  author  = {Akkawi, Mariam and Mershad, Khaleel},
  note    = {Preprint},
  year    = {2026}
}

@misc{akkawi2026mined,
  title     = {Mined front-running attacks on Ethereum: {NFT} and lending liquidation types ({L3}--{L7})},
  author    = {Akkawi, Mariam and Mershad, Khaleel},
  publisher = {Zenodo},
  year      = {2026},
  doi       = {10.5281/zenodo.24691756},
  note      = {[dataset]}
}
```

## Paper sections and code

| Paper section | Folder | Entry script |
|---|---|---|
| 3.3 Mining NFT patterns (L3-L5) | `mining/` | `nft_collect_events.py` → `nft_fetch_blocks.py` → `nft_mint_sniping.py`, `nft_buy_displacement.py`, `nft_auction_overbid.py` → `nft_align.py` |
| 3.4 Mining liquidation patterns (L6, L7) | `mining/` | `liq_collect_events.py` → `liq_fetch_blocks.py` → `liq_health_factors.py` → `liq_oracle_displacement.py`, `liq_swap_funded_backrun.py` → `liq_align.py` |
| 3.5 Dataset construction | `dataset/` | `build_unified_dataset.py` |
| 3.6.1 Heuristic set and frequencies | `heuristics/` | `heuristic_definitions.py`, `activation_frequencies.py`, `frequencies_to_weights.py` |
| 3.6.2 Weight optimisation, Monte Carlo | `heuristics/` | `optimize_weights.py`, `monte_carlo.py` |
| 3.6.3 Mutual information | `heuristics/` | `mutual_information.py` |
| 4.1 RAG module | `rag/` | `router.py` (eight signals), `prompt_builder.py` (tiers 0-3), `knowledge_base/` |
| 4.2 Training windows | `windows/` | `builders.py`, `build_training_windows.py` |
| 4.3 Fine-tuning | `training/` | `train_qlora.py` (+ `loss.py`, `configs/training.yaml`) |
| 4.4.1 Agent | `agent/` | `agent.py` (log tool `log_tool.py`, guard rules `guard_rules.py`, role resolver `role_resolver.py`) |
| 4.4.2 Guard rules and feedback loop | `agent/` | `feedback_loop.py` (auditor `auditor.py`, rule decisions `feedback/decide_rules.py`, text gate `feedback/gate_rule_texts.py`, rules in `agent/rules/`); review procedure: [`docs/REVIEW_PROCEDURE.md`](docs/REVIEW_PROCEDURE.md) |
| 4.4.3 Real-time pipeline | `agent/` | `realtime.py` |
| 5.2, 6.2.1 Manual verification | `validation/` | `sample_for_verification.py`, results `manual_verification_results.csv` |
| 5.2, 6.2.2 Comparison with published detectors | `validation/` | `compare_bose.py`, `compare_qin.py` (Table 4) |
| 5.2, 6.2.3 Comparison with ordinary activity | `validation/` | `compare_ordinary_activity.py` (Fig. 7) |
| 6.4 Model performance | `evaluation/` | `evaluate_model.py` |
| 6.5.1, 6.5.2 Feedback loop, detection accuracy | `evaluation/` | `agent_scores.py` (Table 5, Figs. 13, 14), `deployed_path_scores.py`, `robustness.py`, `live_alarm_rates.py` |
| 6.5.3 Evidence quality | `evaluation/` | `evidence_metrics.py` (Table 6, Fig. 12), `evaluate_resolver.py` |
| 6.5.4 Real-time performance | `evaluation/` | `realtime_benchmark.py` (Table 7, Fig. 15) |
| 6.6.1 Component ablation | `evaluation/` | `agent_scores.py` (Table 8, Fig. 16) |
| 6.6.2 Knowledge ablation | `evaluation/` | `ablation_knowledge.py` (Figs. 17, 18) |
| 6.7 Comparison with FRACE | `evaluation/` | `baseline_frace.py` (Table 9, Fig. 19), `mcnemar.py` |
| Figures 6-19 | `figures/` | `collect_figure_data.py`, `make_figures.py` |
| Stored outputs and scores of the reported runs | `results/` | [`results/README.md`](results/README.md): which file holds which table or figure |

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

The mined cases are on Zenodo: [10.5281/zenodo.24691756](https://doi.org/10.5281/zenodo.24691756). The LoRA adapter is not
part of this repository or of the Zenodo record: `training/train_qlora.py` trains it from the released windows; put the
adapter files in `models/adapter/`. Without it, Tables 5-9 can still be recomputed from the stored outputs in
`results/`. The trained role resolver is in `models/role_resolver/`.

Everything a run writes (mining outputs, model generations, receipt caches, results, figures) goes to `work/`,
which is not part of the repository.

## Reproducing the paper, stage by stage

The stages that query the chain need `ETH_RPC_URL` (and a lot of time: the mining scans took days). Stages
marked GPU need the base model and the adapter.

1. **Mining (Sections 3.3, 3.4)**
   ```bash
   python mining/nft_collect_events.py && python mining/nft_fetch_blocks.py
   python mining/nft_mint_sniping.py && python mining/nft_buy_displacement.py && python mining/nft_auction_overbid.py
   python mining/nft_align.py && python mining/nft_verify_aligned.py
   python mining/liq_collect_events.py && python mining/liq_fetch_blocks.py && python mining/liq_health_factors.py
   python mining/liq_oracle_displacement.py && python mining/liq_swap_funded_backrun.py
   python mining/liq_align.py && python mining/liq_verify_aligned.py
   ```
2. **Unified dataset (Section 3.5)**: put the classic-type file (`final_labeled_enriched_dataset_4_label1_token_transfers.json`)
   in `work/dataset/`, then `python dataset/build_unified_dataset.py all`.
3. **Heuristic analysis (Section 3.6)**, on the merged file before the L6/L7 de-duplication:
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
   `python evaluation/evaluate_model.py --adapter-dir models/adapter --conditions tier3 --out work/model_outputs/v23_tier3.json`
   (the conditions are listed in `evaluation/ablation_knowledge.py`).
8. **Agent and ablations (Sections 6.4 to 6.6, CPU)**: the model generations of the reported runs are in `results/model_outputs/`, so
   `python evaluation/evaluate_agent.py all` recomputes Tables 5, 6 and 8 and the values of Figs. 12-14 and 16-18 without a GPU.
   The deployed path is generated with `python evaluation/deployed_path_run.py` (GPU).
   To classify your own windows: `python agent/agent.py --windows my_windows.jsonl` (GPU).
9. **Feedback loop (Section 4.4.2)**: `python agent/feedback_loop.py` lists the steps; `decide-rules` repeats the decisions on all
   candidate rules from the training and validation windows (CPU), `gate-texts` those on the rule texts (GPU).
10. **Real-time (Sections 4.4.3, 6.5.4, GPU)**: `python evaluation/realtime_benchmark.py` gives the live and timed-replay
    commands; `python evaluation/realtime_benchmark.py summary` recomputes Table 7 from the stored per-block tables (CPU).
11. **FRACE (Section 6.7)**: `python evaluation/baseline_frace.py all`; `... results` rescoring only, from the stored predictions.
12. **Figures**: `python figures/collect_figure_data.py && python figures/make_figures.py` (the shipped
    `figures/data/` already holds the values of the reported run).

## Data and models

| Item | Where |
|---|---|
| Training windows (15,361 windows, splits, labels, role targets, knowledge tiers) | `data/training_windows.zip` (this repository), described in `data/README.md` |
| Split assignment (IDs only) | `windows/splits/` |
| Manual verification results | `validation/manual_verification_results.csv` |
| Knowledge base, 6 retained rule texts | `rag/knowledge_base/` |
| Guard rules (21 accepted: 8 replay, 13 live) | `agent/rules/` |
| Candidate rules and texts, their decisions, per-alarm review verdicts | `results/feedback_records/` |
| Model generations, receipts, scores and per-block timing of the reported runs | `results/` |
| Superseded records of the original feedback cycles (tier 2, test-based acceptance) | `archive/superseded/`: not used in the paper |
| Final heuristic weights and analysis reports | `heuristics/results/` |
| Role resolver | `models/role_resolver/` |
| LoRA adapter (checkpoint 1,200) | not included; trained with `training/train_qlora.py` from the released windows |
| Cases of the five new patterns (11,389 entries) | Zenodo: [10.5281/zenodo.24691756](https://doi.org/10.5281/zenodo.24691756) |
| Classic types L0-L2 | not redistributed: from Torres et al. and Zhang et al., merged by `dataset/build_unified_dataset.py` |

## Responsible use

The labels describe on-chain behaviour, not intent, and should not be used to accuse individual addresses.

## Licence

* **Code:** MIT (`LICENSE`).
* **Data** (training windows, splits, verification results, knowledge base, heuristic results, stored results, mined cases on
  Zenodo): CC BY 4.0 (`DATA_LICENSE.md`).
* **Fine-tuned adapter** (not included): any adapter trained with this code is a derivative of Llama 3.2, under the Llama 3.2 Community License
  and its Acceptable Use Policy. Built with Llama.
* The labels of the classic types (displacement, insertion, suppression) build on the datasets of Torres et al.
  (USENIX Security 2021) and Zhang et al. (2023); please cite them as well.
