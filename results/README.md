# Stored results

Outputs of the reported runs. All scores can be recomputed from them on the CPU (`python evaluation/evaluate_agent.py all`).

| Paper | File | Script |
|---|---|---|
| Table 5, Fig. 13 | `scores/agent_scores_{test,val}.json`, `scores/deployed_path_scores.json` | `evaluation/agent_scores.py`, `deployed_path_scores.py` |
| Table 6, Fig. 12 | `scores/evidence_metrics.json` | `evaluation/evidence_metrics.py` |
| Table 7, Fig. 15 | `realtime/{live,replay}_per_block.csv`, `realtime/*_breakdown.json`, `scores/realtime_summary.json` | `evaluation/realtime_benchmark.py summary` |
| Table 8, Figs. 14 and 16 | `scores/agent_scores_{test,val}.json` | `evaluation/agent_scores.py` |
| Table 9, Fig. 19 | `frace/`, `scores/frace_results.json` | `evaluation/baselines/make_frace_results.py` |
| Figs. 17 and 18, router coverage | `scores/ablation_knowledge.json` | `evaluation/ablation_knowledge.py` |
| Section 6.5.2, live alarm rates | `scores/live_alarm_rates.json`; the 26 alarms of the final agent one by one: `scores/live_alarms_final_script_verdicts.csv` (verdicts of the auditor and the checklist script); `scores/live_alarms_final_review_ai_draft.csv`: draft review of the same alarms prepared by an AI assistant, **not yet checked by the author** and not used in the paper | `evaluation/live_alarm_rates.py` |
| Section 6.5.2, without shared-transaction windows | `scores/robustness.json` | `evaluation/robustness.py` |
| Review checklist on labelled validation windows | `scores/review_checklist_val.json` | `evaluation/validate_review_checklist.py` |
| Tables S7 and S8 | `feedback_records/rule_decisions_validation.json`, `gate/gate_decisions.json` | `agent/feedback/decide_rules.py`, `gate_rule_texts.py` |

`python evaluation/check_paper_numbers.py` compares these files with the numbers printed in the paper.

McNemar tests of the final agent (`mcnemar_label` in `scores/agent_scores_test.json`): against the model with the 6 rule texts
p = 4.2e-13, against the model without rule texts (the "model alone" of Table 5) p = 3.9e-14.

## Folders

* `model_outputs/`: model answers, one JSON object per window (`window_id`, `true`, `pred`, `generated`). `test_*` and `val_*` are the
  labelled windows; `tier0`-`tier3` the knowledge tiers without rule texts, `tier3_texts` tier 3 with the 6 rule texts,
  `wrong_label` the knowledge of the most easily confused class, `base_tier3` the untuned base model, `deployed` the deployed path.
  `live_cycles_deployed.jsonl` holds the answers on the 6,099 live windows; live windows have no labels, and its
  `"true": "benign"` is only a placeholder.
* `receipts/`: transaction receipts (status, log addresses and topics) used by the log tool on the labelled windows.
* `gate/`: the runs that decided which rule texts are kept (225 validation windows, ids in `windows/splits/val_subset_225_ids.txt`).
* `feedback_records/`: candidates and per-alarm verdicts of the 5 replay and 6 live cycles, unchanged since the cycles ran. The
  counts and acceptance notes written during the cycles are superseded and not included. Field descriptions and what the verdicts are: `docs/REVIEW_PROCEDURE.md`. The cycles ran with knowledge tier 2; the
  accepted rules were decided afterwards at tier 3 on training and validation data.
* `realtime/`: per-block timing and resource use of the live run and of the timed replay (1,199 blocks from block 26,612,458).
* `scores/`: the scored results listed above.
