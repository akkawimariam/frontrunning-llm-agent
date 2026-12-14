# Alarm review procedure (feedback loop, Section 4.4.2)

This note describes how the published alarms of the feedback loop were judged, in the replay cycles
(`agent/feedback/replay_cycle_review.py`, cycle state in `FEEDBACK_REPLAY`) and in the
live cycles (`agent/feedback/live_cycle_review.py`, cycle state in `FEEDBACK_LIVE`).
It also documents the review files these scripts write, which are stored unchanged in `results/feedback_records/`.

## Procedure

Grouping, auditing and the exclusion of obvious mistakes were automatic. Only the published alarms that passed the
auditor in each cycle were reviewed by hand.

1. **Windows.** Windows are built and grouped automatically (`windows/builders.py`). In the live cycles they are
   rebuilt from the recorded node responses with the same builder and settings as the live run.
2. **Auditor (automatic).** Every published alarm is checked by the fixed, rule-based auditor (`agent/auditor.py`,
   `judge`). The auditor returns `veto`, `pass` or `abstain`. A `veto` means the window lacks a pattern its class
   requires, and the alarm counts as a confirmed mistake.
3. **Manual review (first author).** According to the first author (Mariam Akkawi), during each replay and live
   cycle she reviewed by hand the published alarms that passed the auditor (`pass` or `abstain`), that is, the
   non-vetoed alarms in that cycle's review list. She was the only reviewer and applied the class definitions and
   the fixed per-class checklist listed below.
4. **Checklist script (consistency check).** The same per-class checklist is implemented in
   `agent/review_checklist.py`. It returns `mistake`, `consistent` or `unclear`.
   The author reports that she ran it on the reviewed alarms as a consistency check of her verdicts and that the
   two agreed.

**What is recorded.** The per-alarm verdicts in the repository's review files are the output of the auditor and
of `review_checklist.py`, not a separate manual record. The author's working notes from the manual review were not
retained after the agreement check, so the agreement itself cannot be reproduced from the files.

## The fixed per-class checklist

These are the questions `review_checklist.review` answers. The role resolver names the transactions. An alarm is a
`mistake` as soon as one check fails, and `unclear` when the data a check needs are missing.

- **All of L0, L3, L4, L5:** an attacker and a victim transaction can be named; they come from different senders;
  the attacker comes before the victim (for L5, the attacker's bid comes after the victim's).
- **L0 displacement:** the attacker pays a strictly higher gas price than the victim; the two are not both ordinary
  public-router swaps; the victim reverted, or it shares a calldata argument or a token with the attacker.
- **L1 insertion:** front, victim and back transactions can be named, in one block, in the order front < victim <
  back; front and back come from the same sender or call the same non-router contract; the front leg is not an ordinary public-router call; the victim and the
  back leg trade a token of the front leg (`unclear` if token transfers are missing).
- **L2 suppression:** at least two transactions in the window each burn a large amount of gas, using nearly all of
  their gas limit; these transactions all come from one sender or all call one contract.
- **L3 mint sniping and L4 buy displacement:** attacker and victim call the same contract and function; the
  attacker pays at least the victim's gas price; for L4, the victim does not call a token-swap router or aggregator.
- **L5 auction reactive overbid:** attacker and victim are both `createBid` calls; the overbid comes after the
  victim's bid.
- **L6 oracle displacement and L7 swap-funded back-run:** an attacker transaction can be named; its receipt emits a
  lending-protocol liquidation event (`unclear` without a receipt); for L6, an oracle-update transaction is named
  in the window.

### Replay cycles (1-5)

`replay_cycle_review.py <k>` runs the auditor on every published alarm of cycle *k*. Vetoed alarms are confirmed
mistakes. Alarms with `pass` or `abstain` form the review list. The file `cycle<k>_review.jsonl` stores the
auditor result only. The outcome of the review of that list is summarised, per class and pattern, in the
`source_mistakes` text of the candidate rules (`cand_cycle<k>.json`) and in `archive/superseded/feedback_replay_tier2/rule_decisions.jsonl`. No per-alarm
review verdict is stored for the replay cycles. The replay cycles (4-5 Oct 2026) ran before `review_checklist.py`
was written (9 Oct 2026), so no checklist-script verdicts were recorded for them.

### Live cycles (1-6)

`live_cycle_review.py <k>` runs at the end of live cycle *k*. For every published
alarm it runs the auditor, and for alarms the auditor does not veto it runs `review_checklist.review`. It names the
transactions with the role resolver and uses the receipts recorded during the run. The per-alarm result is
written to `lv<k>_review.jsonl`, and the per-cycle counts are written to `lv<k>_summary.json` and `lv_metrics.jsonl`
(the counts of the original cycles are in `archive/superseded/feedback_live_tier2/`).

### Live alarm rates of the final agent (Section 6.5.2)

The live rates in the paper come from `evaluation/live_alarm_rates.py`. The 6,099 checked windows of the six live cycles were
rebuilt and classified again with the deployed agent (tier 3, 6 rule texts), which raises 1,126 alarms before the guard rules.
Every alarm that stays published under a rule set (none, the 8 replay rules, all 21 rules) is judged by the auditor, where a veto is
a mistake, and otherwise by `review_checklist.py`. Without guard rules, 1,114 of the 1,126 alarms are mistakes and 12 are consistent
with their class. These verdicts are the output of the two scripts; no manual per-alarm verdicts are stored for this run.
Aggregated result: `results/scores/live_alarm_rates.json`. The 26 alarms that the final agent publishes (12 consistent, 14 mistakes)
are listed one by one, with the named transactions and the reason, in `results/scores/live_alarms_final_script_verdicts.csv`.

### Decisions on rules and texts

The decisions that define the final agent were made on training and validation data for all candidates of all cycles
(`agent/feedback/decide_rules.py`, `agent/feedback/gate_rule_texts.py`; results in
`results/feedback_records/rule_decisions_validation.json` and `results/gate/gate_decisions.json`). They replace the decisions taken
while the cycles ran, whose notes (`rule_decisions.jsonl`, `cycle<k>_summary.json`, now in `archive/superseded/`) also contain
test-set scores.

### Check of the checklist on labelled windows

`evaluation/validate_review_checklist.py val` judges labelled attacks under their true label and counts how many the
checklist calls mistakes (`results/scores/review_checklist_val.json`):

| Split | Attacks called mistakes | Highest class |
|---|---|---|
| Validation | 82 of 1,918 (4.3 %) | suppression, 17.6 % |

The validation windows were checked in December 2026, after the cycles; the checklist itself was not changed. The check made before
the first live cycle used the test windows and is archived (`archive/superseded/checklist_test_windows/`).

## Data dictionary

### `lv<k>_review.jsonl` (live cycles; one row per published alarm)

| Field | Meaning |
|---|---|
| `i` | index of the alarm in the cycle's feedback log (`lv<k>_feedback_log.jsonl`) and in `lv<k>_fbwindows.jsonl` |
| `label` | published label (after the log tool and the guard rules) |
| `model_label` | label emitted by the model |
| `auditor` | auditor result: `veto`, `pass` or `abstain` (`agent/auditor.py`) |
| `auditor_reason` | the auditor's reason text |
| `review` | checklist-script result: `mistake`, `consistent` or `unclear` (`agent/review_checklist.py`) |
| `review_reason` | the checklist script's reason text |
| `verdict` | final verdict built by `live_cycle_review.py`: `mistake` if `auditor` is `veto`, otherwise the value of `review` |
| `why` | the auditor's reason if vetoed, otherwise `review_reason` |
| `roles` | transactions named by the role resolver for `label` (`attacker_tx`, `victim_tx`, `profit_tx`, `oracle_tx`, `attacker_tx_all`) |
| `tx_hashes` | hashes of the window's transactions |

`unclear` means the data the checklist needs (for example token transfers or a receipt) are missing. Unclear
alarms are not counted as mistakes.

### `cycle<k>_review.jsonl` (replay cycles; one row per published alarm)

| Field | Meaning |
|---|---|
| `range`, `idx` | recorded block range and window index of the alarm |
| `family` | window builder family |
| `label` | published label (after the log tool and the guard rules) |
| `model_label` | label emitted by the model |
| `verdict` | **auditor result only**: `veto`, `pass` or `abstain` |
| `why` | the auditor's reason text |
| `roles` | transactions named by the model |

These files hold no review verdict. The review of the `pass` and `abstain` alarms is summarised in the
`source_mistakes` notes of `cand_cycle<k>.json`.

The review files are kept exactly as the scripts wrote them. They are not edited after the cycle.
