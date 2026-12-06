# Alarm review procedure (feedback loop, Section 4.4.2)

This note describes how the published alarms of the feedback loop were judged, in the replay cycles
(`agent/feedback/replay_cycle_review.py`, cycle state in `FEEDBACK_REPLAY`, originally `loop_v3/`) and in the
live cycles (`agent/feedback/live_cycle_review.py`, cycle state in `FEEDBACK_LIVE`, originally `loop_live/`).
It also documents the review files these scripts write.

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
   `agent/review_checklist.py` (originally `review_standard.py`). It returns `mistake`, `consistent` or `unclear`.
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
`source_mistakes` text of the candidate rules (`cand_cycle<k>.json`) and in `rule_decisions.jsonl`. No per-alarm
review verdict is stored for the replay cycles. The replay cycles (4-5 Oct 2026) ran before `review_checklist.py`
was written (9 Oct 2026), so no checklist-script verdicts were recorded for them.

### Live cycles (1-6)

`live_cycle_review.py <k>` (originally `lv_post.py`) runs at the end of live cycle *k*. For every published
alarm it runs the auditor, and for alarms the auditor does not veto it runs `review_checklist.review`. It names the
transactions with the role resolver and uses the receipts recorded during the run. The per-alarm result is
written to `lv<k>_review.jsonl`, and the per-cycle counts are written to `lv<k>_summary.json` and `lv_metrics.jsonl`.

### Pooled live alarm rates (Section 6.5)

The pooled figures over all 2,480 raw live alarms were computed on 19 Oct 2026 by the auditor plus
`review_checklist.py`, through `evaluation/live_alarm_rates.py` (originally `ablation/live_alarm_check.py`), not by
manual review. The script takes all recorded raw alarms of the six cycles (6,099 windows), not only the published
ones, and applies three rule sets: none, the 8 replay rules and the final 22 rules. It judges every alarm that stays
published in the same way as `live_cycle_review.py`: an auditor veto is a mistake, otherwise the alarm gets the
checklist script's verdict. Without guard rules, the 2,480 alarms split into 1,411 auditor vetoes and 1,069
checklist verdicts (991 mistake, 67 consistent, 11 unclear). The script writes `live_alarm_check.json`.

The checklist was validated on labelled test windows before the first live cycle
(`evaluation/validate_review_checklist.py`). It calls 4.6 % of real attacks mistakes when they are judged under
their true label.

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
