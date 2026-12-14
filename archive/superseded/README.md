# Superseded records (not used in the paper)

Nothing in this folder is used for a number in the paper. The files are the unchanged outputs of the original runs.

* `feedback_replay_tier2/`, `feedback_live_tier2/`: scores, counts and accept/reject notes written while the 5 replay and 6 live
  feedback cycles ran (October 2026). Those cycles used knowledge tier 2, and their acceptance notes (`rule_decisions.jsonl`,
  `cycle<k>_summary.json`) include scores on test windows. The acceptance of every candidate was decided again with the
  final configuration (tier 3) on training and validation windows: `results/feedback_records/rule_decisions_validation.json` and
  `results/gate/gate_decisions.json`. The live rates of the final agent are in `results/scores/live_alarm_rates.json`.
* `checklist_test_windows/`: the check of the review checklist made before the first live cycle (October 2026), on labelled test
  windows. It was repeated on the validation windows with the same checklist afterwards (December 2026), and that result is the one
  to use: `results/scores/review_checklist_val.json`.

The candidate rules and the per-alarm review files of the same cycles stay in `results/feedback_records/`, because the final rules
were selected from those candidates. The earlier 100-block timed replay was never part of this repository; the replay in the paper
covers 1,199 blocks (`results/realtime/`).
