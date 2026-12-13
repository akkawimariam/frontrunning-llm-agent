"""Evaluation of the model and the agent (Sections 6.4 to 6.6): one entry point for the scoring steps.

All scoring steps run on the CPU from the stored generations in results/model_outputs with the log-tool, guard-rule and role
resolver code of the agent; unparseable answers count as wrong and as no alarm. Outputs go to work/results; the values of the
reported run are in results/scores. Receipt caches are shipped in results/receipts (fetch-* rebuilds them, ETH_RPC_URL).

  scores      Table 5 (model alone, replay agent, final agent; validation and test), Table 8, Figs. 13, 14 and 16, McNemar tests
  deployed    deployed path: Table 5 row, agreement and McNemar test against the evaluation path, role naming
  evidence    Table 6 and the confusion matrix of Fig. 12
  robustness  without the 360 test windows that share a transaction with a training window; equal-gas buy displacement
  knowledge   Figs. 17 and 18, tier choice on validation, router coverage
  checklist   share of labelled attacks that the fixed review checklist calls mistakes (argument val or test)
  live-rates  published alarms and mistakes per 1,000 live windows, no rules / 8 / 21 rules (needs the rebuilt live windows)
  fetch-test-receipts | fetch-val-receipts | fetch-benign-liq      receipts for the log tool (RPC)

usage: python evaluation/evaluate_agent.py all | <step> [args]     (all = scores, deployed, evidence, robustness, knowledge)
"""
import sys as _sys, pathlib as _pl  # repository bootstrap: put paths.py and all section folders on sys.path
_sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / 'paths.py').exists())))
import paths as _paths; _paths.add_to_sys_path()

from run_step import dispatch

E = "evaluation/"
STEPS = {
    "fetch-test-receipts": (E + "receipts/fetch_test_receipts.py", [], False, "RPC"),
    "fetch-val-receipts": (E + "receipts/fetch_val_receipts.py", [], False, "RPC"),
    "fetch-benign-liq": (E + "receipts/fetch_benign_liq_receipts.py", [], False, "RPC"),
    "scores": (E + "agent_scores.py", ["all"], True, "Tables 5 and 8, Figs. 13, 14, 16"),
    "deployed": (E + "deployed_path_scores.py", [], True, "Table 5, deployed path"),
    "evidence": (E + "evidence_metrics.py", [], True, "Table 6, Fig. 12"),
    "robustness": (E + "robustness.py", [], True, "shared-transaction and equal-gas windows"),
    "knowledge": (E + "ablation_knowledge.py", [], True, "Figs. 17 and 18"),
    "checklist": (E + "validate_review_checklist.py", [], False, "review checklist on labelled windows"),
    "live-rates": (E + "live_alarm_rates.py", [], False, "live alarm rates per 1,000 windows"),
}

if __name__ == "__main__":
    dispatch(STEPS, __doc__)
