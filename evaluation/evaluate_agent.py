"""Detection performance of the model alone, the replay agent and the live agent (Section 6.5, Table 4).

All steps are CPU re-scoring of saved model generations (work/model_outputs) with the same log-tool and
guard-rule code as the agent; unparseable answers count as wrong and as no alarm. The log tool reads receipt
caches (work/receipts), built once with the fetch-* steps (ETH_RPC_URL).

  fetch-test-receipts   receipts of every transaction in the test windows predicted or labelled L6/L7
  fetch-val-receipts    receipts of the validation L6/L7 windows (veto checks of the L6/L7 rules)
  fetch-benign-liq      receipts of the benign liquidation-like windows (val + test)
  test        model alone / + log tool / + 8 replay rules / + 22 rules, bases A and B, McNemar  (Table 4)
              -> work/results/lv22_full_test_scores.json
  val         the same systems on the 2,290 validation windows; false alarms on the 337 benign windows other
              than the liquidation-like near-misses (validation windows decided no rule)  -> val_scores.json
  replay-final  the replay agent's final GPU run (basis B) and its McNemar tests           -> final_results.json
  live-rates  published alarms and confirmed mistakes per 1,000 live windows, no rules / 8 / 22 rules
              (needs the six live cycles in work/feedback/live and work/realtime)          -> live_alarm_rates.json
  checklist   share of real labelled attacks that the fixed live review checklist calls mistakes
Basis A = the model's original tier-2 test generations (paths.V23_TEST_TIER2): Table 4 and the ablation.
Basis B = the final replay run whose prompts contain the replay rule texts (paths.FINAL_REPLAY_TEST_TIER2).

usage: python evaluation/evaluate_agent.py <step>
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
    "test": (E + "agent_test_scores.py", [], True, "Table 4 (test)"),
    "val": (E + "agent_val_scores.py", [], True, "Table 4 (validation false alarms)"),
    "replay-final": (E + "agent_replay_final_scores.py", [], True, "replay agent, basis B"),
    "live-rates": (E + "live_alarm_rates.py", [], False, "live alarm rates per 1,000 windows"),
    "checklist": (E + "validate_review_checklist.py", [], False, "review checklist on labelled test data"),
}

if __name__ == "__main__":
    dispatch(STEPS, __doc__)
