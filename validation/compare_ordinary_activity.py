"""Comparison of each mined class with ordinary activity of the same kind (Sections 5.2 and 6.2.3, Fig. 7).

Each step runs one original analysis script on the mining outputs (work/mining/...), the stored block caches
(work/mining/*/s2_blocks_output) and, where noted, an archive node (ETH_RPC_URL). Results go to work/validation.

  l3      mint sniping: gas ratio vs the project's other minters, first mint in block, victims    (Fig. 7)
  l4      buy displacement: cross-block / equal-gas groups vs ordinary buyers, attacker recurrence (Fig. 7)
  l5      auction overbid: exact minimum raise, later-block follow-up, win rate, concentration      (Fig. 7)
  l6l7_race   both liquidation classes: gap to the preceding price update, failed competing attempts
  l6l7_gas    gas ratio vs comparable liquidations preceded by a price update                       (Fig. 7)
  l7_payments direct payments to the block's fee recipient (needs ETH_RPC_URL)
  l7_mechanism   relevant update before the liquidation, swap buys the debt asset, flash loans
  l7_price_sources  price source of each asset at the previous block (needs ETH_RPC_URL)
  l7_price_trace    does the protocol's price read touch a pool traded earlier in the transaction (ETH_RPC_URL)
Chain checks of the verification sample (Section 6.2.1):
  l3_supply     supply check of the 65 sampled mint-sniping pairs (check_uncertain + check_confirmed_l3)
  l7_cause      what made each of the 65 sampled swap-funded back-runs liquidatable

usage: python validation/compare_ordinary_activity.py all | <step>
"""
import sys as _sys, pathlib as _pl  # repository bootstrap: put paths.py and all section folders on sys.path
_sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / 'paths.py').exists())))
import paths as _paths; _paths.add_to_sys_path()

from run_step import dispatch

O = "validation/ordinary/"
C = "validation/chain_checks/"
STEPS = {
    "l3": (O + "l3_control_group.py", [], True, ""),
    "l4": (O + "l4_relaxed_vs_strict.py", [], True, ""),
    "l5": (O + "l5_control_group.py", [], True, ""),
    "l6l7_race": (O + "l6_l7_race_signatures.py", [], True, ""),
    "l6l7_gas": (O + "l6_l7_vs_other_liquidations.py", [], True, ""),
    "l7_payments": (O + "l7_coinbase_payment.py", [], True, "RPC"),
    "l7_mechanism": (O + "l7_mechanism.py", [], True, "needs l7_cause first"),
    "l7_price_sources": (O + "l7_price_sources.py", [], True, "RPC"),
    "l7_price_trace": (O + "l7_price_read_trace.py", [], True, "RPC"),
    "l3_supply_uncertain": (C + "check_uncertain.py", [], False, "RPC"),
    "l3_supply_confirmed": (C + "check_confirmed_l3.py", [], False, "RPC"),
    "l7_rule": (C + "l7_detector_rule.py", [], False, "receipts of the 65 sampled L7 cases"),
    "l7_cause": (C + "l7_liquidatable_cause.py", [], False, "RPC"),
}

if __name__ == "__main__":
    _paths.ensure(_paths.VALIDATION)
    dispatch(STEPS, __doc__)
