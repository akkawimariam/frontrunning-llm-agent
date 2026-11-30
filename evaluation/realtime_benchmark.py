"""Real-time performance (Sections 5.3 and 6.5.4, Table 7, Fig. 18).

A block counts as processed once all its windows have a final decision; detection time runs from the moment the
block's data are available to the final decision on its last window, excluding node communication and window
construction.

Replay (recorded mainnet blocks released at their original timestamps; 20 periods x 59 blocks = 1,180 blocks,
recordings in work/recordings, made with agent/record_blocks.py):
  python agent/realtime_replay.py --range c2_a --tips <59 tips> <FLAGS> --skip-covered --out work/realtime/fin3D_c2_a.jsonl
  (reference for alarm retention: the same without --skip-covered and with --no-pace -> fin3ref_<range>.jsonl)
Live (the live chain through ETH_RPC_URL, 22 rules, rule texts of the live cycles):
  GUARD_RULES=agent/rules/guard_rules.json CLEAN_LOOP_RULES=rag/knowledge_base/learned_rule_texts.json \
  python agent/realtime.py --range recent_a --tips 0 <FLAGS> --skip-covered --live --minutes 240 --out work/realtime/live_final.jsonl
FLAGS = --early-digit --prose-label --spec --fast-argmax --lcp --quote --compile --skip-overlimit --metrics --policy fifo --warm
(the replay benchmark ran the replay agent: 8 rules + replay rule texts, the realtime_replay.py defaults)

Metrics:
  replay      per-range and pooled block metrics, alarm retention vs every-window run  -> FINAL3_METRICS.json/.md
  live        per-block CSV and replay-protocol metrics of the live run                -> live_final_per_block.csv, live_final_stats.json
  summary     detection time per block / window / transaction, resource use, published figure of Varun et al.
  drift       detection time over the live run (first vs last sixth, 50-block rolling mean)       (Fig. 18)
  accuracy-run    GPU: final fast pipeline on the test windows        (94.4 % vs 94.3 % reference)
  accuracy-score  score it against the reference system (McNemar)
usage: python evaluation/realtime_benchmark.py <step> [args]
"""
import sys as _sys, pathlib as _pl  # repository bootstrap: put paths.py and all section folders on sys.path
_sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / 'paths.py').exists())))
import paths as _paths; _paths.add_to_sys_path()

from run_step import dispatch

E = "evaluation/"
R = str(_paths.REALTIME)
STEPS = {
    "replay": (E + "realtime_replay_metrics.py", [], True, ""),
    "live": (E + "realtime_live_metrics.py", [R, R, R + "/live_final_window_build_offline.csv"], True, ""),
    "summary": (E + "realtime_summary.py", [], True, ""),
    "drift": (E + "realtime_drift.py", [], True, ""),
    "accuracy-run": (E + "realtime_accuracy_run.py", [], False, "GPU"),
    "accuracy-score": (E + "realtime_accuracy_score.py", [], False, ""),
}

if __name__ == "__main__":
    dispatch(STEPS, __doc__)
