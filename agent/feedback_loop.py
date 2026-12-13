"""Feedback loop (Section 4.4.2): confirmed mistakes -> guard rules (+ rule texts), without changing the model's weights.

One cycle = run the agent on unseen windows (about 1,000) with the rules learned so far -> the fixed auditor vetoes alarms that
lack a pattern their class requires (confirmed mistakes), the published alarms it does not veto are reviewed against the fixed
checklist -> recurring mistake patterns become candidate rules, each for one class. A candidate is accepted only if it vetoes at
most 2 % of the labelled attacks of its class in the training and in the validation split and does not lower validation accuracy.
A rule text is kept only if accuracy on the fixed 225-window validation subset does not fall below the highest accuracy reached
so far, starting at that of the model alone. Accepted rules and texts take effect from the next cycle. Test windows take no part.

Replay cycles (recorded mainnet blocks, work/recordings; state in work/feedback/replay):
  python agent/feedback_loop.py replay init
  python agent/feedback_loop.py replay run    <k> <ranges> [--start 1100]
  python agent/feedback_loop.py replay review <k>                    auditor + metrics -> cycle<k>_summary/review
Live cycles (the live chain; state in work/feedback/live):
  python agent/feedback_loop.py live init                            lv_rules_0 = 8 replay rules, lv_rag_0 = rule texts
  python agent/feedback_loop.py live run    <k>                      agent/realtime.py --live until 1,000 windows
  python agent/feedback_loop.py live review <k>                      auditor + review checklist script (role resolver)
Decisions over all cycles (training and validation data only):
  python agent/feedback_loop.py decide-rules                         agent/feedback/decide_rules.py -> the 21 accepted rules
  python agent/feedback_loop.py gate-texts                           agent/feedback/gate_rule_texts.py -> the 6 retained texts (GPU)
Candidate rules are written by the analyst from the confirmed mistakes. The recorded candidates, review files and decisions are in
results/feedback_records (described in results/README.md).
"""
import sys as _sys, pathlib as _pl  # repository bootstrap: put paths.py and all section folders on sys.path
_sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / 'paths.py').exists())))
import paths as _paths; _paths.add_to_sys_path()

import json
import shutil
import sys

from run_step import run

RP, LV = _paths.FEEDBACK_REPLAY, _paths.FEEDBACK_LIVE
REALTIME_FLAGS = ["--early-digit", "--prose-label", "--spec", "--fast-argmax", "--lcp", "--quote", "--compile",
                  "--skip-overlimit", "--metrics", "--policy", "fifo", "--warm", "--skip-covered", "--tier", "3",
                  "--example-store", str(_paths.EXAMPLE_STORE), "--latency-fixes", "--max-prefixes", "8", "--split-examples"]


def replay(cmd, args):
    if cmd == "init":
        for f in ("guard_rules.json", "rag_rules.json"):
            (RP / f).write_text("[]", encoding="utf-8")
        print(f"empty rule set and rule texts in {RP}")
    elif cmd == "run":
        k, ranges = args[0], args[1]
        start = args[args.index("--start") + 1] if "--start" in args else "1100"
        texts = RP / "rag_rules.json"
        env = {"GUARD_RULES": str(RP / "guard_rules.json"), "CLEAN_LOOP_EXAMPLES": str(_paths.RULE_EXAMPLES_EMPTY)}
        if texts.exists() and json.loads(texts.read_text(encoding="utf-8") or "[]"):
            env["CLEAN_LOOP_RULES"] = str(texts)
        run("agent/feedback/replay_cycle_run.py", "--adapter-dir", str(_paths.ADAPTER), "--out", str(RP / f"cycle{k}_live.jsonl"),
            "--ranges", ranges, "--start", start, "--n-per-range", "250", env=env)
    elif cmd == "review":
        run("agent/feedback/replay_cycle_review.py", args[0], *args[1:], env={"GUARD_RULES": str(RP / "guard_rules.json")})
    else:
        raise SystemExit(__doc__)


def live(cmd, args):
    if cmd == "init":
        shutil.copy(_paths.GUARD_RULES_REPLAY, LV / "lv_rules_0.json")
        shutil.copy(_paths.RULE_TEXTS_FINAL, LV / "lv_rag_0.json")
        print(f"lv_rules_0.json (8 replay rules) and lv_rag_0.json in {LV}")
    elif cmd == "run":
        k = int(args[0])
        env = {"GUARD_RULES": str(LV / f"lv_rules_{k - 1}.json"), "CLEAN_LOOP_RULES": str(LV / f"lv_rag_{k - 1}.json"),
               "CLEAN_LOOP_EXAMPLES": str(_paths.RULE_EXAMPLES_EMPTY)}
        run("agent/realtime.py", "--range", "recent_a", "--tips", "0", *REALTIME_FLAGS, "--live", "--minutes", "60",
            "--max-windows", "1000", "--out", str(_paths.REALTIME / f"lv{k}.jsonl"), env=env)
    elif cmd == "review":
        run("agent/feedback/live_cycle_review.py", args[0])
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    if sys.argv[1:] == ["decide-rules"]:
        run("agent/feedback/decide_rules.py")
    elif sys.argv[1:] == ["gate-texts"]:
        run("agent/feedback/gate_rule_texts.py", "gate")
    elif len(sys.argv) >= 3 and sys.argv[1] in ("replay", "live"):
        (replay if sys.argv[1] == "replay" else live)(sys.argv[2], sys.argv[3:])
    else:
        raise SystemExit(__doc__)
