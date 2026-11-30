"""Feedback loop (Section 4.4.2): confirmed mistakes -> guard rules (+ rule texts), without retraining.

One cycle = run the frozen agent on 1,000 unseen windows -> the fixed auditor vetoes alarms that lack a pattern
their class requires (confirmed mistakes), the remaining alarms are reviewed -> recurring mistake patterns become
candidate rules -> a rule is accepted only if it vetoes <= 2 % of the labelled attacks of its class (train, val and
test, roles removed) and does not lower test accuracy -> its text goes into the knowledge base only if accuracy on
the fixed 225-window test subset stays >= 0.92. Accepted rules take effect from the next cycle.

Replay loop (recorded mainnet blocks, work/recordings; five cycles, state in work/feedback/replay):
  python agent/feedback_loop.py replay init
  python agent/feedback_loop.py replay run    <k> <ranges> [--start 1100]   cycle 1: s9,s10,s11,s12  2: s13..s16
                                                                             3: s17..s20  4: s21..s24  5: s9..s12 --start 1350
  python agent/feedback_loop.py replay review <k>                    auditor + metrics -> cycle<k>_summary/review
  python agent/feedback_loop.py replay check  <candidates.json>      2 % veto cap + test non-degradation
  python agent/feedback_loop.py replay gate   <k> <rule_texts.json>  225-window gate -> rag_rules.json if >= 0.92
Live loop (the live chain; six cycles, state in work/feedback/live):
  python agent/feedback_loop.py live init                            lv_rules_0 = 8 replay rules, lv_rag_0 = replay texts
  python agent/feedback_loop.py live run    <k>                      agent/realtime.py --live until 1,000 windows
  python agent/feedback_loop.py live review <k>                      auditor + fixed review checklist (role resolver)
  python agent/feedback_loop.py live check  <k> <candidates.json>    2 % veto cap + test non-degradation
  python agent/feedback_loop.py live gate   <k> <rule_texts.json>    225-window gate -> lv_rag_<k>.json
After the six live cycles lv_rules_5.json / lv_rag_5.json are the released agent/rules/guard_rules.json and
rag/knowledge_base/learned_rule_texts.json. Candidate rules and the human review are written by the analyst.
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
                  "--skip-overlimit", "--metrics", "--policy", "fifo", "--warm", "--skip-covered"]
GATE_MIN = 0.92


def _gate(texts, out_json, keep_to, fallback):
    """rule-text gate: tier-2 accuracy of the frozen model on the 225-window test subset with the candidate texts."""
    run("evaluation/evaluate_model.py", "--adapter-dir", str(_paths.ADAPTER), "--test-file", str(_paths.TEST_SUBSET_225),
        "--conditions", "tier2", "--token-budget", "16000", "--max-batch", "8", "--out", str(out_json),
        env={"CLEAN_LOOP_RULES": str(texts), "CLEAN_LOOP_EXAMPLES": str(_paths.RULE_EXAMPLES_EMPTY)})
    acc = json.load(open(out_json, encoding="utf-8"))["tier2"]["accuracy"]
    keep = acc >= GATE_MIN
    src = texts if keep else fallback
    if str(src) != str(keep_to):
        shutil.copy(src, keep_to)
    print(f"GATE accuracy={acc:.4f} -> {'KEPT' if keep else 'NOT KEPT (previous texts kept)'} -> {keep_to}")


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
    elif cmd == "check":
        run("agent/feedback/check_rule.py", args[0], env={"GUARD_RULES": str(RP / "guard_rules.json")})
    elif cmd == "gate":
        k, texts = args[0], args[1]
        _gate(texts, RP / f"std225_before_cycle{int(k) + 1}.json", RP / "rag_rules.json", RP / "rag_rules.json")
    else:
        raise SystemExit(__doc__)


def live(cmd, args):
    if cmd == "init":
        shutil.copy(_paths.GUARD_RULES_REPLAY, LV / "lv_rules_0.json")
        shutil.copy(_paths.RULE_TEXTS_REPLAY, LV / "lv_rag_0.json")
        print(f"lv_rules_0.json (8 replay rules) and lv_rag_0.json in {LV}")
    elif cmd == "run":
        k = int(args[0])
        env = {"GUARD_RULES": str(LV / f"lv_rules_{k - 1}.json"), "CLEAN_LOOP_RULES": str(LV / f"lv_rag_{k - 1}.json"),
               "CLEAN_LOOP_EXAMPLES": str(_paths.RULE_EXAMPLES_EMPTY)}
        run("agent/realtime.py", "--range", "recent_a", "--tips", "0", *REALTIME_FLAGS, "--live", "--minutes", "60",
            "--max-windows", "1000", "--out", str(_paths.REALTIME / f"lv{k}.jsonl"), env=env)
    elif cmd == "review":
        run("agent/feedback/live_cycle_review.py", args[0])
    elif cmd == "check":
        run("agent/feedback/live_rules_eval.py", args[0], args[1])
    elif cmd == "gate":
        k, texts = int(args[0]), args[1]
        _gate(texts, LV / f"std225_lv{k}.json", LV / f"lv_rag_{k}.json", LV / f"lv_rag_{k - 1}.json")
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    if len(sys.argv) < 3 or sys.argv[1] not in ("replay", "live"):
        print(__doc__)
        sys.exit(0 if len(sys.argv) > 1 and sys.argv[1] in ("-h", "--help") else 1)
    (replay if sys.argv[1] == "replay" else live)(sys.argv[2], sys.argv[3:])
