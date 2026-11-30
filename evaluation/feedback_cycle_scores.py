"""Test accuracy and false alarms over the feedback cycles (Section 6.5.1, Fig. 15).

For every replay cycle (1-5) and live cycle (1-6) the guard rules in effect during that cycle are applied to the
model's saved test generations (basis A) after the log tool, with the same code as evaluation/agent_test_scores.py:
  replay cycle k: replay rules with added_after_cycle < k        (agent/rules/guard_rules_replay.json)
  live cycle k:   the 8 replay rules + live rules LV<j> with j < k (agent/rules/guard_rules.json)
plus the final rule set (22 rules) after the last live cycle. An unparseable answer counts as wrong and no alarm.

usage: python evaluation/feedback_cycle_scores.py   -> work/results/feedback_cycle_scores.json
"""
import sys as _sys, pathlib as _pl  # repository bootstrap: put paths.py and all section folders on sys.path
_sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / 'paths.py').exists())))
import paths as _paths; _paths.add_to_sys_path()

import json
import re

import log_tool
import guard_rules as guard

ATTACK = {str(i) for i in range(8)}


def main():
    test = {w["window_id"]: w for w in json.load(open(_paths.TEST_FILE, encoding="utf-8"))}
    strip = lambda w: {"transactions": [{k: v for k, v in t.items() if k != "role"} for t in w["transactions"]]}
    rec = log_tool.load_cache([_paths.TEST_RECEIPTS])
    base = {r["window_id"]: (str(r["true"]), str(r["pred"])) for r in map(json.loads, open(_paths.V23_TEST_TIER2, encoding="utf-8"))}
    ids = sorted(base)
    after_log = {}
    for i in ids:
        p = base[i][1]
        if p in ("6", "7"):
            p = log_tool.decide(test[i], rec)[0] or p
        after_log[i] = p
    replay_rules = json.load(open(_paths.GUARD_RULES_REPLAY, encoding="utf-8"))
    final_rules = json.load(open(_paths.GUARD_RULES_FINAL, encoding="utf-8"))
    live_cycle = lambda r: int(re.match(r"LV(\d+)", r["id"]).group(1)) if str(r["id"]).startswith("LV") else 0

    def score(rules):
        pred = {i: (guard.apply(strip(test[i]), after_log[i], rules)[0] if rules else after_log[i]) for i in ids}
        ben = [i for i in ids if base[i][0] == "benign"]
        return {"rules": len(rules), "accuracy": sum(base[i][0] == pred[i] for i in ids) / len(ids),
                "false_alarms_benign": sum(pred[i] in ATTACK for i in ben), "benign_windows": len(ben),
                "false_alarm_rate": sum(pred[i] in ATTACK for i in ben) / len(ben)}

    out = {"replay": {}, "live": {}}
    for k in range(1, 6):
        out["replay"][k] = score([r for r in replay_rules if int(r.get("added_after_cycle", 0)) < k])
    for k in range(1, 7):
        out["live"][k] = score([r for r in final_rules if live_cycle(r) < k])
    out["final"] = score(final_rules)
    json.dump(out, open(_paths.RESULTS / "feedback_cycle_scores.json", "w", encoding="utf-8"), indent=1)
    for loop in ("replay", "live"):
        for k, s in out[loop].items():
            print(f"{loop:6s} cycle {k}: {s['rules']:2d} rules  acc {100 * s['accuracy']:.2f} %  false alarms {s['false_alarms_benign']} "
                  f"({100 * s['false_alarm_rate']:.1f} %)")
    s = out["final"]
    print(f"final         {s['rules']:2d} rules  acc {100 * s['accuracy']:.2f} %  false alarms {100 * s['false_alarm_rate']:.1f} %")


if __name__ == "__main__":
    main()
