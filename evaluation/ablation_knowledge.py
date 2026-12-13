"""Knowledge ablation (Section 6.6.2, Figs. 17 and 18) and choice of the deployed tier (validation).

Scores the fine-tuned model's generations under each forced knowledge condition (tiers 0-3 on validation and test, the
wrong-label condition on test), with exact McNemar tests between all conditions, and the router's coverage of the true class
on the test windows. Model labels only: no log tool, no guard rules. An unparseable answer counts as wrong and as no alarm.

The generations (results/model_outputs) were produced on the GPU by evaluation/evaluate_model.py, one condition per run, with
--conditions tier0 | tier1 | tier2 | tier3 | corrupt2 (corrupt2 = tier-2 knowledge of the most confusable wrong class).

usage: python evaluation/ablation_knowledge.py [--raw-dir results/model_outputs]   -> work/results/ablation_knowledge.json
"""
import sys as _sys, pathlib as _pl  # repository bootstrap: put paths.py and all section folders on sys.path
_sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / 'paths.py').exists())))
import paths as _paths; _paths.add_to_sys_path()

import argparse
import collections
import itertools
import json
from pathlib import Path

from mcnemar import mcnemar, load_raw

LABELS = ["0", "1", "2", "3", "4", "5", "6", "7", "benign"]
ATTACK = set(LABELS[:-1])
CONDITIONS = {"test": ["tier0", "tier1", "tier2", "tier3", "wrong_label"], "val": ["tier0", "tier1", "tier2", "tier3"]}


def score(true, pred):
    ids = sorted(true)
    f1 = {}
    for l in LABELS:
        tp = sum(true[i] == l and pred[i] == l for i in ids)
        fp = sum(true[i] != l and pred[i] == l for i in ids)
        fn = sum(true[i] == l and pred[i] != l for i in ids)
        pr = tp / (tp + fp) if tp + fp else 0.0
        rc = tp / (tp + fn) if tp + fn else 0.0
        f1[l] = 2 * pr * rc / (pr + rc) if pr + rc else 0.0
    benign = [i for i in ids if true[i] == "benign"]
    return {"windows": len(ids),
            "accuracy": sum(true[i] == pred[i] for i in ids) / len(ids),
            "macro_f1": sum(f1.values()) / len(f1),
            "f1_per_class": f1,
            "false_alarm_rate_benign": sum(pred[i] in ATTACK for i in benign) / len(benign),
            "unparseable_share": sum(pred[i] not in LABELS for i in ids) / len(ids)}


def router_coverage(test_file):
    """share of attack windows whose routed candidates include the true class (Section 6.6.2)."""
    import router
    rows = json.load(open(test_file, encoding="utf-8"))
    per = collections.defaultdict(lambda: [0, 0, 0])   # label -> [n, covered, no_signal]
    benign_routed = benign_n = no_signal_all = 0
    for w in rows:
        txs = [{k: v for k, v in t.items() if k != "role"} for t in (w.get("transactions") or [])]
        cands = [str(c) for c in (router.route(txs) or [])]
        lab = str(w["label"])
        no_signal_all += not cands
        if lab == "benign":
            benign_n += 1
            benign_routed += bool(cands)
            continue
        per[lab][0] += 1
        per[lab][1] += lab in cands
        per[lab][2] += not cands
    n_att = sum(v[0] for v in per.values())
    return {"attack_windows_true_class_routed": sum(v[1] for v in per.values()) / n_att,
            "per_class_true_class_routed": {l: v[1] / v[0] for l, v in sorted(per.items())},
            "per_class_no_signal": {l: v[2] / v[0] for l, v in sorted(per.items())},
            "test_windows_without_routing_signal": no_signal_all / len(rows),
            "benign_windows_routed_to_an_attack_class": benign_routed / benign_n}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw-dir", default=str(_paths.STORED_OUTPUTS))
    ap.add_argument("--test-file", default=str(_paths.TEST_FILE))
    ap.add_argument("--out", default=str(_paths.RESULTS / "ablation_knowledge.json"))
    a = ap.parse_args()
    out = {}
    for split, conds in CONDITIONS.items():
        runs = {c: load_raw(Path(a.raw_dir) / f"{split}_{c}.jsonl") for c in conds if (Path(a.raw_dir) / f"{split}_{c}.jsonl").exists()}
        o = out[split] = {"conditions": {c: score(*r) for c, r in runs.items()}, "mcnemar": {}}
        for x, y in itertools.combinations(runs, 2):
            o["mcnemar"][f"{x} vs {y}"] = mcnemar(runs[x][0], runs[x][1], runs[y][1])
        for c, s in o["conditions"].items():
            print(f"{split:5s}{c:12s} acc {100 * s['accuracy']:.2f} %  macro-F1 {s['macro_f1']:.3f}  "
                  f"false alarms {100 * s['false_alarm_rate_benign']:.1f} %  unparseable {100 * s['unparseable_share']:.2f} %")
        for k, v in o["mcnemar"].items():
            print(f"  McNemar {split} {k:22s} p = {v['p_value']:.3g}  ({v['only_first_correct']} vs {v['only_second_correct']})")
    if Path(a.test_file).exists():
        out["router"] = router_coverage(a.test_file)
    json.dump(out, open(a.out, "w", encoding="utf-8"), indent=1)
    if "router" in out:
        r = out["router"]
        print(f"router: true class routed {100 * r['attack_windows_true_class_routed']:.1f} % of attack windows; "
              f"no signal {100 * r['test_windows_without_routing_signal']:.1f} % of test windows; "
              f"benign routed {100 * r['benign_windows_routed_to_an_attack_class']:.1f} %")


if __name__ == "__main__":
    main()
