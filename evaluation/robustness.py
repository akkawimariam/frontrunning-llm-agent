"""Robustness of the test accuracy to two groups of test windows (Sections 4.2.2 and 6.5; CPU).

  shared      test windows that share at least one transaction with a training window (360)
  equal gas   buy-displacement test windows whose attacker and victim pay the same gas price (74,
              results/scores/equal_gas_test_windows.json)
usage: python evaluation/robustness.py   -> work/results/robustness.json"""
import sys as _sys, pathlib as _pl  # repository bootstrap: put paths.py and all section folders on sys.path
_sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / 'paths.py').exists())))
import paths as _paths; _paths.add_to_sys_path()
import json
import scoring as S

C = S.Ctx("test"); R = S.final_rules()
for k in ("tier3", "tier3_texts", "deployed"):
    C.load(k, S.OUTPUTS / f"test_{k}.jsonl")
SYS = {"model alone": C.run("tier3", logtool=False, roles_from="none"), "final agent, evaluation path": C.run("tier3_texts", rules=R),
       "final agent, deployed path": C.run("deployed", rules=R)}
train = {S._h(t.get("hash")) for w in json.load(open(_paths.TRAIN_FILE, encoding="utf-8")) for t in w["transactions"]} - {None, ""}
ALL = list(C.ids)
shared = {i for i in ALL if {S._h(t.get("hash")) for t in C.win[i]["transactions"]} & train}
equal = set(json.load(open(_paths.STORED_SCORES / "equal_gas_test_windows.json"))["window_ids"])
out = {}
for name, drop in (("all test windows", set()), (f"without the {len(shared)} sharing a transaction with training", shared),
                   (f"without the {len(equal)} equal-gas buy displacements", equal), ("without both", shared | equal)):
    C.ids = [i for i in ALL if i not in drop]
    out[name] = {"n": len(C.ids), **{k: {m: v for m, v in C.label_scores(p).items() if m in ("correct", "accuracy", "macro_f1", "attack_recall", "false_alarms")}
                                     for k, p in SYS.items()}}
    print(f"{name:60s} n={len(C.ids)}", {k: round(100 * out[name][k]["accuracy"], 2) for k in SYS}, flush=True)
json.dump(out, open(_paths.RESULTS / "robustness.json", "w"), indent=1)
