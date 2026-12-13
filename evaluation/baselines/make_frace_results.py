"""FRACE results against the model alone and the final agent (Section 6.7, Table 9, Fig. 19; CPU).

Inputs: per-seed test predictions of train_frace.py (results/frace/frace_{v1,v2}_runs.json, or work/results/baselines after a
new training) and the stored generations of the model (results/model_outputs). v1 = window features, nine classes, 2,280 test
windows. v2 = labelled roles supplied, eight attack classes, 1,909 attack windows. Mean and sample standard deviation over
seeds 0-4; exact McNemar test for every seed, largest p reported.
usage: python evaluation/baselines/make_frace_results.py   -> work/results/frace_results.json
"""
import sys as _sys, pathlib as _pl  # repository bootstrap: put paths.py and all section folders on sys.path
_sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / 'paths.py').exists())))
import paths as _paths; _paths.add_to_sys_path()
import json
import numpy as np
import scoring as S

C = S.Ctx("test"); R = S.final_rules()
for k in ("tier3", "tier3_texts", "deployed"):
    C.load(k, S.OUTPUTS / f"test_{k}.jsonl")
SYS = {"model alone": C.run("tier3", logtool=False, roles_from="none"), "final agent, evaluation path": C.run("tier3_texts", rules=R),
       "final agent, deployed path": C.run("deployed", rules=R)}
ALL = list(C.ids); stat = lambda x: {"mean": float(np.mean(x)), "std": float(np.std(x, ddof=1))}
out = {}
for v in ("v1", "v2"):
    f = _paths.RESULTS / "baselines" / f"frace_{v}_runs.json"
    runs = json.load(open(f if f.exists() else _paths.STORED / "frace" / f.name))["runs"]
    C.ids = ALL if v == "v1" else [i for i in ALL if C.TRUE[i] != "benign"]
    P = {s: {i: (r["test_pred"][i], {}) for i in C.ids} for s, r in runs.items()}
    if v == "v1":
        sc = {s: C.label_scores(p) for s, p in P.items()}
        frace = {m: stat([x[m] for x in sc.values()]) for m in ("accuracy", "macro_f1", "attack_recall", "false_alarm_rate")}
        frace["f1"] = {l: stat([x["f1"][l] for x in sc.values()]) for l in S.LABELS}
        systems = {k: {m: C.label_scores(p)[m] for m in ("accuracy", "macro_f1", "attack_recall", "false_alarm_rate", "f1")} for k, p in SYS.items()}
    else:
        acc = lambda p: sum(p[i][0] == C.TRUE[i] for i in C.ids) / len(C.ids)
        frace = {"accuracy": stat([acc(p) for p in P.values()])}; systems = {k: {"accuracy": acc(p)} for k, p in SYS.items()}
    mc = {k: {s: C.mcnemar(p, P[s]) for s in P} for k, p in SYS.items()}
    out[v] = {"n": len(C.ids), "seeds": len(P), "frace": frace, "systems": systems,
              "mcnemar": {k: {"largest_p": max(x["p_value"] for x in m.values()), "smallest_p": min(x["p_value"] for x in m.values()), "by_seed": m} for k, m in mc.items()}}
    print(v, f"FRACE {100 * frace['accuracy']['mean']:.1f} +- {100 * frace['accuracy']['std']:.1f} %", {k: round(100 * s["accuracy"], 2) for k, s in systems.items()},
          {k: f"p <= {m['largest_p']:.2g}" for k, m in out[v]["mcnemar"].items()}, flush=True)
json.dump(out, open(_paths.RESULTS / "frace_results.json", "w"), indent=1)
