"""Deployed path (fast path, Section 4.4.3) against the evaluation path on the same windows (CPU; Table 5, Section 6.5.2).

Model labels of evaluation/deployed_path_run.py -> log tool -> 21 guard rules -> final label; roles from the resolver.
On validation the deployed path was accepted only if accuracy and attack recall stayed within 0.3 points of the evaluation path;
it was then run once on the test windows.
usage: python evaluation/deployed_path_scores.py   -> work/results/deployed_path_scores.json"""
import sys as _sys, pathlib as _pl  # repository bootstrap: put paths.py and all section folders on sys.path
_sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / 'paths.py').exists())))
import paths as _paths; _paths.add_to_sys_path()
import json
import scoring as S

R = S.final_rules(); res = {}
for split in ("val", "test"):
    C = S.Ctx(split)
    C.load("evaluation", S.OUTPUTS / f"{split}_tier3_texts.jsonl"); C.load("deployed", S.OUTPUTS / f"{split}_deployed.jsonl")
    E, D = (C.run(k, logtool=True, rules=R, roles_from="resolver") for k in ("evaluation", "deployed"))
    se, sd = C.label_scores(E), C.label_scores(D)
    res[split] = {"evaluation_path": se, "deployed_path": {**sd, **C.evidence(D), **C.bootstrap(D)},
                  "deployed_model_only": C.label_scores({i: (C.SRC["deployed"][i][1], {}) for i in C.ids}),
                  "same_final_label": sum(E[i][0] == D[i][0] for i in C.ids), "n": len(C.ids), "mcnemar": C.mcnemar(E, D)}
    if split == "val":
        res[split]["accepted"] = all(sd[k] >= se[k] - 0.003 - 1e-12 for k in ("accuracy", "attack_recall"))
    print(split, f"evaluation {100 * se['accuracy']:.2f} %  deployed {100 * sd['accuracy']:.2f} %  recall {sd['attack_recall']:.3f} "
          f"FA {100 * sd['false_alarm_rate']:.1f} %  McNemar p {res[split]['mcnemar']['p_value']:.2g}", flush=True)
json.dump(res, open(_paths.RESULTS / "deployed_path_scores.json", "w"), indent=1)
