"""Evidence metrics (Table 6) and confusion matrix of the model alone (Fig. 12) on the test windows (CPU).

Two systems: "model alone" (tier 3, roles = the model's own fields) and "full pipeline" (tier 3 + rule texts, log tool,
21 guard rules, roles = role resolver), each scored on its FINAL label with the roles it names:
  fabricated_hash   named role hash not in the window / all named hashes
  invented_role     label right, the class or case has no such role, a hash named anyway / such role slots
  wrong_story       final label a wrong attack class and victim, profit or oracle still named / such windows
  strict / valid    label right: named = transaction of the window's case (attacker: any attacker leg) / strict, or the same role
                    in another mined case of the class
  contradiction     the explanation asserts a role that the answer's own field leaves empty; a property of the model's complete
                    answer, computed by evaluation/trust_metrics.py (results/scores/trust_*.json)
usage: python evaluation/evidence_metrics.py   -> work/results/evidence_metrics.json"""
import sys as _sys, pathlib as _pl  # repository bootstrap: put paths.py and all section folders on sys.path
_sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / 'paths.py').exists())))
import paths as _paths; _paths.add_to_sys_path()
import collections, json, re
import scoring as S
from evaluate_resolver import valid
from target_format import extract_first_json_object

RAW = {"tier3": S.OUTPUTS / "test_tier3.jsonl", "tier3_texts": S.OUTPUTS / "test_tier3_texts.jsonl"}
TRUST = {"tier3": _paths.STORED_SCORES / "trust_test_tier3.json", "tier3_texts": _paths.STORED_SCORES / "trust_test_tier3_texts.json"}
C = S.Ctx("test")
GEN = {}
for k, p in RAW.items():
    C.load(k, p)
    GEN[k] = {r["window_id"]: r.get("generated") or "" for r in map(json.loads, open(p, encoding="utf-8"))}
rules = S.final_rules()
CONF = {"model alone": dict(src="tier3", logtool=False, rules=None, roles_from="none"),
        "full pipeline": dict(src="tier3_texts", logtool=True, rules=rules, roles_from="resolver")}
HX = re.compile(r"0x[0-9a-fA-F]{64}")
L = list(S.LABELS)
res = {"note": __doc__, "rows": {}}
for name, cfg in CONF.items():
    pred = C.run(**cfg)
    ls = C.label_scores(pred)
    cm = [[sum(C.TRUE[i] == g and pred[i][0] == q for i in C.ids) for q in L + ["invalid"]] for g in L]
    E = collections.Counter(); per_role = {r: collections.Counter() for r in S.ROLES}
    for i in C.ids:
        p, named = pred[i]; w = C.win[i]; t = C.TRUE[i]
        if p not in S.ROLES_BY_LABEL:
            continue
        hs = {S._h(x.get("hash")) for x in w["transactions"]}
        cited = {k: v for k, v in named.items() if v and k in S.ROLES}
        E["cited"] += len(cited); E["fab"] += sum(v not in hs for v in cited.values())
        if p != t:
            E["wrong_attack"] += 1; E["wrong_story"] += any(named.get(k) for k in ("victim_tx", "profit_tx", "oracle_tx"))
            continue
        g, gall = S._gold(w)
        for k in S.ROLES:
            gk = S._h(g.get(k)); v = named.get(k)
            if gk:
                s = (v in gall) if k == "attacker_tx" else (v == gk)
                per_role[k]["n"] += 1; per_role[k]["strict"] += s; per_role[k]["valid"] += s or (v is not None and valid(t, k, v))
            elif k != "attacker_tx":
                E["slots"] += 1; E["invented"] += v is not None
        parsed, _ = extract_first_json_object(GEN[cfg["src"]][i])
        e = parsed.get("explanation") if isinstance(parsed, dict) and isinstance(parsed.get("explanation"), str) else ""
        q = [h.lower() for h in HX.findall(e) if h.lower() in hs]
        if q:
            E["quoting"] += 1; E["q_not_named"] += any(h not in cited.values() for h in q)
    fr = lambda a, b: {"rate": E[a] / E[b] if E[b] else None, "k": E[a], "n": E[b]}
    tr = json.load(open(TRUST[cfg["src"]]))["clean"]["ALL"]
    pooled = {x: sum(per_role[r][x] for r in S.ROLES) for x in ("n", "strict", "valid")}
    res["rows"][name] = {
        "config": {k: (v if k != "rules" else (None if v is None else len(v))) for k, v in cfg.items()},
        "correct": ls["correct"], "accuracy": ls["accuracy"], "macro_f1": ls["macro_f1"],
        "precision": ls["precision"], "recall": ls["recall"], "f1": ls["f1"],
        "support": {l: sum(C.TRUE[i] == l for i in C.ids) for l in L},
        "confusion_labels": L + ["invalid"], "confusion_gold_rows": cm,
        "attack": {k: ls[k] for k in ("attack_precision", "attack_recall", "detection_F1", "TP", "FN", "FP", "TN", "false_alarm_rate")},
        "evidence": {"fabricated_hash": fr("fab", "cited"), "invented_role": fr("invented", "slots"),
                     "wrong_story": fr("wrong_story", "wrong_attack"),
                     "expl_quoted_hash_not_named": fr("q_not_named", "quoting"),
                     "role_naming": {r: {"n": c["n"], "strict": c["strict"] / c["n"] if c["n"] else None,
                                         "valid": c["valid"] / c["n"] if c["n"] else None} for r, c in per_role.items()},
                     "role_naming_pooled": {"n": pooled["n"], "strict": pooled["strict"] / pooled["n"], "valid": pooled["valid"] / pooled["n"]},
                     "model_text_contradiction (trust_metrics, model labels)": tr["expl_contradiction"],
                     "model_text_fabricated_hash (trust_metrics, model fields, model labels)": tr["fabricated_hash"],
                     "model_text_invented_role (trust_metrics)": tr["invented_role"],
                     "model_text_wrong_story (trust_metrics, denominator = all wrong labels)": tr["wrong_story"]}}
json.dump(res, open(_paths.RESULTS / "evidence_metrics.json", "w"), indent=1)

# readable text
out = []
for name, r in res["rows"].items():
    out.append(f"== {name} {r['config']}  correct {r['correct']}/2280  acc {r['accuracy']:.4f}  macroF1 {r['macro_f1']:.4f}")
    out.append("label   sup     P      R      F1")
    for l in L:
        out.append(f"{l:7s} {r['support'][l]:4d}  {r['precision'][l]:.4f} {r['recall'][l]:.4f} {r['f1'][l]:.4f}")
    out.append("confusion (rows gold, cols pred): " + " ".join(f"{c:>6s}" for c in r["confusion_labels"]))
    for l, row in zip(L, r["confusion_gold_rows"]):
        out.append(f"  {l:7s}" + " ".join(f"{c:6d}" for c in row))
    a = r["attack"]
    out.append(f"attack P {a['attack_precision']:.4f}  R {a['attack_recall']:.4f}  F1 {a['detection_F1']:.4f}  TP {a['TP']} FN {a['FN']} FP {a['FP']} TN {a['TN']}  FA {a['false_alarm_rate']:.4f}")
    ev = r["evidence"]
    for k in ("fabricated_hash", "invented_role", "wrong_story", "expl_quoted_hash_not_named"):
        v = ev[k]; out.append(f"  {k:28s} {v['rate']:.4f} ({v['k']}/{v['n']})" if v["rate"] is not None else f"  {k}: n/a")
    for ro, v in ev["role_naming"].items():
        out.append(f"  {ro:12s} strict {v['strict']:.4f} valid {v['valid']:.4f} (n={v['n']})")
    p = ev["role_naming_pooled"]; out.append(f"  pooled       strict {p['strict']:.4f} valid {p['valid']:.4f} (n={p['n']})")
    for k in [k for k in ev if k.startswith("model_text")]:
        v = ev[k]; out.append(f"  {k}: {v['rate']:.4f} ({v['k']}/{v['n']})")
print("\n".join(out))
