"""Detection performance and component ablation from the stored model generations (CPU).

test  Table 5 (evaluation path), Table 8 (leave-one-out), Fig. 13 (per-class F1), Fig. 14 (test series per cycle),
      Fig. 16 (additive ablation), McNemar tests                           -> work/results/agent_scores_test.json
val   Table 5 (validation columns) and Fig. 14 (validation series)          -> work/results/agent_scores_val.json

Model generations (results/model_outputs, adapter checkpoint 1,200 unless noted):
  tier3        tier 3 without rule texts = the model alone       tier3_texts  tier 3 + the 6 retained rule texts
  tier0        no retrieved knowledge                            base         untuned base model at tier 3
Additive rows A0-A5: base + RAG | fine-tuned, no RAG | + RAG | + log tool | + role resolver | + feedback loop (full system).
Leave-one-out rows B*: the full system without one component. Without fine-tuning or RAG the prompt carries no rule texts.
Without the role resolver the 13 live rules that depend on it are dropped, which leaves the 8 replay rules.
Per-cycle series: the final rule texts stay in the prompt; only the accepted guard rules change from cycle to cycle.

usage: python evaluation/agent_scores.py [test|val|all]"""
import sys as _sys, pathlib as _pl  # repository bootstrap: put paths.py and all section folders on sys.path
_sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / 'paths.py').exists())))
import paths as _paths; _paths.add_to_sys_path()
import json
import scoring as S


def rows(C, conf, full):
    P, out = {}, {}
    for name, cfg in conf.items():
        P[name] = C.run(**cfg)
        out[name] = {"config": {k: (len(v or []) if k == "rules" else v) for k, v in cfg.items()},
                     **C.label_scores(P[name]), **C.evidence(P[name]), **C.bootstrap(P[name])}
        r = out[name]
        print(f"{name:48s} {r['correct']}/{r['n']} acc {100 * r['accuracy']:.2f} mF1 {r['macro_f1']:.3f} "
              f"FA {100 * r['false_alarm_rate']:.1f} recall {r['attack_recall']:.3f}", flush=True)
    return P, out


def test():
    C = S.Ctx("test"); R, REP = S.final_rules(), S.replay_rules()
    for k, f in {"tier0": "test_tier0", "tier3": "test_tier3", "tier3_texts": "test_tier3_texts", "base": "test_base_tier3"}.items():
        C.load(k, S.OUTPUTS / f"{f}.jsonl")
    c = lambda src, logtool, rules, roles: dict(src=src, logtool=logtool, rules=rules, roles_from=roles)
    FULL = "A5 + feedback loop (full system)"
    conf = {"A0 base model + RAG": c("base", False, None, "none"),
            "A1 fine-tuned, no RAG": c("tier0", False, None, "none"),
            "A2 + RAG (model alone)": c("tier3", False, None, "none"),
            "A3 + log tool": c("tier3", True, None, "none"),
            "A4 + role resolver": c("tier3", True, None, "resolver"),
            FULL: c("tier3_texts", True, R, "resolver"),
            "B - fine-tuning": c("base", True, R, "resolver"),
            "B - RAG": c("tier0", True, R, "resolver"),
            "B - log tool": c("tier3_texts", False, R, "resolver"),
            "B - role resolver": c("tier3_texts", True, REP, "model"),
            "B - rule texts": c("tier3", True, R, "resolver"),
            "B - guard rules": c("tier3_texts", True, None, "resolver"),
            "B - feedback loop (both)": c("tier3", True, None, "resolver"),
            "replay agent (8 rules)": c("tier3_texts", True, REP, "resolver"),
            "model with rule texts, alone": c("tier3_texts", False, None, "none")}
    P, out = rows(C, conf, FULL)
    ladder = [k for k in conf if k.startswith("A")]
    mc = {f"{y} vs {x}": C.mcnemar(P[x], P[y]) for x, y in zip(ladder, ladder[1:])}
    mc |= {f"{k} vs full": C.mcnemar(P[k], P[FULL]) for k in conf if not k.startswith("A")}
    mc["full vs model alone"] = C.mcnemar(P["A2 + RAG (model alone)"], P[FULL])
    res = {"split": "test", "n_rules": len(R), "replay_rule_ids": [r["id"] for r in REP], "rows": out, "mcnemar_label": mc,
           "mcnemar_attacker_named": {f"{y} vs {x}": C.mcnemar_attacker(P[x], P[y]) for x, y in zip(ladder, ladder[1:])},
           "per_cycle": C.per_cycle("tier3_texts", R)}
    json.dump(res, open(_paths.RESULTS / "agent_scores_test.json", "w"), indent=1)
    for k, v in mc.items():
        print(f"McNemar {k:60s} p = {v['p_value']:.3g}")


def val():
    C = S.Ctx("val"); R, REP = S.final_rules(), S.replay_rules()
    C.load("tier3", S.OUTPUTS / "val_tier3.jsonl"); C.load("tier3_texts", S.OUTPUTS / "val_tier3_texts.jsonl")
    c = lambda src, logtool, rules, roles: dict(src=src, logtool=logtool, rules=rules, roles_from=roles)
    conf = {"model alone": c("tier3", False, None, "none"), "replay agent (8 rules)": c("tier3_texts", True, REP, "resolver"),
            "final agent (21 rules)": c("tier3_texts", True, R, "resolver")}
    _, out = rows(C, conf, None)
    json.dump({"split": "val", "rows": out, "per_cycle": C.per_cycle("tier3_texts", R)},
              open(_paths.RESULTS / "agent_scores_val.json", "w"), indent=1)


if __name__ == "__main__":
    what = _sys.argv[1] if len(_sys.argv) > 1 else "all"
    if what not in ("test", "val", "all"):
        raise SystemExit(__doc__)
    for f in (val, test) if what == "all" else ({"test": test, "val": val}[what],):
        f()
