"""Component ablation on the 2,280 held-out test windows (CPU only, no model call).
Elements: fine-tuning, RAG (tier 2), log tool, role resolver, feedback loop (final 22 live rules, basis A = no rule
texts in the prompt). Re-scores saved v23 outputs with the same code as loop_live/lv22_full_test_scores.py
(log tool = l67_tool.decide on the test receipts; rules = guard.apply on role-stripped windows).

Rows (additive ladder A*, leave-one-out B*):
  A1  fine-tuned, no RAG (tier 0)                 A2  + RAG tier 2
  A3  + log tool                                  A4  + resolver (labels = A3; evidence from the resolver)
  A5  + 22 rules = FULL SYSTEM
  B2  full - RAG     (tier-0 outputs + log tool + resolver + 22 rules)
  B3  full - log tool
  B4a full - resolver: rules check the MODEL's own named transactions instead of the resolver's candidates
      (top-k candidates -> [model attacker]; victim-score rules -> pass iff the model named a victim in the window)
  B4b full - resolver: the 14 resolver-dependent rules dropped (= the 8 replay rules); evidence = model's own hashes
  B5  full - feedback loop (= A4)
  (A0 / B1, the untuned base model, need a GPU run -> base_model rows are added when its outputs exist)
Metrics: accuracy, macro-F1, F1 of L5/L6/L7, attack recall, false-alarm rate on benign (unparseable = no alarm),
invalid outputs, evidence on label-correct attack windows (attacker strict, all roles pooled strict, fabricated hash).
Statistics: exact McNemar (consecutive ladder steps; each leave-one-out row vs full), bootstrap 95 % CIs (2,000
resamples of the test windows) for accuracy, macro-F1 and the false-alarm rate.
usage: thesis_env python ablation_rescore.py [--base-raw <base model raw jsonl>]  -> ablation_results.json"""
import sys as _sys, pathlib as _pl  # repository bootstrap: put paths.py and all section folders on sys.path
_sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / 'paths.py').exists())))
import paths as _paths; _paths.add_to_sys_path()
import json, sys, math, re, argparse
from pathlib import Path
import numpy as np

HERE = _paths.RESULTS
import log_tool as l67_tool, guard_rules as guard, live_rules
from role_resolver import RoleResolver, ROLES_BY_LABEL, _gold, _h
from trust_metrics import _field

ap = argparse.ArgumentParser()
ap.add_argument("--base-raw", default=None, help="raw jsonl of the untuned base model (A0 / B1)")
args = ap.parse_args()

ROLES = ["attacker_tx", "victim_tx", "profit_tx", "oracle_tx"]
ATT = tuple(str(i) for i in range(8)); LABELS = ATT + ("benign",)
test = {w["window_id"]: w for w in json.load(open(_paths.TEST_FILE, encoding="utf-8"))}
strip = lambda w: {"transactions": [{k: v for k, v in t.items() if k != "role"} for t in w["transactions"]]}
rec = l67_tool.load_cache([_paths.TEST_RECEIPTS])
RULES8 = json.load(open(_paths.GUARD_RULES_REPLAY)); RULES22 = json.load(open(_paths.GUARD_RULES_FINAL))
rr = RoleResolver.load(_paths.ROLE_RESOLVER_PKL, _paths.ROLE_RESOLVER_PARAMS)


def load_outputs(path):
    """{window_id: (true, pred, model_roles)} ; model roles read from the full-length generated text with the same
    field extraction as trust_metrics.py (works on incomplete JSON too)."""
    out = {}
    for r in map(json.loads, open(path, encoding="utf-8")):
        gen = r.get("generated") or ""
        roles = {k: (v if v not in ("MISSING", "") else None) for k in ROLES for v in [_field(gen, k)]}
        out[r["window_id"]] = (str(r["true"]), str(r["pred"]), roles)
    return out


FT = _paths.MODEL_OUTPUTS / "full_length"
SRC = {"tier2": load_outputs(FT / "v23_tier2_full_raw.jsonl"), "tier0": load_outputs(FT / "v23_bare_tier0_full_raw.jsonl")}
if args.base_raw:
    SRC["base"] = load_outputs(Path(args.base_raw))
ids = sorted(SRC["tier2"]); TRUE = {i: SRC["tier2"][i][0] for i in ids}


# ---- resolver substitute for B4a: the model's own named transactions ----------------------------------------
class ModelRoles:
    """drop-in for live_rules._RR: returns the model's named hashes; attacker 'top-k' = the model's attacker only."""
    def __init__(self):
        self.cur = {}

    def resolve(self, w, lab, receipts=None, return_scores=False):
        hs = {_h(t.get("hash")) for t in w.get("transactions") or []}
        r = self.cur.get(frozenset(hs), {})
        out = {k: (r.get(k) if r.get(k) in hs else None) for k in ROLES}; out["attacker_tx_all"] = [out["attacker_tx"]] if out["attacker_tx"] else []
        if not return_scores:
            return out
        p = {out["attacker_tx"]: 1.0} if out["attacker_tx"] else {}
        sc = {"victim_tx": 1.0 if out["victim_tx"] else 0.0}
        return out, sc, p


MR = ModelRoles()
REAL_RR = None


def run(src, logtool=True, rules=None, roles_from="resolver"):
    """returns {wid: (final_label, named_roles)} for one configuration."""
    global REAL_RR
    if roles_from == "model":
        if live_rules._RR is not None and not isinstance(live_rules._RR, ModelRoles):
            REAL_RR = live_rules._RR
        live_rules._RR = MR
    elif isinstance(live_rules._RR, ModelRoles):
        live_rules._RR = REAL_RR
    out = {}
    for i in ids:
        t, p, mroles = SRC[src][i]; w = test[i]
        if logtool and p in ("6", "7"):
            p = l67_tool.decide(w, rec)[0] or p
        if rules:
            MR.cur = {frozenset(_h(x.get("hash")) for x in w["transactions"]): mroles}
            p = guard.apply(strip(w), p, rules)[0]
        if p in ROLES_BY_LABEL:
            named = mroles if roles_from in ("model", "none") else {k: v for k, v in rr.resolve(w, p, receipts=rec).items() if k in ROLES}
        else:
            named = {}
        out[i] = (p, named)
    if isinstance(live_rules._RR, ModelRoles):
        live_rules._RR = REAL_RR
    return out


# ---- metrics -------------------------------------------------------------------------------------------------
def label_scores(pred):
    pairs = [(TRUE[i], pred[i][0]) for i in ids]; f1 = {}
    for l in LABELS:
        tp = sum(t == l and p == l for t, p in pairs); fp = sum(t != l and p == l for t, p in pairs); fn = sum(t == l and p != l for t, p in pairs)
        pr = tp / (tp + fp) if tp + fp else 0; r = tp / (tp + fn) if tp + fn else 0
        f1[l] = 2 * pr * r / (pr + r) if pr + r else 0
    A = lambda x: x in ATT
    tp = sum(A(t) and A(p) for t, p in pairs); fn = sum(A(t) and not A(p) for t, p in pairs)
    fp = sum(not A(t) and A(p) for t, p in pairs); tn = sum(not A(t) and not A(p) for t, p in pairs)
    return {"accuracy": sum(t == p for t, p in pairs) / len(pairs), "correct": sum(t == p for t, p in pairs),
            "macro_f1": sum(f1.values()) / len(f1), "f1_L5": f1["5"], "f1_L6": f1["6"], "f1_L7": f1["7"],
            "attack_recall": tp / (tp + fn), "attack_precision": tp / (tp + fp) if tp + fp else 0,
            "false_alarm_rate": fp / (fp + tn), "false_alarms": fp, "invalid_outputs": sum(p not in LABELS for _, p in pairs)}


def evidence(pred):
    c = {"att_ok": 0, "att_n": 0, "pool_ok": 0, "pool_n": 0, "cited": 0, "fab": 0}
    for i in ids:
        p, named = pred[i]; w = test[i]
        if p not in ROLES_BY_LABEL:
            continue
        hs = {_h(x.get("hash")) for x in w["transactions"]}
        cited = [v for v in named.values() if v]; c["cited"] += len(cited); c["fab"] += sum(v not in hs for v in cited)
        if p != TRUE[i]:
            continue
        g, gall = _gold(w)
        for k in ROLES:
            gk = _h(g.get(k))
            if not gk:
                continue
            ok = (named.get(k) in gall) if k == "attacker_tx" else (named.get(k) == gk)
            c["pool_n"] += 1; c["pool_ok"] += ok
            if k == "attacker_tx":
                c["att_n"] += 1; c["att_ok"] += ok
    return {"attacker_named_strict": c["att_ok"] / c["att_n"] if c["att_n"] else None, "attacker_n": c["att_n"],
            "all_roles_pooled_strict": c["pool_ok"] / c["pool_n"] if c["pool_n"] else None, "roles_n": c["pool_n"],
            "fabricated_hash": c["fab"] / c["cited"] if c["cited"] else None, "cited": c["cited"]}


def mcnemar(a, b):
    n01 = sum(a[k][0] == TRUE[k] and b[k][0] != TRUE[k] for k in ids); n10 = sum(b[k][0] == TRUE[k] and a[k][0] != TRUE[k] for k in ids); n = n01 + n10
    p = min(1.0, 2 * sum(math.comb(n, i) for i in range(min(n01, n10) + 1)) / 2 ** n) if n else 1.0
    return {"only_first_correct": n01, "only_second_correct": n10, "p_value": p}


def mcnemar_attacker(a, b):
    """evidence McNemar: windows that are label-correct attacks in both, attacker named correctly yes/no."""
    n01 = n10 = 0
    for i in ids:
        if not (a[i][0] == b[i][0] == TRUE[i] and TRUE[i] in ROLES_BY_LABEL):
            continue
        g, gall = _gold(test[i])
        oa, ob = a[i][1].get("attacker_tx") in gall, b[i][1].get("attacker_tx") in gall
        n01 += oa and not ob; n10 += ob and not oa
    n = n01 + n10
    p = min(1.0, 2 * sum(math.comb(n, i) for i in range(min(n01, n10) + 1)) / 2 ** n) if n else 1.0
    return {"only_first_correct": n01, "only_second_correct": n10, "p_value": p}


LI = {l: k for k, l in enumerate(LABELS)}; Y = np.array([LI.get(TRUE[i], -1) for i in ids])
RNG = np.random.default_rng(20261019); BOOT = RNG.integers(0, len(ids), size=(2000, len(ids)))


def bootstrap(pred):
    P = np.array([LI.get(pred[i][0], -1) for i in ids]); acc, mf1, far = [], [], []
    att_t = Y < 8; att_p = (P >= 0) & (P < 8)
    for b in BOOT:
        y, p = Y[b], P[b]; acc.append((y == p).mean()); f = []
        for l in range(len(LABELS)):
            tp = np.sum((y == l) & (p == l)); fp = np.sum((y != l) & (p == l)); fn = np.sum((y == l) & (p != l))
            pr = tp / (tp + fp) if tp + fp else 0; r = tp / (tp + fn) if tp + fn else 0
            f.append(2 * pr * r / (pr + r) if pr + r else 0)
        mf1.append(np.mean(f)); ben = ~att_t[b]; far.append(np.sum(ben & att_p[b]) / max(1, np.sum(ben)))
    ci = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
    return {"accuracy_ci95": ci(acc), "macro_f1_ci95": ci(mf1), "false_alarm_rate_ci95": ci(far)}


# ---- configurations ------------------------------------------------------------------------------------------
CONF = {
    "A1 fine-tuned, no RAG (tier 0)": dict(src="tier0", logtool=False, rules=None, roles_from="none"),
    "A2 + RAG (tier 2)": dict(src="tier2", logtool=False, rules=None, roles_from="none"),
    "A3 + log tool": dict(src="tier2", logtool=True, rules=None, roles_from="none"),
    "A4 + resolver": dict(src="tier2", logtool=True, rules=None, roles_from="resolver"),
    "A5 + feedback loop (FULL SYSTEM)": dict(src="tier2", logtool=True, rules=RULES22, roles_from="resolver"),
    "B2 full - RAG": dict(src="tier0", logtool=True, rules=RULES22, roles_from="resolver"),
    "B3 full - log tool": dict(src="tier2", logtool=False, rules=RULES22, roles_from="resolver"),
    "B4a full - resolver (rules use model's own hashes)": dict(src="tier2", logtool=True, rules=RULES22, roles_from="model"),
    "B4b full - resolver (resolver-dependent rules dropped)": dict(src="tier2", logtool=True, rules=RULES8, roles_from="model"),
    "B5 full - feedback loop": dict(src="tier2", logtool=True, rules=None, roles_from="resolver"),
}
if "base" in SRC:
    CONF = {"A0 base model (untuned) + RAG tier 2": dict(src="base", logtool=False, rules=None, roles_from="none"), **CONF,
            "B1 full - fine-tuning": dict(src="base", logtool=True, rules=RULES22, roles_from="resolver")}

PRED, OUT = {}, {"rows": {}, "mcnemar_label": {}, "mcnemar_attacker_evidence": {}}
for name, cfg in CONF.items():
    PRED[name] = run(**cfg)
    OUT["rows"][name] = {"config": {k: (v if k != "rules" else (None if v is None else len(v))) for k, v in cfg.items()},
                         **label_scores(PRED[name]), **evidence(PRED[name]), **bootstrap(PRED[name])}
    r = OUT["rows"][name]
    print(f"{name:58s} acc {r['accuracy']:.4f} mF1 {r['macro_f1']:.4f} FA {r['false_alarm_rate']:.3f} "
          f"rec {r['attack_recall']:.3f} att {r['attacker_named_strict'] or 0:.3f} pool {r['all_roles_pooled_strict'] or 0:.3f}", flush=True)

ladder = [k for k in CONF if k.startswith("A")]
for a, b in zip(ladder, ladder[1:]):
    OUT["mcnemar_label"][f"{b} vs {a}"] = mcnemar(PRED[a], PRED[b])
    OUT["mcnemar_attacker_evidence"][f"{b} vs {a}"] = mcnemar_attacker(PRED[a], PRED[b])
FULL = "A5 + feedback loop (FULL SYSTEM)"
for k in CONF:
    if k.startswith("B"):
        OUT["mcnemar_label"][f"{k} vs full"] = mcnemar(PRED[k], PRED[FULL])
        OUT["mcnemar_attacker_evidence"][f"{k} vs full"] = mcnemar_attacker(PRED[k], PRED[FULL])
OUT["notes"] = {"basis": "A: v23 original outputs (no rule texts in the prompt); labels identical in truncated and full-length files",
                "unparseable": "counted as no alarm and as wrong", "bootstrap": "2,000 resamples, seed 20261019",
                "evidence": "label-correct attack windows of each row; attacker correct = any gold attacker leg"}
json.dump(OUT, open(HERE / ("ablation_results_with_base.json" if "base" in SRC else "ablation_results.json"), "w"), indent=1)
for k, v in OUT["mcnemar_label"].items():
    print("McNemar", k, v)
