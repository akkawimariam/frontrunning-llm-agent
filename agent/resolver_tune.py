"""Tune, on VALIDATION only, the two resolver add-ons (the test split is not read):

1. Multi-leg attacker tags: per label, a threshold on the attacker score; every transaction at or above it is also tagged
   attacker (the top-scoring one always is). Chosen to maximise F1 of per-transaction attacker tags against the gold
   tagging (build_tx_roles); 'None' (top one only) is kept unless a threshold beats it.
2. Abstention: per label and role (victim / profit / oracle), a threshold on the best score below which no transaction
   is named. Wrong labels are simulated on validation by running every window under every OTHER label that has the
   role (benign windows and other attacks). The threshold is the largest one that removes at most 1 % of the CORRECT
   strict picks on label-correct windows, and is kept only if it cuts the simulated wrong-label naming.
Output: role_resolver_v1_params.json + tune_tags_abstain.txt"""
import sys as _sys, pathlib as _pl  # repository bootstrap: put paths.py and all section folders on sys.path
_sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / 'paths.py').exists())))
import paths as _paths; _paths.add_to_sys_path()
import json, sys, collections
from pathlib import Path
import numpy as np
HERE = _paths.TRAINING / "role_resolver"   # fitted models and tuning logs
HERE.mkdir(parents=True, exist_ok=True)
from role_resolver import RoleResolver, ROLES_BY_LABEL, _gold, _h
from evaluate_resolver import load_receipts, LOOP, SPL
from target_format import build_tx_roles

rr = RoleResolver.load(HERE / "role_resolver_v1.pkl")
rec = load_receipts([_paths.VAL_RECEIPTS])
val = json.load(open(SPL / "val_raft.json", encoding="utf-8"))
LOG = open(HERE / "tune_tags_abstain.txt", "w", encoding="utf-8")


def say(*a):
    print(*a); print(*a, file=LOG)


# ---------------- 1. multi-leg attacker tags
GRID = [None] + [round(x, 2) for x in np.arange(0.05, 0.96, 0.05)]
tag = collections.defaultdict(lambda: collections.defaultdict(collections.Counter))
for w in val:
    lab = str(w.get("label"))
    if lab not in ROLES_BY_LABEL:
        continue
    out, sc, p = rr.resolve(w, lab, receipts=rec, return_scores=True)
    if not p:
        continue
    gold = build_tx_roles(w, compact=False)
    hs = [_h(t.get("hash")) for t in w["transactions"]]
    g_att = {hs[int(i) - 1] for i, r in gold.items() if r == "attacker"}
    for thr in GRID:
        tagged = {out["attacker_tx"]} | ({h for h, v in p.items() if v >= thr} if thr is not None else set())
        c = tag[lab][thr]
        c["tp"] += len(tagged & g_att); c["fp"] += len(tagged - g_att); c["fn"] += len(g_att - tagged)
tag_thr = {}
say("1. multi-leg attacker tags (val): label: top-one-only F1 -> best threshold F1 (recall, precision)")
for lab in ROLES_BY_LABEL:
    f1 = lambda c: 2 * c["tp"] / max(1, 2 * c["tp"] + c["fp"] + c["fn"])
    base = tag[lab][None]; best = max(GRID, key=lambda t: (f1(tag[lab][t]), t is None))
    b = tag[lab][best]
    if best is not None and f1(b) > f1(base) + 0.005:
        tag_thr[lab] = best
    say(f"  L{lab}: {f1(base):.3f} (R {base['tp']/max(1,base['tp']+base['fn']):.3f}) -> thr {best}: {f1(b):.3f} "
        f"(R {b['tp']/max(1,b['tp']+b['fn']):.3f}, P {b['tp']/max(1,b['tp']+b['fp']):.3f})  {'USED' if lab in tag_thr else 'not used'}")

# ---------------- 2. abstention for victim / profit / oracle
right = collections.defaultdict(list)    # (lab, role) -> [(score, correct)]
wrong = collections.defaultdict(list)    # (lab, role) -> [score]  (window run under a wrong label)
for w in val:
    true = str(w.get("label"))
    g, gall = _gold(w)
    for lab, roles in ROLES_BY_LABEL.items():
        if not roles:
            continue
        if lab != true and true not in ROLES_BY_LABEL and true != "benign":
            continue
        out, sc, p = rr.resolve(w, lab, receipts=rec if lab == true else None, return_scores=True)
        for role in roles:
            if role not in sc:
                continue
            if lab == true:
                gk = _h(g.get(role))
                if gk:
                    right[(lab, role)].append((sc[role], out[role] == gk))
            else:
                wrong[(lab, role)].append(sc[role])
abstain = {}
say("\n2. abstention (val): label|role: threshold, correct picks lost, simulated wrong-label naming before -> after")
for key in sorted(right):
    R = right[key]; Wr = wrong[key]
    n_ok = sum(c for _, c in R)
    best = None
    for tau in sorted({s for s, _ in R} | {s for s in Wr}):
        lost = sum(1 for s, c in R if c and s < tau)
        if lost <= 0.01 * n_ok:
            best = tau
        else:
            break
    if best is not None:
        cut = sum(s < best for s in Wr) / max(1, len(Wr))
        lost = sum(1 for s, c in R if c and s < best) / max(1, n_ok)
        if cut > 0.02:
            abstain[f"{key[0]}|{key[1]}"] = best
        say(f"  {key[0]}|{key[1]}: tau {best:.4f}, correct lost {lost:.1%}, wrong-label naming 100% -> {1-cut:.1%} "
            f"(n wrong {len(Wr)})  {'USED' if f'{key[0]}|{key[1]}' in abstain else 'not used'}")
json.dump({"tag_thr": tag_thr, "abstain": abstain}, open(_paths.ROLE_RESOLVER_PARAMS, "w"), indent=1)
say("\nparams:", json.dumps({"tag_thr": tag_thr, "abstain": abstain}))
