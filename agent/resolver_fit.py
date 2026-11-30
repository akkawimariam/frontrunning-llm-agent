"""Fit the role resolver on TRAIN, report on VAL (gold labels). The test split is not read here."""
import sys as _sys, pathlib as _pl  # repository bootstrap: put paths.py and all section folders on sys.path
_sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / 'paths.py').exists())))
import paths as _paths; _paths.add_to_sys_path()
import json, sys, collections
from pathlib import Path
HERE = _paths.TRAINING / "role_resolver"   # fitted models and tuning logs
HERE.mkdir(parents=True, exist_ok=True)
from role_resolver import RoleResolver, ROLES_BY_LABEL, _gold, _h, order

SPL = _paths.DATA
train = json.load(open(SPL / "train_raft.json", encoding="utf-8"))
val = json.load(open(SPL / "val_raft.json", encoding="utf-8"))
gb = dict(max_iter=300, learning_rate=0.08, max_leaf_nodes=31, l2_regularization=1.0)
rr = RoleResolver().fit(train, **gb)
rr.save(HERE / "role_resolver_v1.pkl")


def score(rr, windows):
    c = collections.defaultdict(collections.Counter)
    for w in windows:
        lab = str(w.get("label"))
        if lab not in ROLES_BY_LABEL:
            continue
        g, gall = _gold(w)
        hs = {_h(t.get("hash")) for t in order(w)}
        if not (gall & hs):
            continue
        out = rr.resolve(w, lab)
        c[(lab, "attacker_tx")]["n"] += 1; c[(lab, "attacker_tx")]["ok"] += out["attacker_tx"] in gall
        for role in ROLES_BY_LABEL[lab]:
            gk = _h(g.get(role))
            if gk in hs:
                c[(lab, role)]["n"] += 1; c[(lab, role)]["ok"] += out[role] == gk
    return c


c = score(rr, val)
print("VAL role accuracy (resolver, gold label):")
for lab in ROLES_BY_LABEL:
    print(f"  L{lab}: " + ", ".join(f"{r[:-3]} {c[(lab, r)]['ok']/c[(lab, r)]['n']:.1%} ({c[(lab, r)]['ok']}/{c[(lab, r)]['n']})"
                                for r in ["attacker_tx"] + ROLES_BY_LABEL[lab] if c[(lab, r)]["n"]))
tot = collections.Counter()
for (lab, r), v in c.items():
    tot[r + "_n"] += v["n"]; tot[r + "_ok"] += v["ok"]
print("  ALL: " + ", ".join(f"{r[:-3]} {tot[r+'_ok']/tot[r+'_n']:.1%}" for r in ["attacker_tx", "victim_tx", "profit_tx", "oracle_tx"] if tot[r + "_n"]))
