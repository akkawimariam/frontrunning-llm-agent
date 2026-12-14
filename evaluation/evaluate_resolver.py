"""Score role naming: the model's own fields vs the role resolver.

  --split val   : resolver only, gold labels (development; the test split is not read)
  --split test  : run ONCE at the end. For each condition of the model (bare, tier1-3, full-length answers) the windows whose
                  label the model got right are scored, comparing the model's named transactions with the resolver's.
                  The label is never changed, so detection accuracy is untouched.

Two scores per role:
  strict = names exactly the gold transaction of the case the window was built for (attacker: any of its attacker legs)
  valid  = strict, OR names a transaction that is the same role in another mined case of the same label
           (0- Datasets/unified_dataset_all_8_labels_v2.json, all 212,605 mined cases before down-sampling)
"""
import sys as _sys, pathlib as _pl  # repository bootstrap: put paths.py and all section folders on sys.path
_sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / 'paths.py').exists())))
import paths as _paths; _paths.add_to_sys_path()
import argparse, json, sys, collections
from pathlib import Path
HERE = _paths.TRAINING / "role_resolver"   # fitted models and tuning logs
HERE.mkdir(parents=True, exist_ok=True)
from role_resolver import RoleResolver, ROLES_BY_LABEL, _gold, _h, order

ROLES = ["attacker_tx", "victim_tx", "profit_tx", "oracle_tx"]
SPL = _paths.DATA
LOOP = None   # receipts come from paths.TEST_RECEIPTS / VAL_RECEIPTS
MINED = json.load(open(_paths.score_file("mined_role_hashes.json")))   # shipped copy: the hashes that occur in val/test windows
MINED = {lab: {k: set(v) for k, v in d.items()} for lab, d in MINED.items()}


def load_receipts(paths):
    rec = {}
    for p in paths:
        if Path(p).exists():
            for line in open(p, encoding="utf-8"):
                r = json.loads(line); rec[_h(r["hash"])] = r
    return rec


def valid(lab, role, h):
    m = MINED.get(lab, {})
    if role == "attacker_tx":
        return h in m.get("attacker", set()) and not (lab == "1" and h in m.get("profit", set()))
    return h in m.get(role[:-3], set())


def score_pick(w, lab, picks, c, tag):
    g, gall = _gold(w)
    hs = {_h(t.get("hash")) for t in order(w)}
    for role in ["attacker_tx"] + ROLES_BY_LABEL[lab]:
        gk = _h(g.get(role))
        if role != "attacker_tx" and gk not in hs:
            continue
        v = (picks.get(role))
        s = (v in gall) if role == "attacker_tx" else (v == gk)
        k = (tag, lab, role)
        c[k]["n"] += 1; c[k]["strict"] += s; c[k]["valid"] += s or (v is not None and valid(lab, role, v))


def report(c, tags):
    for tag in tags:
        print(f"\n### {tag}")
        tot = collections.defaultdict(collections.Counter)
        for lab in ROLES_BY_LABEL:
            parts = []
            for role in ["attacker_tx"] + ROLES_BY_LABEL[lab]:
                x = c[(tag, lab, role)]
                if x["n"]:
                    parts.append(f"{role[:-3]} {x['strict']/x['n']:.1%} / {x['valid']/x['n']:.1%}")
                    tot[role].update(x)
            print(f"  L{lab}: " + ", ".join(parts) + "   (strict / valid)")
        print("  ALL: " + ", ".join(f"{r[:-3]} {tot[r]['strict']/tot[r]['n']:.1%} / {tot[r]['valid']/tot[r]['n']:.1%} (n={tot[r]['n']})"
                                    for r in ROLES if tot[r]["n"]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["val", "test"], default="val")
    ap.add_argument("--model", default=str(_paths.ROLE_RESOLVER_PKL))
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    rr = RoleResolver.load(a.model, _paths.ROLE_RESOLVER_PARAMS)
    c = collections.defaultdict(collections.Counter)
    if a.split == "val":
        rec = load_receipts([_paths.VAL_RECEIPTS])
        for w in json.load(open(SPL / "val_raft.json", encoding="utf-8")):
            lab = str(w.get("label"))
            if lab not in ROLES_BY_LABEL:
                continue
            g, gall = _gold(w)
            if not (gall & {_h(t.get("hash")) for t in order(w)}):
                continue
            score_pick(w, lab, rr.resolve(w, lab), c, "resolver, window only")
            score_pick(w, lab, rr.resolve(w, lab, receipts=rec), c, "resolver + receipts (L6/L7)")
        report(c, ["resolver, window only", "resolver + receipts (L6/L7)"])
    else:
        import trust_metrics as tm
        rec = load_receipts([_paths.TEST_RECEIPTS])
        W = {w["window_id"]: w for w in json.load(open(SPL / "test_raft.json", encoding="utf-8"))}
        tags = []
        for cond in ("bare_tier0", "tier1", "tier2", "tier3"):
            for line in open(_paths.MODEL_OUTPUTS / "full_length" / f"v23_{cond}_full_raw.jsonl", encoding="utf-8"):
                r = json.loads(line); lab = str(r["true"])
                if lab not in ROLES_BY_LABEL or str(r["pred"]) != lab:
                    continue
                w = W[r["window_id"]]
                model = {k: (None if tm._field(r["generated"], k) == "MISSING" else tm._field(r["generated"], k)) for k in ROLES}
                score_pick(w, lab, model, c, f"{cond}: v23 model")
                score_pick(w, lab, rr.resolve(w, lab, receipts=rec), c, f"{cond}: resolver")
            tags += [f"{cond}: v23 model", f"{cond}: resolver"]
        report(c, tags)
    if a.out:
        json.dump({"|".join(k): dict(v) for k, v in c.items()}, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
