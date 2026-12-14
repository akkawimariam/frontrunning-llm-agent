"""Evidence-quality (hallucination) metrics of the full pipeline, where the label comes from the model and the named
transactions come from the role resolver. Same test windows and same definitions as trust_metrics.py:
  fabricated_hash      named role hash not in the window
  invented_role        label right, a role named that the attack does not have
  wrong_story          label wrong (attack label predicted), victim/profit/oracle still named
  hash_correct_*       label right, named hash = gold (attacker: any attacker leg)
  txroles_nonnormal    label right, gold attack transactions tagged with their gold role
                       (resolver tags: its attacker/victim/profit/oracle picks; all other transactions normal)
  expl_role_conflict   explanation quotes a window hash that the resolver did not name in the role the text gives it
                       (explanation text still comes from the model)
"""
import sys as _sys, pathlib as _pl  # repository bootstrap: put paths.py and all section folders on sys.path
_sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / 'paths.py').exists())))
import paths as _paths; _paths.add_to_sys_path()
import json, sys, re, collections
from pathlib import Path
HERE = _paths.TRAINING / "role_resolver"   # fitted models and tuning logs
HERE.mkdir(parents=True, exist_ok=True)
from role_resolver import RoleResolver, ROLES_BY_LABEL, _gold, _h, order
from evaluate_resolver import load_receipts, LOOP, SPL
from target_format import extract_first_json_object, build_tx_roles

ROLES = ["attacker_tx", "victim_tx", "profit_tx", "oracle_tx"]
rr = RoleResolver.load(_paths.ROLE_RESOLVER_PKL, _paths.ROLE_RESOLVER_PARAMS)
rec = load_receipts([_paths.TEST_RECEIPTS])
W = {w["window_id"]: w for w in json.load(open(SPL / "test_raft.json", encoding="utf-8"))}
HX = re.compile(r"0x[0-9a-fA-F]{64}")
out = {}
for cond in ("bare_tier0", "tier1", "tier2", "tier3"):
    C = collections.Counter()
    for line in open(_paths.MODEL_OUTPUTS / "full_length" / f"v23_{cond}_full_raw.jsonl", encoding="utf-8"):
        r = json.loads(line); t, p = str(r["true"]), str(r["pred"])
        w = W[r["window_id"]]; txs = w["transactions"]; hs = {_h(x.get("hash")) for x in txs}
        if p not in ROLES_BY_LABEL:          # benign / invalid prediction: no roles named
            continue
        res = rr.resolve(w, p, receipts=rec)
        named = {k: v for k, v in res.items() if v and k != "attacker_tx_all"}
        C["cited"] += len(named); C["fabricated"] += sum(v not in hs for v in named.values())
        g, gall = _gold(w)
        if p == t:
            for k in ROLES:
                gk = _h(g.get(k))
                if gk:
                    C[f"gold_{k}"] += 1; C[f"ok_{k}"] += (res[k] in gall) if k == "attacker_tx" else (res[k] == gk)
                elif k != "attacker_tx":
                    C["role_slots"] += 1; C["invented"] += res[k] is not None
            # tx_roles from the resolver's picks, compared with the gold tagging (1-based prompt order)
            gr = build_tx_roles(w, compact=False)
            idx = {_h(x.get("hash")): str(i + 1) for i, x in enumerate(txs)}
            pr = {idx[v]: k[:-3] for k, v in named.items() if v in idx}
            for v in res.get("attacker_tx_all") or []:          # multi-leg attacker tags
                if v in idx and idx[v] not in pr:
                    pr[idx[v]] = "attacker"
            for i, role in gr.items():
                if role != "normal":
                    C["nonnormal"] += 1; C["nonnormal_ok"] += pr.get(str(i)) == role
            C["tags"] += len(pr); C["tags_ok"] += sum(gr.get(int(i), gr.get(i)) == ro for i, ro in pr.items())
            parsed, _ = extract_first_json_object(r["generated"])
            e = parsed.get("explanation") if isinstance(parsed, dict) and isinstance(parsed.get("explanation"), str) else ""
            q = [h.lower() for h in HX.findall(e) if h.lower() in hs]
            if q:
                C["expl_quoting"] += 1
                C["expl_conflict"] += any(h not in named.values() for h in q)
        else:
            C["label_wrong_attack"] += 1
            C["wrong_story"] += any(res[k] for k in ("victim_tx", "profit_tx", "oracle_tx"))
    f = lambda k, n: {"rate": C[k] / C[n] if C[n] else None, "k": C[k], "n": C[n]}
    out[cond] = {"fabricated_hash": f("fabricated", "cited"), "invented_role": f("invented", "role_slots"),
                 "wrong_story": f("wrong_story", "label_wrong_attack"),
                 **{f"hash_correct_{k}": f(f"ok_{k}", f"gold_{k}") for k in ROLES},
                 "txroles_nonnormal_agreement": f("nonnormal_ok", "nonnormal"),
                 "txroles_tag_precision": f("tags_ok", "tags"),
                 "expl_quoted_hash_not_named": f("expl_conflict", "expl_quoting")}
json.dump(out, open(_paths.RESULTS / "trust_with_resolver.json", "w"), indent=1)
for cond, d in out.items():
    print(cond, {k: (f"{v['rate']:.2%} ({v['k']}/{v['n']})" if v["rate"] is not None else "n/a") for k, v in d.items()})
