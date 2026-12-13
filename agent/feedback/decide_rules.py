"""Accept or reject the candidate guard rules on training and validation data (Section 4.4.2, Tables S7 and S8; CPU).

A candidate is accepted only if
  (a) it vetoes at most 2 % of the labelled attacks of its class in TRAIN and in VALIDATION (role field stripped; the role
      checks of cycle 3 use the labelled roles), and
  (b) replaying the model's stored tier-3 validation outputs through the log tool and the rules, validation accuracy with the
      candidate is not below the accuracy without it.
The test windows take no part. Candidates are decided in the order of the cycles: C1, C2, C3, C3b, C4 (replay), LV1-LV5 (live).
C1, C2 and C4 test a cycle's candidates jointly; in C3 and the live cycles every candidate is tested against the rule set at the
start of its cycle. A live cycle keeps one rule per label: the variant kept during the cycle if it is accepted, otherwise the
first accepted one; of the victim-confidence thresholds (LV5) the strictest accepted one.

Candidates: results/feedback_records/{replay/cand_cycle*.json, live/cand_lv*.json}. Stored decisions:
results/feedback_records/rule_decisions_validation.json; accepted rules: agent/rules/guard_rules.json.
usage: python agent/feedback/decide_rules.py [--workers 8]   -> work/results/rule_decisions_validation.json"""
import sys as _sys, pathlib as _pl  # repository bootstrap: put paths.py and all section folders on sys.path
_sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / 'paths.py').exists())))
import paths as _paths; _paths.add_to_sys_path()
import argparse, collections, json, os, pickle, re, time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor

OUT = _paths.RESULTS; L3 = _paths.STORED_RECORDS / "replay"; LV = _paths.STORED_RECORDS / "live"
NO_RULES = OUT / "_no_rules.json"
RAW = {"tier3": _paths.STORED_OUTPUTS / "val_tier3_texts.jsonl"}
GROUPS = [("C1", L3 / "cand_cycle1.json", "joint"), ("C2", L3 / "cand_cycle2.json", "joint"),
          ("C3", L3 / "cand_cycle3.json", "role"), ("C3b", L3 / "cand_cycle3b.json", "role"),
          ("C4", L3 / "cand_cycle4.json", "joint"),
          ("LV1", LV / "cand_lv1.json", "live1"), ("LV1b", LV / "cand_lv1b.json", "live1"), ("LV1c", LV / "cand_lv1c.json", "live1"),
          ("LV2", LV / "cand_lv2.json", "live2"), ("LV3", LV / "cand_lv3.json", "live3"), ("LV4", LV / "cand_lv4.json", "live4"),
          ("LV5", LV / "cand_lv5.json", "live5")]
ORIGINAL_KEPT = {"live1": {"LV1-L1kt", "LV1-L0k"}, "live2": {"LV2-L1", "LV2-L0", "LV2-L4", "LV2-L3"},
                 "live3": {"LV3-L1", "LV3-L0", "LV3-L4"}, "live4": {"LV4-L1"}, "live5": {"LV5-V0-0.005", "LV5-V1-0.01", "LV5-V3-0.05", "LV5-V4-0.05"}}
strip = lambda w: {"transactions": [{k: v for k, v in t.items() if k != "role"} for t in w["transactions"]]}
ATT_PKL = OUT / "_attack_windows.pkl"   # temporary


# ---------------- (a) veto rates, in parallel worker processes ----------------
_W = None


def _init():
    global _W
    os.environ["GUARD_RULES"] = str(NO_RULES)
    _W = pickle.load(open(ATT_PKL, "rb"))


def _veto(job):
    import guard_rules as guard
    check, label, role = job
    res = {}
    for s in ("train", "val"):
        ws = _W[s].get(label, [])
        v = a = 0
        for w, roles in ws:
            r = (guard.ROLE_CHECKS[check](w, roles) if role else guard.run_check(check, w, label))[0]
            v += r == "veto"; a += r == "abstain"
        res[s] = {"vetoed": v, "abstain": a, "n": len(ws)}
    return job, res


# ---------------- (b) replay ----------------
def parse_roles(g):
    out = {}
    for k in ("attacker_tx", "victim_tx", "profit_tx", "oracle_tx"):
        m = re.search(rf'"{k}"\s*:\s*(null|None|"(0x[0-9a-fA-F]+)")', g or ""); out[k] = m.group(2) if m and m.group(2) else None
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=8); args = ap.parse_args()
    t0 = time.time(); 
    def P(*a):
        s = " ".join(str(x) for x in a); print(s, flush=True)
    NO_RULES.write_text("[]", encoding="utf-8"); os.environ["GUARD_RULES"] = str(NO_RULES); _paths.unpack_receipts()
    import guard_rules as guard, log_tool

    groups = [(g, json.load(open(f)), mode) for g, f, mode in GROUPS]
    for g, cands, mode in groups:
        for c in cands:
            c.setdefault("added_after_cycle", mode if mode.startswith("live") else int(g[1]))
    P("candidates:", sum(len(c) for _, c, _ in groups), {g: [c["id"] for c in cs] for g, cs, _ in groups})

    # attack windows of every class (role stripped) + true roles, for (a)
    labels = sorted({c["label"] for _, cs, _ in groups for c in cs})
    if not ATT_PKL.exists():
        W = {}
        for s in ("train", "val"):
            d = json.load(open({"train": _paths.TRAIN_FILE, "val": _paths.VAL_FILE}[s], encoding="utf-8"))
            W[s] = {l: [(strip(w), w.get("roles") or {}) for w in d if str(w["label"]) == l] for l in labels}
            del d
        pickle.dump(W, open(ATT_PKL, "wb"))
    jobs = sorted({(c["check"], c["label"], mode == "role") for _, cs, mode in groups for c in cs})
    P(f"(a) {len(jobs)} distinct checks on train + val labelled attacks, {args.workers} workers")
    with ProcessPoolExecutor(args.workers, initializer=_init) as ex:
        VETO = dict(ex.map(_veto, jobs))
    P(f"(a) done in {time.time() - t0:.0f} s")

    # validation windows, receipts of the liquidation windows, model outputs
    val = {w["window_id"]: w for w in json.load(open(_paths.VAL_FILE, encoding="utf-8"))}
    rec = log_tool.load_cache([_paths.VAL_RECEIPTS, _paths.BENIGN_LIQ_RECEIPTS, _paths.TEST_RECEIPTS])
    guard._REC = rec
    SV = {i: strip(w) for i, w in val.items()}

    def prep(tier):
        pre, cov = [], collections.Counter()
        for r in map(json.loads, open(RAW[tier], encoding="utf-8")):
            t, p = str(r["true"]), str(r["pred"]); w = val[r["window_id"]]
            if p in ("6", "7"):
                d = log_tool.decide(w, rec); cov["L6/L7 answers"] += 1; cov["with receipts"] += d[1] != "missing receipts"
                p = d[0] or p
            pre.append((t, p, r["window_id"], parse_roles(r.get("generated"))))
        assert len(pre) == len(val) == 2290
        return pre, dict(cov)

    cache = {}

    def acc(pre, tier, rules):
        key = (tier, tuple(r["id"] + "|" + r["check"] for r in rules))
        if key not in cache:
            cache[key] = sum(t == guard.apply_with_roles(SV[i], p, rules, roles)[0] for t, p, i, roles in pre)
        return cache[key]

    def passes_a(c, mode):
        v = VETO[(c["check"], c["label"], mode == "role")]
        rates = {s: v[s]["vetoed"] / max(1, v[s]["n"]) for s in v}
        pooled = (v["train"]["vetoed"] + v["val"]["vetoed"]) / max(1, v["train"]["n"] + v["val"]["n"])
        return all(r <= 0.02 for r in rates.values()), {**{s: {**v[s], "rate": round(rates[s], 5)} for s in v}, "pooled_rate": round(pooled, 5)}

    def run(tier):
        pre, cov = prep(tier)
        current, rows, by_group = [], [], {}
        base_model = sum(t == p for t, p, *_ in pre)
        for g, cands, mode in groups:
            start = list(current); a0 = acc(pre, tier, start)
            res = {}
            if mode == "joint":
                a1 = acc(pre, tier, start + cands); okb = a1 >= a0
                for c in cands:
                    oka, vr = passes_a(c, mode); res[c["id"]] = {"a_ok": oka, "veto": vr, "b_before": a0, "b_after": a1, "b_ok": okb, "b_mode": "joint"}
                acc_all = all(r["a_ok"] and r["b_ok"] for r in res.values())
                for c in cands:
                    res[c["id"]]["accepted"] = acc_all
                if acc_all:
                    current += cands
            else:
                for c in cands:
                    oka, vr = passes_a(c, mode); a1 = acc(pre, tier, start + [c])
                    res[c["id"]] = {"a_ok": oka, "veto": vr, "b_before": a0, "b_after": a1, "b_ok": a1 >= a0, "b_mode": "single",
                                    "accepted": oka and a1 >= a0}
                if mode == "role":
                    current += [c for c in cands if res[c["id"]]["accepted"]]
            for c in cands:
                rows.append({"group": g, "id": c["id"], "label": c["label"], "check": c["check"], **res[c["id"]]})
            by_group[g] = res
            if mode.startswith("live") and (g == "LV1c" or not g.startswith("LV1")):
                # selection once per live cycle (LV1 = LV1, LV1b, LV1c together)
                cyc = [(gg, c) for gg, cs, m in groups if m == mode for c in cs]
                acc_ids = [c["id"] for gg, c in cyc if by_group[gg][c["id"]]["accepted"]]
                chosen = []
                for lab in sorted({c["label"] for _, c in cyc}):
                    var = [c for _, c in cyc if c["label"] == lab and c["id"] in acc_ids]
                    if not var:
                        continue
                    vconf = [c for c in var if c["check"].startswith("vconf_")]
                    if vconf:
                        pick = max(vconf, key=lambda c: float(c["check"].split("_")[-1]))
                    else:
                        kept = [c for c in var if c["id"] in ORIGINAL_KEPT[mode]]
                        pick = kept[0] if kept else var[0]
                    chosen.append(pick)
                for c in chosen:
                    rows.append({"group": mode, "id": c["id"], "selected_for_cycle": True})
                current += chosen
                P(f"  [{tier}] {mode}: accepted {acc_ids} -> kept {[c['id'] for c in chosen]}")
            elif mode in ("joint", "role"):
                P(f"  [{tier}] {g}: accepted {[k for k, v in res.items() if v['accepted']]}  replay {a0} -> {max(v['b_after'] for v in res.values())} /2290")
        final_acc = acc(pre, tier, current)
        lt_acc = sum(t == p for t, p, *_ in pre)
        return {"tier": tier, "log_tool_receipt_coverage": cov, "model_alone_correct": sum(1 for r in map(json.loads, open(RAW[tier], encoding="utf-8")) if str(r["true"]) == str(r["pred"])),
                "model_plus_log_tool_correct": lt_acc, "final_rules_correct": final_acc, "n": len(pre),
                "final_rules": [{"id": c["id"], "label": c["label"], "check": c["check"], "added_after_cycle": c["added_after_cycle"]} for c in current],
                "candidates": rows}

    R3 = run("tier3"); json.dump(R3, open(OUT / "rule_decisions_validation.json", "w"), indent=1)
    final = [r["id"] for r in R3["final_rules"]]; shipped = [r["id"] for r in json.load(open(_paths.GUARD_RULES_FINAL))]
    P(f"model + log tool {R3['model_plus_log_tool_correct']}/{R3['n']}, + {len(final)} rules {R3['final_rules_correct']}; same set as agent/rules/guard_rules.json: {final == shipped}")
    ATT_PKL.unlink(missing_ok=True)
    P(f"total {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
