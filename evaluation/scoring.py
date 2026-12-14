"""Shared CPU scoring of the agent on the labelled windows (Sections 5.3, 6.5, 6.6); no model call.

Stored model generations (results/model_outputs) -> log tool (L6/L7) -> guard rules -> final label, with the role
transactions named by the role resolver or by the model. Used by agent_scores.py, evidence_metrics.py,
deployed_path_scores.py, robustness.py and other scoring scripts. An unparseable answer counts as wrong and as no alarm.
"""
import sys as _sys, pathlib as _pl  # repository bootstrap: put paths.py and all section folders on sys.path
_sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / 'paths.py').exists())))
import paths as _paths; _paths.add_to_sys_path()
import json, math, os
import numpy as np

_NO_RULES = _paths.RESULTS / "_no_rules.json"
if not _NO_RULES.exists():
    _NO_RULES.write_text("[]", encoding="utf-8")
os.environ["GUARD_RULES"] = str(_NO_RULES)       # rule sets are passed explicitly below
_paths.unpack_receipts()
import log_tool, guard_rules as guard, live_rules  # noqa: E402
from role_resolver import RoleResolver, ROLES_BY_LABEL, _gold, _h  # noqa: E402
from trust_metrics import _field  # noqa: E402

ROLES = ["attacker_tx", "victim_tx", "profit_tx", "oracle_tx"]
ATT = tuple(str(i) for i in range(8)); LABELS = ATT + ("benign",)
strip = lambda w: {"transactions": [{k: v for k, v in t.items() if k != "role"} for t in w["transactions"]]}
rr = RoleResolver.load(_paths.ROLE_RESOLVER_PKL, _paths.ROLE_RESOLVER_PARAMS)

RECEIPTS = {"test": [_paths.TEST_RECEIPTS], "val": [_paths.VAL_RECEIPTS, _paths.BENIGN_LIQ_RECEIPTS, _paths.TEST_RECEIPTS]}
WINDOWS = {"train": _paths.TRAIN_FILE, "val": _paths.VAL_FILE, "test": _paths.TEST_FILE}
OUTPUTS = _paths.STORED_OUTPUTS
CYCLE_ORDER = [1, 2, 3, 4, "live1", "live2", "live3", "live4", "live5"]
CYCLE_NAME = {1: "C1", 2: "C2", 3: "C3", 4: "C4", "live1": "LV1", "live2": "LV2", "live3": "LV3", "live4": "LV4", "live5": "LV5"}


def final_rules():
    """the 21 accepted guard rules (agent/rules/guard_rules.json)"""
    return json.load(open(_paths.GUARD_RULES_FINAL, encoding="utf-8"))


def replay_rules():
    return [r for r in final_rules() if not str(r["added_after_cycle"]).startswith("live")]


def rules_after(rules, cyc):
    """cumulative rule set active after cycle `cyc` (0 = none)"""
    if cyc == 0:
        return []
    k = CYCLE_ORDER.index(cyc)
    return [r for r in rules if CYCLE_ORDER.index(r["added_after_cycle"]) <= k]


class Ctx:
    def __init__(self, split):
        self.split = split
        self.win = {w["window_id"]: w for w in json.load(open(WINDOWS[split], encoding="utf-8"))}
        self.rec = log_tool.load_cache(RECEIPTS[split])
        guard._REC = self.rec
        self.ids = sorted(self.win)
        self.TRUE = {i: str(self.win[i]["label"]) for i in self.ids}
        self.SRC = {}
        LI = {l: k for k, l in enumerate(LABELS)}
        self.LI = LI
        self.Y = np.array([LI.get(self.TRUE[i], -1) for i in self.ids])
        self.BOOT = np.random.default_rng(20261019).integers(0, len(self.ids), size=(2000, len(self.ids)))

    def load(self, name, path):
        out = {}
        for r in map(json.loads, open(path, encoding="utf-8")):
            gen = r.get("generated") or ""
            roles = {k: (v if v not in ("MISSING", "") else None) for k in ROLES for v in [_field(gen, k)]}
            out[r["window_id"]] = (str(r["true"]), str(r["pred"]), roles)
        assert set(out) == set(self.ids), f"{name}: {len(out)} rows vs {len(self.ids)} windows"
        for i in self.ids:
            assert out[i][0] == self.TRUE[i], (name, i)
        self.SRC[name] = out

    # ---- configuration runner ----
    def run(self, src, logtool=True, rules=None, roles_from="resolver"):
        MR = _MR
        real = live_rules._RR
        if roles_from == "model":
            live_rules._RR = MR
        out = {}
        try:
            for i in self.ids:
                t, p, mroles = self.SRC[src][i]; w = self.win[i]
                if logtool and p in ("6", "7"):
                    p = log_tool.decide(w, self.rec)[0] or p
                if rules:
                    MR.cur = {frozenset(_h(x.get("hash")) for x in w["transactions"]): mroles}
                    p = guard.apply(strip(w), p, rules)[0]
                if p in ROLES_BY_LABEL:
                    named = mroles if roles_from in ("model", "none") else {k: v for k, v in rr.resolve(w, p, receipts=self.rec).items() if k in ROLES}
                else:
                    named = {}
                out[i] = (p, named)
        finally:
            live_rules._RR = real
        return out

    # ---- metrics ----
    def label_scores(self, pred):
        pairs = [(self.TRUE[i], pred[i][0]) for i in self.ids]; f1, rc, pr_ = {}, {}, {}
        for l in LABELS:
            tp = sum(t == l and p == l for t, p in pairs); fp = sum(t != l and p == l for t, p in pairs); fn = sum(t == l and p != l for t, p in pairs)
            pr = tp / (tp + fp) if tp + fp else 0; r = tp / (tp + fn) if tp + fn else 0
            f1[l] = 2 * pr * r / (pr + r) if pr + r else 0; rc[l] = round(r, 4); pr_[l] = round(pr, 4)
        A = lambda x: x in ATT
        tp = sum(A(t) and A(p) for t, p in pairs); fn = sum(A(t) and not A(p) for t, p in pairs)
        fp = sum(not A(t) and A(p) for t, p in pairs); tn = sum(not A(t) and not A(p) for t, p in pairs)
        P = tp / (tp + fp) if tp + fp else 0; R = tp / (tp + fn)
        return {"n": len(pairs), "accuracy": sum(t == p for t, p in pairs) / len(pairs), "correct": sum(t == p for t, p in pairs),
                "macro_f1": sum(f1.values()) / len(f1), "f1": {l: round(v, 4) for l, v in f1.items()}, "recall": rc, "precision": pr_,
                "f1_L5": f1["5"], "f1_L6": f1["6"], "f1_L7": f1["7"],
                "attack_recall": R, "attack_precision": P, "detection_F1": 2 * P * R / (P + R) if P + R else 0,
                "TP": tp, "FN": fn, "FP": fp, "TN": tn,
                "false_alarm_rate": fp / (fp + tn), "false_alarms": fp,
                "attacks_with_exact_label": sum(A(t) and t == p for t, p in pairs) / (tp + fn),
                "invalid_outputs": sum(p not in LABELS for _, p in pairs)}

    def evidence(self, pred):
        c = {"att_ok": 0, "att_n": 0, "pool_ok": 0, "pool_n": 0, "cited": 0, "fab": 0}
        for i in self.ids:
            p, named = pred[i]; w = self.win[i]
            if p not in ROLES_BY_LABEL:
                continue
            hs = {_h(x.get("hash")) for x in w["transactions"]}
            cited = [v for v in named.values() if v]; c["cited"] += len(cited); c["fab"] += sum(v not in hs for v in cited)
            if p != self.TRUE[i]:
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

    def mcnemar(self, a, b):
        T = self.TRUE
        n01 = sum(a[k][0] == T[k] and b[k][0] != T[k] for k in self.ids); n10 = sum(b[k][0] == T[k] and a[k][0] != T[k] for k in self.ids); n = n01 + n10
        p = min(1.0, 2 * sum(math.comb(n, i) for i in range(min(n01, n10) + 1)) / 2 ** n) if n else 1.0
        return {"only_first_correct": n01, "only_second_correct": n10, "p_value": p}

    def mcnemar_attacker(self, a, b):
        n01 = n10 = 0
        for i in self.ids:
            if not (a[i][0] == b[i][0] == self.TRUE[i] and self.TRUE[i] in ROLES_BY_LABEL):
                continue
            g, gall = _gold(self.win[i])
            oa, ob = a[i][1].get("attacker_tx") in gall, b[i][1].get("attacker_tx") in gall
            n01 += oa and not ob; n10 += ob and not oa
        n = n01 + n10
        p = min(1.0, 2 * sum(math.comb(n, i) for i in range(min(n01, n10) + 1)) / 2 ** n) if n else 1.0
        return {"only_first_correct": n01, "only_second_correct": n10, "p_value": p}

    def bootstrap(self, pred):
        P = np.array([self.LI.get(pred[i][0], -1) for i in self.ids]); acc, mf1, far = [], [], []
        Y = self.Y; att_t = Y < 8; att_p = (P >= 0) & (P < 8)
        for b in self.BOOT:
            y, p = Y[b], P[b]; acc.append((y == p).mean()); f = []
            for l in range(len(LABELS)):
                tp = np.sum((y == l) & (p == l)); fp = np.sum((y != l) & (p == l)); fn = np.sum((y == l) & (p != l))
                pr = tp / (tp + fp) if tp + fp else 0; r = tp / (tp + fn) if tp + fn else 0
                f.append(2 * pr * r / (pr + r) if pr + r else 0)
            mf1.append(np.mean(f)); ben = ~att_t[b]; far.append(np.sum(ben & att_p[b]) / max(1, np.sum(ben)))
        ci = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
        return {"accuracy_ci95": ci(acc), "macro_f1_ci95": ci(mf1), "false_alarm_rate_ci95": ci(far)}

    def per_cycle(self, src, rules, logtool=True):
        """accuracy etc. after each cycle's cumulative rule set; model outputs (incl. the prompt texts) fixed."""
        rows = []
        for cyc in [0] + CYCLE_ORDER:
            rs = rules_after(rules, cyc)
            pred = self.run(src, logtool=logtool, rules=rs or None, roles_from="resolver")
            s = self.label_scores(pred)
            rows.append({"after_cycle": "none" if cyc == 0 else CYCLE_NAME[cyc], "n_rules": len(rs), "rule_ids": [r["id"] for r in rs],
                         "correct": s["correct"], "accuracy": s["accuracy"], "macro_f1": s["macro_f1"],
                         "false_alarm_rate": s["false_alarm_rate"], "false_alarms": s["false_alarms"], "attack_recall": s["attack_recall"]})
        return rows


class _ModelRoles:
    """drop-in for live_rules._RR: the live rules read the model's own role fields instead of the resolver"""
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


_MR = _ModelRoles()
