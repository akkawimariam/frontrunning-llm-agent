"""Guard rules learned in the feedback loop (Section 4.4.2). The active rule set is the file named by GUARD_RULES:
agent/rules/guard_rules.json (final agent, 21 rules) or agent/rules/guard_rules_replay.json (replay agent, 8 rules).
Each rule = {"id", "label", "check", "added_after_cycle"}; rules are checked in file order.
When a rule is active for a label, an alarm of that label is demoted to benign if its check returns "veto".
The auditor (agent/auditor.py) is fixed; a rule may be stricter than the auditor. A rule is accepted only if it vetoes at most
2 % of the labelled attacks of its class in the training and in the validation split and does not lower validation accuracy
(agent/feedback/decide_rules.py)."""
import sys as _sys, pathlib as _pl  # repository bootstrap: put paths.py and all section folders on sys.path
_sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / 'paths.py').exists())))
import paths as _paths; _paths.add_to_sys_path()
import json, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
import auditor as J

import os
RULES = Path(os.environ["GUARD_RULES"]) if os.environ.get("GUARD_RULES") else __import__('paths').GUARD_RULES_FINAL   # feedback cycles and the replay agent set their own file
WETH = "0xc02aaa39b223fe8d0a0e5c4f27ead9083c756cc2"
# public DEX/aggregator routers called directly by ordinary users (real L1 attackers: 5/2000 via these)
PUBLIC_ROUTERS = {
    "0x7a250d5630b4cf539739df2c5dacb4c659f2488d", "0xe592427a0aece92de3edee1f18e0157c05861564",
    "0x68b3465833fb72a70ecdf485e0e4c7bd8665fc45", "0x3fc91a3afd70395cd496c647d5a6cc9d4b2b7fad",
    "0xef1c6e67703c7bd7107eed8303fbe6ec2554bf6b", "0x881d40237659c251811cec9c364ef91dc08d300c",
    "0x1111111254eeb25477b68fb85ed929f73a960582", "0x1111111254fb6c44bac0bed2854e76f90643097d",
    "0xd9e1ce17f2641f24ae83637ab66a2cca9c378b9f", "0xdef1c0ded9bec7f1a1670819833240f027b25eff",
    "0x66a9893cc07d91d95644aedd05d03f95e1dba8af", "0x00000000009726632680fb29d3f7a9734e3010e2",
    "0x6131b5fae19ea4f9d964eac0408e4408b66337b5"}


def l1_not_router(w):
    """auditor L1 triple search, but the attacker leg must NOT be a direct public-router call."""
    txs = J._txs(w); unknown = False
    for i, a in enumerate(txs):
        if J._h(a.get("to")) in PUBLIC_ROUTERS:
            continue
        for j in range(i + 1, len(txs)):
            v = txs[j]; ga, gv = J._gp(a), J._gp(v)
            if ga is None or gv is None or not ga > gv or J._h(a.get("from")) == J._h(v.get("from")) or a.get("blockNumber") != v.get("blockNumber"):
                continue
            for p in txs[j + 1:]:
                if p.get("blockNumber") != v.get("blockNumber"):
                    continue
                ta, tp = J._tokens(a), J._tokens(p)
                if ta is None or tp is None:
                    unknown = True; continue
                if ta & tp:
                    return "pass", "sandwich triple, attacker not a public router"
    return ("abstain", "token data missing") if unknown else ("veto", "no sandwich triple whose attacker leg is a bot contract (not a public router)")


def l7_non_weth(w):
    """auditor L7 check, but WETH wrap/unwrap (mint/burn of WETH) is not liquidation evidence."""
    txs = J._txs(w)
    if not any(t.get("token_transfers") for t in txs):
        return "abstain", "no token transfer data"
    for t in txs:
        for tr in t.get("token_transfers") or []:
            if not isinstance(tr, dict):
                continue
            tok = J._h((tr.get("rawContract") or {}).get("address"))
            if J.ZERO in (J._h(tr.get("from")), J._h(tr.get("to"))) and tok != WETH:
                return "pass", "non-WETH mint/burn transfer"
            if tok in J.L7_LENDING:
                return "pass", "lending-token transfer"
    return "veto", "no non-WETH mint/burn or lending-token transfer"


# cycle 2 audit: L4 alarms were pairs of ordinary users calling swap aggregators (addresses taken from those windows)
AGGREGATORS_C2 = PUBLIC_ROUTERS | {"0x111111125421ca6dc452d289314280a0f8842a65",   # 1inch v6
                                   "0x1231deb6f5749ef6ce6943a275a1d3e7486f4eae"}   # LI.FI diamond


def l4_not_aggregator(w):
    """auditor L4 pair search (same contract + same function, different senders, attacker gasPrice >= victim),
    but the shared contract must not be a public swap router/aggregator (real L4: 2810/2810 target the OpenSea exchange)."""
    txs = [t for t in J._txs(w) if J._h(t.get("to")) not in AGGREGATORS_C2]
    if J._pair_front(txs, gp_strict=False, same_to=True, same_sel=True, nongeneric=True):
        return "pass", "same-contract same-function pair on a non-aggregator contract"
    return "veto", "no front-run pair outside public swap routers/aggregators"


_REC = None


def _receipts():
    """receipt topics: live cache + test/val validation receipts (fetched by l67_tool / fetch_val_l67.py)."""
    global _REC
    if _REC is None:
        import log_tool as l67_tool
        _REC = l67_tool.load_cache([__import__('paths').TEST_RECEIPTS, __import__('paths').VAL_RECEIPTS])
    return _REC


def reload_receipts():
    global _REC
    _REC = None


def add_receipts(rec):
    """make newly fetched / reused receipts visible to the receipt-based rules IN MEMORY (same entries
    reload_receipts() + a re-read of every cache file would give, without re-reading ~107 MB per L6/L7 answer)."""
    _receipts().update(rec or {})


def l67_liq_event(w):
    """L6 and L7 both contain a liquidation by definition: no Aave/Compound liquidation event log in any tx -> veto."""
    import log_tool as l67_tool
    rec = _receipts()
    txs = [t for t in w.get("transactions") or [] if isinstance(t, dict)]
    if any(J._h(t.get("hash")) not in rec for t in txs):
        return "abstain", "receipts missing"
    if any(lg["t"] and lg["t"][0] in l67_tool.LIQ for t in txs for lg in rec[J._h(t.get("hash"))]["logs"]):
        return "pass", "liquidation event present"
    return "veto", "no liquidation event log in any tx of the window"


# "judge_v2" = the auditor's own check for the class (agent/auditor.py), run inside the agent as a guard rule
CHECKS = {"judge_v2": None, "l1_not_router": l1_not_router, "l7_non_weth": l7_non_weth, "l67_liq_event": l67_liq_event, "l4_not_aggregator": l4_not_aggregator}
import live_rules as _LR                                   # live feedback-loop cycles (candidate checks)
CHECKS.update(_LR.CHECKS)


def run_check(name, w, label):
    if name == "judge_v2":
        return J.judge(w, label)
    return CHECKS[name](w)


def load_rules(upto_cycle=None):
    rules = json.load(open(RULES)) if RULES.exists() else []
    return [r for r in rules if upto_cycle is None or r["added_after_cycle"] <= upto_cycle]


def apply(window, label, rules):
    """returns (new_label, rule_id or None). A rule with "action": "relabel_on_veto" (live cycles) does not veto: when
    another rule vetoes this label and the relabel rule's check passes, the window is re-checked as label "to"."""
    lab = str(label)
    veto_rules = [r for r in rules if r.get("action") != "relabel_on_veto"]
    for r in veto_rules:
        if r["label"] == lab and run_check(r["check"], window, lab)[0] == "veto":
            for q in rules:
                if q.get("action") == "relabel_on_veto" and q["label"] == lab and run_check(q["check"], window, q["to"])[0] == "pass":
                    new, rid = apply(window, q["to"], [x for x in rules if x is not q])
                    return new, q["id"] + (f">{rid}" if rid else "")
            return "benign", r["id"]
    return lab, None


# ---- cycle 3: checks on the transactions the MODEL NAMES (roles), not just the window -------------------------
def _tx(w, h):
    h = J._h(h)
    return next((t for t in w.get("transactions") or [] if isinstance(t, dict) and J._h(t.get("hash")) == h), None) if h else None


def l1_claimed(w, roles):
    """real L1 (2000/2000 with true roles): attacker, victim, profit in the SAME block, order A<V<P,
    attacker gasPrice > victim gasPrice, attacker and victim from different senders."""
    roles = roles or {}
    a, v, p = (_tx(w, roles.get(k)) for k in ("attacker_tx", "victim_tx", "profit_tx"))
    if a is None or v is None or p is None:
        return "veto", "claimed attacker/victim/profit tx missing from window"
    ga, gv = J._gp(a), J._gp(v)
    if not (a.get("blockNumber") == v.get("blockNumber") == p.get("blockNumber")):
        return "veto", "claimed legs not in the same block"
    if not (J._key(a) < J._key(v) < J._key(p)):
        return "veto", "claimed legs not ordered attacker < victim < profit"
    if J._h(a.get("from")) == J._h(v.get("from")):
        return "veto", "claimed attacker and victim have the same sender"
    if ga is None or gv is None or not ga > gv:
        return "veto", "claimed attacker gasPrice not above victim"
    return "pass", "claimed sandwich legs consistent"


def l0_claimed(w, roles):
    """real L0 (2000/2000 with true roles): different senders, attacker before victim, attacker gasPrice > victim."""
    roles = roles or {}
    a, v = _tx(w, roles.get("attacker_tx")), _tx(w, roles.get("victim_tx"))
    if a is None or v is None:
        return "veto", "claimed attacker/victim tx missing from window"
    ga, gv = J._gp(a), J._gp(v)
    if J._h(a.get("from")) == J._h(v.get("from")):
        return "veto", "claimed attacker and victim have the same sender"
    if not J._key(a) < J._key(v):
        return "veto", "claimed attacker not before victim"
    if ga is None or gv is None or not ga > gv:
        return "veto", "claimed attacker gasPrice not above victim"
    return "pass", "claimed front-run legs consistent"


ROLE_CHECKS = {"l1_claimed": l1_claimed, "l0_claimed": l0_claimed}


def apply_with_roles(window, label, rules, roles):
    """window rules first (apply), then role rules (need the model's named txs)."""
    lab, rid = apply(window, label, [r for r in rules if r["check"] not in ROLE_CHECKS])
    if rid:
        return lab, rid
    for r in rules:
        if r["check"] in ROLE_CHECKS and r["label"] == lab and ROLE_CHECKS[r["check"]](window, roles)[0] == "veto":
            return "benign", r["id"]
    return lab, None


def same_sender_claimed(w, roles):
    """minimal role check: claimed attacker and victim sent by the SAME address (impossible for L0/L1 by definition)."""
    roles = roles or {}
    a, v = _tx(w, roles.get("attacker_tx")), _tx(w, roles.get("victim_tx"))
    if a is not None and v is not None and J._h(a.get("from")) == J._h(v.get("from")):
        return "veto", "claimed attacker and victim have the same sender"
    return "pass", "senders differ or not resolvable"


ROLE_CHECKS["same_sender_claimed"] = same_sender_claimed
