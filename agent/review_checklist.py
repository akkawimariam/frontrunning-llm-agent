"""Fixed per-class review checklist for published alarms of the feedback loop (originally review_standard.py).
Frozen before the first live cycle and validated on labelled test windows (evaluation/validate_review_checklist.py).

Role in the review procedure (docs/REVIEW_PROCEDURE.md): the auditor (auditor.py) checks every published alarm and
its vetoes are confirmed mistakes. According to the first author, during each cycle she reviewed by hand the published
alarms that passed the auditor, using this checklist, and this script was run on them as a consistency check of her
verdicts; the two agreed. The per-alarm verdicts recorded in lv<k>_review.jsonl ("review", "verdict") are this
script's output. The pooled rates over all 2,480 raw live alarms (evaluation/live_alarm_rates.py) were computed by the
auditor plus this script, not by manual review.

review(window, label, roles, receipts) -> ("consistent" | "mistake" | "unclear", reason)
  roles    = role resolver output for the published label (attacker_tx, victim_tx, profit_tx, oracle_tx, attacker_tx_all)
  receipts = {hash: {"logs": [{"a", "t"}]}} or None
A published alarm is a CONFIRMED MISTAKE if the frozen auditor vetoes it, or if this checklist finds that the named
evidence contradicts the label's definition. 'unclear' = the data needed to decide are missing (not counted)."""
import sys as _sys, pathlib as _pl  # repository bootstrap: put paths.py and all section folders on sys.path
_sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / 'paths.py').exists())))
import paths as _paths; _paths.add_to_sys_path()
import sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
import auditor as J

ROUTERS = {"0x7a250d5630b4cf539739df2c5dacb4c659f2488d", "0xe592427a0aece92de3edee1f18e0157c05861564",
           "0x68b3465833fb72a70ecdf485e0e4c7bd8665fc45", "0xef1c6e67703c7bd7107eed8303fbe6ec2554bf6b",
           "0x3fc91a3afd70395cd496c647d5a6cc9d4b2b7fad", "0x66a9893cc07d91d95644aedd05d03f95e1dba8af",
           "0x1111111254eeb25477b68fb85ed929f73a960582", "0x1111111254fb6c44bac0bed2854e76f90643097d",
           "0x111111125421ca6dc452d289314280a0f8842a65", "0xdef1c0ded9bec7f1a1670819833240f027b25eff",
           "0x1231deb6f5749ef6ce6943a275a1d3e7486f4eae", "0xd9e1ce17f2641f24ae83637ab66a2cca9c378b9f",
           "0x00000000009726632680fb29d3f7a9734e3010e2", "0x6131b5fae19ea4f9d964eac0408e4408b66337b5"}
LIQ = {"0x56864757fd5b1fc9f38f5f3a981cd8ae512ce41b902cf73fc506ee369c6bc237",
       "0xe413a321e8681d831f4dbccbca790d2952b56f977908e45be37335533e005286",
       "0x298637f684da70674f26509b10f07ec2fbc77a335ab1e7d6215a4b2484d8bb52"}
h = J._h


def _pos(t):
    return (J._key(t)[0] and int(J._key(t)[0]) or 0, int(J._key(t)[1] or 0))


def _st(t):
    s = t.get("status")
    try:
        return int(s, 16) if isinstance(s, str) and s.startswith("0x") else int(s)
    except (TypeError, ValueError):
        return None


def _args(t):
    """32-byte calldata arguments after the 4-byte selector (zero words ignored)"""
    x = (t.get("input") or "").lower()
    x = x[2:] if x.startswith("0x") else x
    x = x[8:]
    return {x[i:i + 64] for i in range(0, len(x) - 63, 64)} - {"0" * 64}


def review(window, label, roles, receipts=None):
    lab = str(label)
    T = {h(t.get("hash")): t for t in window.get("transactions") or []}
    a, v, p = T.get(roles.get("attacker_tx")), T.get(roles.get("victim_tx")), T.get(roles.get("profit_tx"))
    gp, frm, to, sel = J._gp, lambda t: h(t.get("from")), lambda t: h(t.get("to")), J._sel
    if lab in ("0", "3", "4", "5"):
        if not (a and v):
            return "mistake", "no victim transaction could be named"
        if frm(a) == frm(v):
            return "mistake", "attacker and victim are the same sender"
        if lab != "5" and _pos(a) >= _pos(v):      # L5 overbid: the attacker bids AFTER the victim
            return "mistake", "attacker is not before the victim"
    if lab == "0":   # Torres displacement as labelled: attacker earlier, strictly higher gas price, victim reverted (84 %) or copied
        if (gp(a) or 0) <= (gp(v) or 0):
            return "mistake", "attacker does not outbid the victim's gas price"
        if to(a) in ROUTERS and to(v) in ROUTERS:
            return "mistake", "both are ordinary public-router swaps"
        ta, tv = J._tokens(a), J._tokens(v)
        if _st(v) != 0 and not (_args(a) & _args(v)) and not (ta and tv and ta & tv):
            return "mistake", "victim succeeded and shares no calldata argument or token with the attacker"
        return "consistent", "earlier higher-gas tx and a reverted / copied victim"
    if lab == "1":
        if not (a and v and p):
            return "mistake", "no complete front / victim / back triple could be named"
        if not (_pos(a) < _pos(v) < _pos(p)) or not (a.get("blockNumber") == v.get("blockNumber") == p.get("blockNumber")):
            return "mistake", "named legs are not front < victim < back in one block"
        if frm(a) != frm(p) and (to(a) != to(p) or to(a) in ROUTERS):
            return "mistake", "front and back legs are not the same actor"
        if to(a) in ROUTERS:
            return "mistake", "attacker leg is an ordinary public-router call"
        ta, tv, tp = J._tokens(a), J._tokens(v), J._tokens(p)
        if ta is None or tv is None or tp is None:
            return "unclear", "token transfers missing"
        if not (ta & tv) or not (ta & tp):
            return "mistake", "victim and back leg do not trade the front leg's token"
        return "consistent", "front / victim / back triple of one actor on a shared token"
    if lab == "2":
        legs = list(T.values())                       # flood = full-limit txs anywhere in the window
        heavy = [t for t in legs if (J._gp(t) is not None) and t.get("gasUsed") not in (None, "") and float(t.get("gas") or 0) > 0
                 and float(t["gasUsed"]) >= J.L2_MIN_GAS_USED and float(t["gasUsed"]) / float(t["gas"]) > J.L2_MIN_EFFICIENCY]
        if len(heavy) < 2:
            return "mistake", "fewer than 2 named attacker txs burn their full gas limit"
        if len({frm(t) for t in heavy}) > 1 and len({to(t) for t in heavy}) > 1:
            return "mistake", "flood txs share neither sender nor contract"
        return "consistent", "flood of full-limit txs by one actor"
    if lab in ("3", "4"):
        if to(a) != to(v) or sel(a) != sel(v):
            return "mistake", "attacker and victim do not call the same contract function"
        if lab == "4" and (to(v) in ROUTERS):
            return "mistake", "victim is a token-swap router/aggregator, not an NFT exchange"
        if (gp(a) or 0) < (gp(v) or 0):
            return "mistake", "attacker pays less gas than the victim"
        return "consistent", "same-function race won by the earlier, higher-gas sender"
    if lab == "5":
        if not (sel(a) == sel(v) == J.OVERBID_SELECTOR):
            return "mistake", "attacker and victim are not both createBid calls"
        if _pos(a) <= _pos(v):
            return "mistake", "overbid is not after the victim's bid"
        return "consistent", "two createBid calls by different senders, overbid after the victim"
    if lab in ("6", "7"):
        if not a:
            return "mistake", "no attacker named"
        if receipts is None or h(a.get("hash")) not in receipts:
            return "unclear", "no receipt for the attacker transaction"
        topics = [lg["t"][0] for lg in receipts[h(a.get("hash"))].get("logs") or [] if lg.get("t")]
        if not any(t0 in LIQ for t0 in topics):
            return "mistake", "attacker transaction emits no liquidation event"
        if lab == "6" and not (roles.get("oracle_tx") in T):
            return "mistake", "no oracle update named"
        return "consistent", "liquidation event in the attacker transaction"
    return "unclear", "unknown label"
