"""Referee v2 (2026-10-04): window-level, role-independent, model-visible evidence checks.

Why: the frozen referee (lesson_store.DIAGNOSE_BY_LABEL / confidence_gate) rejects 53-100% of REAL
labeled L3/L4/L6/L7 attacks even when given the ground-truth roles (it needs NFT-transfer logs and
oracle/liquidation flags that the labeled data - and so the model - never had), and its claimed-role
checks fail whenever the model names the wrong tx even with the right label.

Each check asks: "does ANY pattern this label requires exist in the window?", using only fields the
model sees in training and live (from/to/input selector/order/gasPrice/gas/gasUsed/status/token_transfers).
The ground-truth 'role' field is never read. Missing data -> ABSTAIN (never veto on absent evidence).

judge(window, label) -> ("pass" | "veto" | "abstain", reason)
  pass    = a pattern consistent with the label exists -> keep the alarm, not a confirmed mistake
  veto    = no such pattern -> confirmed false alarm (demote to benign; usable as a training correction)
  abstain = cannot judge from visible data -> keep the alarm, NOT a confirmed mistake, never trained on
Thresholds below are derived from raft_splits_v19 train ground truth (see profile_labels.py / validate.py).
"""
import sys as _sys, pathlib as _pl  # repository bootstrap: put paths.py and all section folders on sys.path
_sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / 'paths.py').exists())))
import paths as _paths; _paths.add_to_sys_path()
import json
from pathlib import Path

ZERO = "0x0000000000000000000000000000000000000000"
ORACLE_SELECTORS = {"0xc9807539", "0x202ee0ed"}           # 1397/1397 real L6 oracle txs
OVERBID_SELECTOR = "0x659dd2b4"                           # Nouns/Lil Nouns createBid
AUCTION_PROXIES = {"0x830bd73e4184cef73443c15111a1df14e495c706",   # Nouns
                   "0x55e0f7a3bb39a28bd7bcc458e04b3cf00ad3219e"}   # Lil Nouns
GENERIC_SELECTORS = {"", "0x", "0xa9059cbb", "0x095ea7b3", "0x23b872dd"}  # plain/ERC20 transfer/approve
L2_MIN_GAS_USED = 90_000      # real L2 attacker txs: 1st pct gasUsed 125k; 90k keeps the 99k gas-stuffers in
L2_MIN_EFFICIENCY = 0.99      # real L2 attacker txs: 1st pct gasUsed/gas = 0.9993
_LEND = __import__('paths').L7_LENDING_ADDRS
L7_LENDING = {a.lower() for a in json.load(open(_LEND))} if _LEND.exists() else set()


def _h(x):
    return (x or "").lower()


def _sel(t):
    return (t.get("input") or "")[:10].lower()


def _key(t):
    return (t.get("blockNumber") or 0, t.get("transactionIndex") or 0)


def _gp(t):
    try:
        return int(t.get("gasPrice"))
    except (TypeError, ValueError):
        return None


def _txs(w):
    return sorted([t for t in (w or {}).get("transactions") or [] if isinstance(t, dict)], key=_key)


def _tokens(t):
    """non-native token contracts in this tx's transfers; None = no transfer data at all."""
    trs = t.get("token_transfers")
    if not trs:
        return None
    out = set()
    for tr in trs:
        if isinstance(tr, dict) and not tr.get("isNativeTransfer"):
            a = _h((tr.get("rawContract") or {}).get("address"))
            if a and a not in ("0xeth", "eth"):
                out.add(a)
    return out


def _pair_front(txs, gp_strict, same_to=False, same_sel=False, nongeneric=False):
    for i, a in enumerate(txs):
        ga = _gp(a)
        for v in txs[i + 1:]:
            gv = _gp(v)
            if _h(a.get("from")) == _h(v.get("from")) or ga is None or gv is None:
                continue
            if (ga > gv) if gp_strict else (ga >= gv):
                if same_to and _h(a.get("to")) != _h(v.get("to")):
                    continue
                if same_sel and _sel(a) != _sel(v):
                    continue
                if nongeneric and _sel(a) in GENERIC_SELECTORS:
                    continue
                return a, v
    return None


def check_l0(w):
    txs = _txs(w)
    for i, a in enumerate(txs):
        if _sel(a) in ("", "0x"):
            continue
        for v in txs[i + 1:]:
            ga, gv = _gp(a), _gp(v)
            if ga is not None and gv is not None and _h(a.get("from")) != _h(v.get("from")) and ga > gv:
                return "pass", "front-run pair"
    return "veto", "no pair: different senders, earlier tx with calldata and strictly higher gasPrice"


def check_l1(w):
    txs = _txs(w)
    unknown_token = False
    for i, a in enumerate(txs):
        for j in range(i + 1, len(txs)):
            v = txs[j]
            ga, gv = _gp(a), _gp(v)
            if ga is None or gv is None or not ga > gv or _h(a.get("from")) == _h(v.get("from")):
                continue
            if a.get("blockNumber") != v.get("blockNumber"):
                continue
            for p in txs[j + 1:]:
                if p.get("blockNumber") != v.get("blockNumber"):
                    continue
                ta, tp = _tokens(a), _tokens(p)
                if ta is None or tp is None:
                    unknown_token = True
                    continue
                if ta & tp:
                    return "pass", "sandwich triple with shared token"
    if unknown_token:
        return "abstain", "sandwich geometry exists but token transfers missing"
    return "veto", "no same-block A<V<P with higher attacker gasPrice and shared token"


def check_l2(w):
    n_ok = n_unknown = 0
    for t in _txs(w):
        try:
            gas = float(t.get("gas") or 0)
        except (TypeError, ValueError):
            gas = 0
        gu = t.get("gasUsed")
        if gu is None:
            n_unknown += gas >= L2_MIN_GAS_USED
            continue
        gu = float(gu)
        if gu >= L2_MIN_GAS_USED and gas > 0 and gu / gas > L2_MIN_EFFICIENCY:
            n_ok += 1
    if n_ok >= 2:
        return "pass", f"{n_ok} high-gas full-limit txs"
    if n_ok + n_unknown >= 2:
        return "abstain", "gasUsed missing on candidate txs"
    return "veto", f"<2 txs with gasUsed>={L2_MIN_GAS_USED} at >{L2_MIN_EFFICIENCY:.0%} of limit"


def check_l3(w):
    if _pair_front(_txs(w), gp_strict=False, same_to=True, nongeneric=True):
        return "pass", "two senders calling the same contract (non-transfer), earlier one paying >= gas"
    return "veto", "no same-contract non-transfer pair with different senders and attacker gasPrice >= victim"


def check_l4(w):
    if _pair_front(_txs(w), gp_strict=False, same_to=True, same_sel=True, nongeneric=True):
        return "pass", "same contract + same function by two senders, earlier one paying >= gas"
    return "veto", "no same-contract same-function pair with different senders and attacker gasPrice >= victim"


def check_l5(w):
    bids = [t for t in _txs(w) if _sel(t) == OVERBID_SELECTOR and _h(t.get("to")) in AUCTION_PROXIES]
    for i, v in enumerate(bids):
        for a in bids[i + 1:]:
            if _h(a.get("from")) != _h(v.get("from")) and _h(a.get("to")) == _h(v.get("to")) and a.get("status", 1) != 0:
                return "pass", "two createBid calls, later one succeeded"
    return "veto", "no pair of createBid calls on a Nouns/Lil Nouns auction by different senders"


def check_l6(w):
    txs = _txs(w)
    for i, o in enumerate(txs):
        if _sel(o) in ORACLE_SELECTORS:
            if any(_h(t.get("from")) != _h(o.get("from")) for t in txs[i + 1:]):
                return "pass", "oracle update followed by another sender's tx"
    return "veto", "no oracle-update tx (0xc9807539/0x202ee0ed) followed by another sender"


def check_l7(w):
    txs = _txs(w)
    if not any(t.get("token_transfers") for t in txs):
        return "abstain", "no token transfer data in window"
    for t in txs:
        for tr in t.get("token_transfers") or []:
            if not isinstance(tr, dict):
                continue
            if ZERO in (_h(tr.get("from")), _h(tr.get("to"))):
                return "pass", "mint/burn transfer present"
            if _h((tr.get("rawContract") or {}).get("address")) in L7_LENDING:
                return "pass", "lending-token transfer present"
    return "veto", "no mint/burn or lending-token transfer in window"


CHECKS = {"0": check_l0, "1": check_l1, "2": check_l2, "3": check_l3, "4": check_l4,
          "5": check_l5, "6": check_l6, "7": check_l7}


def judge(window, label):
    lab = str(label).strip().lower()
    if lab not in CHECKS:
        return "abstain", f"no check for label {lab}"
    return CHECKS[lab](window)
