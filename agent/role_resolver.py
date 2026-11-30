"""Role resolver (added 9 Oct 2026).

Runs AFTER the label is decided (by v23 + guard rules) and never changes it. Given a window and its
label, it names the attacker / victim / profit / oracle transactions.

Why: v23 names the right label but often the wrong transaction (tier-2 attacker hash correct 51.7 %).
The prompt shows each call only as length + function selector and the model was trained against one
gold pair per case, so it picks a plausible neighbour (see methodology / FOLDER_SUMMARY 09 §3b).

How: for every transaction in the window, features are computed from fields the stored window already
holds (full calldata, sender/receiver, gas price, gas used, status, block and position, token transfers).
One gradient-boosted classifier per (label, role) scores each transaction; the highest score wins.
Stage 1 picks the attacker; stage 2 picks the other roles with extra features relative to that attacker
(order, same sender, same contract/function, gas, block). Trained on raft_splits_v19 TRAIN only, tuned
on VAL, and scored on TEST once.

Roles per label (gold schema): L0 attacker+victim, L1 attacker+victim+profit, L2 attacker,
L3 attacker+victim, L4 attacker+victim, L5 attacker+victim, L6 attacker+oracle, L7 attacker.
"""
from __future__ import annotations
import sys as _sys, pathlib as _pl  # repository bootstrap: put paths.py and all section folders on sys.path
_sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / 'paths.py').exists())))
import paths as _paths; _paths.add_to_sys_path()
import json
import math
import pickle
from collections import Counter
import re
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
LIQ_TOPICS = {"0x56864757fd5b1fc9f38f5f3a981cd8ae512ce41b902cf73fc506ee369c6bc237",   # Aave v1 LiquidationCall
              "0xe413a321e8681d831f4dbccbca790d2952b56f977908e45be37335533e005286",   # Aave v2 LiquidationCall
              "0x298637f684da70674f26509b10f07ec2fbc77a335ab1e7d6215a4b2484d8bb52"}   # Compound LiquidateBorrow
AAVE_TOPICS = {"0x56864757fd5b1fc9f38f5f3a981cd8ae512ce41b902cf73fc506ee369c6bc237",
               "0xe413a321e8681d831f4dbccbca790d2952b56f977908e45be37335533e005286"}
ANSWER_UPDATED = "0x0559884fd3a460db3073b7fc896cc77986f16e378210ded43186175bf646fc5f"
_DESC = _SYM = None


def _maps():
    """stage-2 maps: oracle feed address -> 'BASE / QUOTE', asset address -> symbol (used by rule H5)."""
    global _DESC, _SYM
    if _DESC is None:
        d = __import__('paths').REFERENCE
        _DESC = {k.lower(): v for k, v in json.load(open(d / "oracle_contract_descriptions.json")).items() if v}
        _SYM = {k.lower(): v.upper() for k, v in json.load(open(d / "asset_address_symbols.json")).items() if v}
    return _DESC, _SYM


_N = {"WETH": "ETH", "WBTC": "BTC"}


def _feed_assets(logs):
    desc, _ = _maps()
    return {_N.get(b, b) for b in (re.split(r"\s*/\s*", desc.get((lg.get("a") or "").lower(), ""))[0].upper()
                                   for lg in logs if lg["t"] and lg["t"][0] == ANSWER_UPDATED) if b}


def _liq_assets(logs):
    _, sym = _maps()
    out = set()
    for lg in logs:
        if not lg["t"] or lg["t"][0] not in LIQ_TOPICS:
            continue
        addrs = ["0x" + tp[-40:].lower() for tp in lg["t"][1:3]] if lg["t"][0] in AAVE_TOPICS else [(lg.get("a") or "").lower()]
        out |= {_N.get(sym[a], sym[a]) for a in addrs if a in sym}
    return out


def _has_liq(logs):
    return any(lg["t"] and lg["t"][0] in LIQ_TOPICS for lg in logs)

ZERO = "0x0000000000000000000000000000000000000000"
ORACLE_SELECTORS = {"c9807539", "202ee0ed"}
OVERBID_SELECTOR = "659dd2b4"
GENERIC = {"", "a9059cbb", "095ea7b3", "23b872dd"}
ROLES_BY_LABEL = {"0": ["victim_tx"], "1": ["victim_tx", "profit_tx"], "2": [], "3": ["victim_tx"],
                  "4": ["victim_tx"], "5": ["victim_tx"], "6": ["oracle_tx"], "7": []}
LABELS = list(ROLES_BY_LABEL)


def _h(x):
    return (x or "").lower() if isinstance(x, str) else ""


def _int(x):
    try:
        if isinstance(x, str) and x.lower().startswith("0x"):
            return int(x, 16)
        return int(float(x))
    except (TypeError, ValueError):
        return None


def _hex(t):
    s = t.get("input") or ""
    s = s[2:] if s[:2].lower() == "0x" else s
    return s.lower()


def _sel(t):
    return _hex(t)[:8]


def _words(t):
    """32-byte argument words of the calldata (after the selector)."""
    s = _hex(t)[8:]
    return {s[i:i + 64] for i in range(0, len(s) - 63, 64)} - {"0" * 64}


def _tokens(t):
    trs = t.get("token_transfers")
    if isinstance(trs, str):
        return set(), 0, 0
    out, n, mint = set(), 0, 0
    for tr in trs or []:
        if not isinstance(tr, dict):
            continue
        n += 1
        a = _h((tr.get("rawContract") or {}).get("address"))
        if a and not tr.get("isNativeTransfer"):
            out.add(a)
        mint += ZERO in (_h(tr.get("from")), _h(tr.get("to")))
    return out, n, mint


def order(w):
    txs = [t for t in (w.get("transactions") or []) if isinstance(t, dict)]
    return sorted(txs, key=lambda t: (_int(t.get("blockNumber")) or 0, _int(t.get("transactionIndex")) or 0))


def _base(txs):
    n = len(txs)
    gp = [(_int(t.get("gasPrice")) or 0) for t in txs]
    gpr = np.argsort(np.argsort([-g for g in gp]))
    med = float(np.median(gp)) or 1.0
    blocks = [(_int(t.get("blockNumber")) or 0) for t in txs]
    b0 = min(blocks) if blocks else 0
    senders = Counter(_h(t.get("from")) for t in txs)
    tos = Counter(_h(t.get("to")) for t in txs)
    sels = Counter(_sel(t) for t in txs)
    tosel = Counter((_h(t.get("to")), _sel(t)) for t in txs)
    words = [_words(t) for t in txs]
    toks = [_tokens(t) for t in txs]
    feats = []
    for i, t in enumerate(txs):
        g = gp[i]; gas = _int(t.get("gas")) or 0; gu = _int(t.get("gasUsed"))
        k = (_h(t.get("to")), _sel(t))
        grp = [j for j in range(n) if (_h(txs[j].get("to")), _sel(txs[j])) == k]
        grp_pos = grp.index(i) / max(1, len(grp) - 1) if len(grp) > 1 else 0.0
        grp_gp_rank = sorted(grp, key=lambda j: -gp[j]).index(i) / max(1, len(grp) - 1) if len(grp) > 1 else 0.0
        # calldata argument overlap with another sender's tx (displacement copies the victim's arguments)
        ov = max([len(words[i] & words[j]) / max(1, len(words[j])) for j in range(n)
                  if j != i and _h(txs[j].get("from")) != _h(t.get("from")) and words[j]] or [0.0])
        same_sender_same_block = sum(1 for j in range(n) if j != i and _h(txs[j].get("from")) == _h(t.get("from"))
                                     and blocks[j] == blocks[i])
        tok_share = sum(1 for j in range(n) if j != i and toks[i][0] and (toks[i][0] & toks[j][0]))
        val = _int(t.get("value")) or 0
        feats.append([
            i / max(1, n - 1), i, n - 1 - i, n,
            gpr[i] / max(1, n - 1), math.log1p(g / 1e9), g / med if med else 0.0, float(g == max(gp)),
            math.log1p(gas), -1.0 if gu is None else math.log1p(gu), -1.0 if (gu is None or not gas) else gu / gas,
            float(_int(t.get("status")) == 0), float(_int(t.get("status")) is None),
            math.log1p(val / 1e15), float(val > 0),
            math.log1p(len(_hex(t))), float(_sel(t) in GENERIC), float(_sel(t) in ORACLE_SELECTORS), float(_sel(t) == OVERBID_SELECTOR),
            sels[_sel(t)] / n, tos[_h(t.get("to"))] / n, tosel[k] / n, len(grp), grp_pos, grp_gp_rank,
            senders[_h(t.get("from"))], same_sender_same_block, blocks[i] - b0, sum(1 for b in blocks if b == blocks[i]) / n,
            ov, float(bool(toks[i][1])), math.log1p(toks[i][1]), float(toks[i][2] > 0), tok_share,
        ])
    return feats, gp, blocks, toks


def _rel(txs, i, a, gp, blocks, toks):
    """features of tx i relative to the chosen attacker a."""
    t, x = txs[i], txs[a]
    ga = gp[a] or 1
    return [i - a, float(i > a), float(blocks[i] == blocks[a]), blocks[i] - blocks[a],
            float(_h(t.get("from")) == _h(x.get("from"))), float(_h(t.get("to")) == _h(x.get("to"))),
            float(_sel(t) == _sel(x)), gp[i] / ga, float(gp[i] <= gp[a]),
            float(bool(toks[i][0] & toks[a][0])), float(_h(t.get("to")) == _h(x.get("from"))),
            float(_h(t.get("from")) == _h(x.get("to")))]


def _gold(w):
    g = w.get("roles") or {}
    gall = {_h(x) for x in (g.get("attacker_tx_all") or [])} | ({_h(g["attacker_tx"])} if g.get("attacker_tx") else set())
    return g, gall - {""}


def training_rows(windows):
    """rows[(label, role)] = (X, y, group) ; attacker uses stage-1 features, others stage-2 with the GOLD attacker."""
    rows = {}
    for w in windows:
        lab = str(w.get("label"))
        if lab not in ROLES_BY_LABEL:
            continue
        txs = order(w)
        if len(txs) < 2:
            continue
        g, gall = _gold(w)
        hashes = [_h(t.get("hash")) for t in txs]
        if not (gall & set(hashes)):
            continue
        base, gp, blocks, toks = _base(txs)
        gid = w["window_id"]
        r = rows.setdefault((lab, "attacker_tx"), ([], [], []))
        for i in range(len(txs)):
            r[0].append(base[i]); r[1].append(int(hashes[i] in gall)); r[2].append(gid)
        a = hashes.index(_h(g.get("attacker_tx"))) if _h(g.get("attacker_tx")) in hashes else hashes.index(next(iter(gall & set(hashes))))
        for role in ROLES_BY_LABEL[lab]:
            gk = _h(g.get(role))
            if gk not in hashes:
                continue
            r = rows.setdefault((lab, role), ([], [], []))
            for i in range(len(txs)):
                if i == a:
                    continue
                r[0].append(base[i] + _rel(txs, i, a, gp, blocks, toks)); r[1].append(int(hashes[i] == gk)); r[2].append(gid)
    return {k: (np.array(v[0], dtype=float), np.array(v[1]), v[2]) for k, v in rows.items()}


class RoleResolver:
    def __init__(self, models=None, params=None):
        self.models = models or {}
        # tuned on VALIDATION (tune_tags_abstain.py):
        #   tag_thr[label]        -> also tag as attacker every transaction whose attacker score >= threshold
        #                            (attacks with several attacker legs, e.g. L2 floods); the top one is always tagged
        #   abstain["label|role"] -> name no victim/profit/oracle when the best score for that role is below threshold
        self.params = params or {"tag_thr": {}, "abstain": {}}

    def fit(self, windows, **gb):
        from sklearn.ensemble import HistGradientBoostingClassifier
        for key, (X, y, _) in training_rows(windows).items():
            if y.sum() == 0 or y.sum() == len(y):
                continue
            m = HistGradientBoostingClassifier(random_state=0, **gb)
            m.fit(X, y)
            self.models[key] = m
        return self

    def resolve(self, w, label, receipts=None, return_scores=False):
        """returns {attacker_tx, victim_tx, profit_tx, oracle_tx} (hashes or None). Label is never changed.
        receipts: optional {tx_hash: {"logs": [{"a": address, "t": [topics]}]}} (the live agent fetches these for
        L6/L7 alarms). With receipts, L6/L7 attacker candidates are restricted to transactions that emit a
        liquidation event, and for L6 additionally to liquidations whose collateral/debt asset is the asset priced
        by an oracle update earlier in the window (stage-2 rule H5)."""
        lab = str(label)
        out = {"attacker_tx": None, "victim_tx": None, "profit_tx": None, "oracle_tx": None, "attacker_tx_all": []}
        txs = order(w)
        if lab not in ROLES_BY_LABEL or len(txs) < 2 or (lab, "attacker_tx") not in self.models:
            return (out, {}, {}) if return_scores else out
        hashes = [_h(t.get("hash")) for t in txs]
        base, gp, blocks, toks = _base(txs)
        p = self.models[(lab, "attacker_tx")].predict_proba(np.array(base, dtype=float))[:, 1]
        allowed = self._receipt_candidates(lab, hashes, receipts)
        if allowed:
            p = np.where([i in allowed for i in range(len(hashes))], p, -1.0)
        a = int(np.argmax(p))
        out["attacker_tx"] = hashes[a]
        thr = self.params.get("tag_thr", {}).get(lab)
        out["attacker_tx_all"] = [hashes[a]] + ([hashes[i] for i in np.argsort(-p) if i != a and p[i] >= thr] if thr is not None else [])
        scores = {"attacker_tx": float(p[a])}
        for role in ROLES_BY_LABEL[lab]:
            m = self.models.get((lab, role))
            if m is None:
                continue
            idx = [i for i in range(len(txs)) if i != a]
            X = np.array([base[i] + _rel(txs, i, a, gp, blocks, toks) for i in idx], dtype=float)
            q = m.predict_proba(X)[:, 1]
            j = int(np.argmax(q)); scores[role] = float(q[j])
            tau = self.params.get("abstain", {}).get(f"{lab}|{role}")
            out[role] = None if (tau is not None and q[j] < tau) else hashes[idx[j]]
        if return_scores:
            return out, scores, dict(zip(hashes, map(float, p)))
        return out

    @staticmethod
    def _receipt_candidates(lab, hashes, receipts):
        if lab not in ("6", "7") or not receipts or not all(h in receipts for h in hashes):
            return None
        logs = [receipts[h].get("logs") or [] for h in hashes]
        liq = [i for i in range(len(hashes)) if _has_liq(logs[i])]
        if lab == "6":
            for o in range(len(hashes)):
                fa = _feed_assets(logs[o])
                if fa:
                    m = [i for i in liq if i > o and _liq_assets(logs[i]) & fa]
                    if m:
                        liq = m
                        break
        return set(liq) or None

    def save(self, path):
        pickle.dump(self.models, open(path, "wb"))

    @classmethod
    def load(cls, path, params_path=None):
        params = json.load(open(params_path)) if params_path and Path(params_path).exists() else None
        return cls(pickle.load(open(path, "rb")), params)
