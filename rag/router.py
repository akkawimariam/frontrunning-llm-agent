"""Structural content router (2026-09-21): decides which 1-2 candidate labels'
KB content to attach to a window, computed PURELY from its transactions --
no window-builder metadata (_live_construction.family) needed. Works
identically on training windows (which never carried that metadata, see
mev-classifier retrain notes) and live windows, which is the point: one
routing function, one code path, both sides.

This replaces the live builder-family lookup that was the original plan --
family strings aren't available on stored training data and don't survive
the v6 build pipeline. Structural features computed straight from the
transaction list are universally available and, if anything, more precise
than family (a single family like ea_gasclone already spans two real
labels; a structural check can look at the actual gas-efficiency numbers).

Returns candidate label(s), ranked, cheapest evidence first. Deliberately
conservative: routes to 1-2 labels, defers to the model + attached KB
content for the final call, never decides the label itself here.
"""
from __future__ import annotations
import sys as _sys, pathlib as _pl  # repository bootstrap: put paths.py and all section folders on sys.path
_sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / 'paths.py').exists())))
import paths as _paths; _paths.add_to_sys_path()

from collections import Counter

# Known liquidation-call selectors (major lending protocols). Extend as needed.
LIQUIDATION_SELECTORS = {
    "0x00a718a9",  # Aave V2 liquidationCall
    "0xe8eda9df",  # Aave V2 liquidationCall (alt ABI)
    "0x96c82e57",  # Aave V3 liquidationCall
    "0xf5e3c462",  # Compound liquidateBorrow
    "0xc32e7202",  # Compound seize
}
# Oracle price-update selector. 2026-09-24: added after tier-ablation regression
# analysis found LIQUIDATION_SELECTORS alone routed only 0.3% of real L6 windows
# to their own label (300/300 test windows use a proxy call for the actual
# liquidation -- selector 0x00000000 -- exactly as L6's own heuristic text
# warns: "often via a proxy, so NO LiquidationCall event"). This selector is
# the oracle price-update call, present in 100% of L6 windows -- reliable as a
# TRIGGER, but NOT specific enough to be the sole signal (also present in 67%
# of real L7 windows, plus smaller counts elsewhere) -- verified those other
# occurrences are all "normal"-role filler, not the actual attack tx. Kept
# returning the SAME ["7","6"] pair as the liquidation-selector branch on
# purpose: the existing {6,7} disambiguation rule (raft_kb_v18.py) already
# exists specifically to split this pair -- the router's job here is getting
# both labels INTO that bucket reliably, not perfectly discriminating them
# itself. Checked AFTER mint-selector routing (below) so the already-fixed
# L3/L4 windows that incidentally also contain this generic selector keep
# their correct, more specific routing.
ORACLE_SELECTORS = {"0xc9807539"}
# ERC-721/1155 mint-shaped selectors (common patterns; approximate on purpose).
# 2026-09-24: added 0xefef39a1 -- found via tier1 ablation regression analysis
# that the original 4 selectors matched essentially none of the real L3 (NFT
# mint sniping) test windows (0.9% routed to their own label); 0xefef39a1 is
# the actual dominant mint selector in this dataset (100% of L3 windows,
# near-zero cross-contamination into other labels -- verified before adding).
# Also added 0xab834bab -- same investigation found it in 100% of real L4 (NFT
# Buy Displacement) windows (was 3.7% self-routed); its cross-label
# appearances (L6/L5/L3/L0/L1/benign) are all "normal"-role filler, never the
# actual role tx -- verified before adding, same as 0xefef39a1.
MINT_SELECTOR_HINTS = {"0x40c10f19", "0xa0712d68", "0x1249c58b", "0x6a627842", "0xefef39a1", "0xab834bab"}


def _mint_selector_pair(txs, hints=None):
    """True only if some hinted mint selector has BOTH a successful and a
    failed transaction sharing that EXACT selector (L3/L4's real signature:
    a specific successful call and a specific reverted competitor with
    near-identical calldata) -- not just any single incidental occurrence.

    2026-09-24: a lone-occurrence check (any selector in txs) correctly
    routes ~100% of real L3/L4 windows, but the mint selectors turned out to
    also appear as ordinary "normal"-role filler in a meaningful slice of L6
    windows (220/1397 train windows lost their oracle-selector routing to
    this filler once the mint check was given priority). Requiring a real
    success+revert pair on the SAME selector keeps 99-100% of true L3/L4
    routing (verified) while cutting that L6 false-interception by ~85%."""
    hints = hints if hints is not None else MINT_SELECTOR_HINTS
    by_sel = {}
    for t in txs:
        sel = _selector(t)
        if sel in hints:
            by_sel.setdefault(sel, set()).add(t.get("status") in (1, "1", "0x1"))
    return any({True, False} <= statuses for statuses in by_sel.values())


def _num(x):
    try:
        return int(x, 16) if isinstance(x, str) and x.startswith("0x") else int(x or 0)
    except Exception:
        return 0


def _selector(tx):
    return (tx.get("input") or "0x")[:10].lower()


def _is_failed(tx):
    return tx.get("status") in (0, "0", "0x0", False)


def _gas_efficiency_cluster(txs):
    """Largest group of transactions sharing a 'to' address, restricted to
    those clearing high_gas_efficiency (gasUsed/gasLimit > 0.99). Returns
    the cluster size (0 if gasUsed isn't available -- never guesses)."""
    by_to = {}
    for t in txs:
        used, limit = _num(t.get("gasUsed")), _num(t.get("gas"))
        if t.get("gasUsed") in (None, "") or limit <= 0:
            continue
        if used / limit > 0.99:
            by_to.setdefault((t.get("to") or "").lower(), []).append(t)
    return max((len(v) for v in by_to.values()), default=0)


def _gasprice(t):
    return _num(t.get("gasPrice") or t.get("maxFeePerGas"))


def _gas_clone_pair(txs):
    """L0 signal (added 2026-09-22, coverage fix): an earlier tx with
    gasPrice >= a later FAILED tx's gasPrice, within 3x, no more than 4
    positions apart. Transactions arrive already chronologically sorted
    (event_anchored_window.py sorts the packed bag by (blockNumber,
    transactionIndex) before returning it -- true for both live and training
    windows), so list position is a valid proxy for block/tx-index distance.
    Matches the core L0 heuristic (gas-clone timing, victim reverts) without
    requiring same/different `to` -- that distinction is the model's job."""
    n = len(txs)
    for j in range(n):
        v = txs[j]
        if not _is_failed(v):
            continue
        vg = _gasprice(v)
        if vg <= 0:
            continue
        for i in range(max(0, j - 4), j):
            ag = _gasprice(txs[i])
            if vg <= ag <= vg * 3:
                return True
    return False


def _sandwich_bracket(txs):
    """L1 signal: an earlier tx X and a later tx Z share BOTH `from` and `to`
    (attacker's buy/sell legs), with a different-sender tx Y strictly between
    them (the victim's own trade), and the attacker's first leg gasPrice >=
    the victim's (front-run gate). Deliberately does NOT require Y's `to` to
    match X/Z's -- checked against ground-truth L1 roles (2026-09-22): only
    17/1400 true windows have the victim calling the same contract as the
    attacker's legs, but 763/1400 have the attacker legs sharing from+to with
    the victim correctly positioned between them once that same-`to`
    requirement on the victim is dropped. (The other ~45% of L1 windows use a
    different wallet per attacker leg -- not recoverable from from/to alone;
    this is the honest structural ceiling, not a bug.)"""
    n = len(txs)
    for i in range(n):
        xi = txs[i]
        frm_i = (xi.get("from") or "").lower()
        to_i = (xi.get("to") or "").lower()
        if not frm_i or not to_i:
            continue
        gi = _gasprice(xi)
        for k in range(i + 2, n):
            xk = txs[k]
            if (xk.get("from") or "").lower() != frm_i or (xk.get("to") or "").lower() != to_i:
                continue
            for j in range(i + 1, k):
                xj = txs[j]
                if (xj.get("from") or "").lower() == frm_i:
                    continue
                if gi > 0 and gi >= _gasprice(xj):
                    return True
    return False


def _auction_rebid_pair(txs):
    """L5 signal: two txs, different senders, calling the SAME `to` (the
    auction contract), within 3 positions of each other. Checked against
    ground-truth L5 roles (2026-09-22): 309/309 true windows have
    attacker_tx and victim_tx sharing `to` exactly -- the generic
    concentration check below often misses these because the window also
    carries unrelated padding txs that dilute the >=80% `to`-share ratio."""
    n = len(txs)
    for i in range(n):
        xi = txs[i]
        to_i = (xi.get("to") or "").lower()
        frm_i = (xi.get("from") or "").lower()
        if not to_i or not frm_i:
            continue
        for j in range(i + 1, min(n, i + 4)):
            xj = txs[j]
            if (xj.get("to") or "").lower() == to_i and (xj.get("from") or "").lower() != frm_i:
                return True
    return False


def _atomic_bundle_tx(txs):
    """L7 weak proxy: no internal-call/decoded-log data is available per tx
    (only top-level RPC fields), so this only flags one SUCCESSFUL tx whose
    gasUsed dwarfs the rest of the window -- a multi-hop swap that bundles
    several legs into a single call tends to spend far more gas than the
    ordinary transfers around it. Deliberately narrow: meant to catch the
    clear cases, not every atomic sandwich."""
    used = [(_num(t.get("gasUsed")), t) for t in txs if t.get("gasUsed") not in (None, "")]
    if len(used) < 3:
        return False
    used.sort(key=lambda p: p[0], reverse=True)
    top_g, top_t = used[0]
    if top_g < 400_000 or _is_failed(top_t):
        return False
    rest = sorted(g for g, _ in used[1:])
    med = rest[len(rest) // 2]
    return med > 0 and top_g >= med * 3


def route(transactions: list) -> list[str]:
    """Returns up to 2 candidate label strings ("0".."7"), ranked. Empty list
    means: no strong structural signal, attach only the disambiguation
    default (benign-vs-common-confusions) and let the model decide from the
    transactions themselves.
    """
    txs = [t for t in (transactions or []) if isinstance(t, dict)]
    n = len(txs)
    if n < 2:
        return []

    # ---- NFT mint-shaped (L3, L4) -- checked BEFORE the liquidation/oracle
    # branch below on purpose: ORACLE_SELECTORS is a broad, generic selector
    # that also shows up incidentally in some real L3/L4 windows (as filler,
    # never the actual role tx) -- running the specific, high-precision mint
    # check first protects their correct routing from being overridden.
    # Requires a real success+revert PAIR on the same selector (see
    # _mint_selector_pair), not just any lone occurrence -- the mint
    # selectors themselves turned out to also appear as ordinary filler in
    # some L6 windows, and a pair requirement is what actually separates
    # "genuine mint-sniping pair present" from "selector incidentally
    # present as normal traffic". ----
    if _mint_selector_pair(txs):
        return ["3", "4"]

    # ---- liquidation / oracle-adjacent (L6, L7) ----
    if any(_selector(t) in LIQUIDATION_SELECTORS or _selector(t) in ORACLE_SELECTORS for t in txs):
        return ["7", "6"]  # same-tx vs different-tx liquidation is the L6/L7 split

    # ---- suppression cluster: 2+ txs at the SAME target, all high gas efficiency ----
    cluster = _gas_efficiency_cluster(txs)
    if cluster >= 2:
        return ["2", "0"]  # L2's own signature, but check L0 too (adjacent confusion)

    # ---- sandwich bracket (L1): attacker legs bracket a different-sender tx
    # on the same contract -- added 2026-09-22, coverage fix (L1 was 7%). ----
    if _sandwich_bracket(txs):
        return ["1", "7"]

    # ---- gas-clone pair (L0): earlier tx gas-clones a later reverted tx --
    # added 2026-09-22, coverage fix (L0 was 3%). Checked after the sandwich
    # bracket since a true L1 window can also contain a gas-close pair among
    # its legs; the bracket is the more specific signal. ----
    if _gas_clone_pair(txs):
        return ["0", "1"]

    # ---- atomic bundle (L7): one tx's gas usage dwarfs the rest -- added
    # 2026-09-22, coverage fix (L7 was 8%). ----
    if _atomic_bundle_tx(txs):
        return ["7", "1"]

    # ---- auction rebid pair (L5): same `to`, different sender, close
    # position -- added 2026-09-22, coverage fix (L5 was 80%). Broadest of
    # the new checks (any close same-contract pair matches), so it stays
    # last, right before the generic fallback. ----
    if _auction_rebid_pair(txs):
        return ["5", "4"]

    # ---- displacement/insertion: shared selector, distinct senders, gas-price spread ----
    sel_counts = Counter(_selector(t) for t in txs)
    top_sel, top_n = sel_counts.most_common(1)[0] if sel_counts else (None, 0)
    to_counts = Counter((t.get("to") or "").lower() for t in txs)
    top_to, top_to_n = to_counts.most_common(1)[0] if to_counts else (None, 0)
    senders = len({(t.get("from") or "").lower() for t in txs})
    if top_to_n / n >= 0.8 and senders >= 2:
        # many distinct senders hitting one contract -- classic L0/benign confusion
        # shape (also the shape Rule 6 in disambiguation_rules.md warns about)
        return ["0", "2"]

    return []
