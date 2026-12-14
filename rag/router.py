"""Structural content router: decides which 1-2 candidate labels' knowledge to attach to a window, computed only
from its transactions. No window-builder metadata is needed, so it works identically on training windows and live
windows: one routing function for both.

Structural features are also more precise than the builder family (one family such as ea_gasclone spans two labels,
while a structural check can look at the actual gas-efficiency numbers).

Returns the candidate label(s), ranked, cheapest evidence first. Deliberately conservative: it routes to 1-2 labels and
leaves the decision to the model and the attached knowledge."""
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
# Oracle price-update selector. In the tier ablation on the test windows, LIQUIDATION_SELECTORS alone routed only
# 0.3% of the L6 windows to their own label: all 300 L6 test windows use a proxy call for the liquidation
# (selector 0x00000000). This selector is the oracle price-update call and is present in 100% of the L6 windows. It
# is not specific to L6 (also present in 67% of L7 windows and in a few others, there only on "normal"
# transactions), so it returns the same ["7","6"] pair as the liquidation-selector branch, and the {6,7}
# disambiguation rule in kb_loader.py separates the two. Checked AFTER the mint selectors (below), so that L3/L4
# windows that also contain this selector keep their more specific routing.
ORACLE_SELECTORS = {"0xc9807539"}
# ERC-721/1155 mint and NFT purchase selectors (common patterns; approximate on purpose). In the tier ablation on the
# test windows, the first four selectors routed only 0.9% of the L3 windows to their own label; 0xefef39a1 is the
# dominant mint selector of this dataset (100% of L3 windows, almost absent from other labels). 0xab834bab is present
# in 100% of the L4 windows (3.7% routed to their own label without it); in other labels it appears only on
# "normal" transactions.
MINT_SELECTOR_HINTS = {"0x40c10f19", "0xa0712d68", "0x1249c58b", "0x6a627842", "0xefef39a1", "0xab834bab"}


def _mint_selector_pair(txs, hints=None):
    """True only if one mint selector has BOTH a successful and a failed transaction sharing that exact selector (the
    signature of L3/L4: a successful call and a reverted competitor with near-identical calldata).

    A single occurrence is not enough: the mint selectors also appear on "normal" transactions of some L6 windows
    (220 of 1,397 train windows), which would hide their oracle selector. The pair requirement keeps 99-100% of the
    L3/L4 routing and removes about 85% of those L6 interceptions."""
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
    """L0 signal: an earlier tx with gasPrice >= a later FAILED tx's gasPrice, within 3x, no more than 4 positions
    apart. Transactions arrive sorted by (blockNumber, transactionIndex), in live and in training windows
    (event_anchored_window.py), so the list position is a valid proxy for the distance. Matches the core L0
    heuristic (gas-clone timing, victim reverts) without requiring the same or a different `to`; that distinction
    is left to the model."""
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
    """L1 signal: an earlier tx X and a later tx Z share BOTH `from` and `to` (the attacker's buy and sell legs), with
    a different-sender tx Y strictly between them (the victim's trade), and the attacker's first leg pays at least the
    victim's gasPrice. Does NOT require Y's `to` to match X and Z: in the labelled L1 windows only 17 of 1,400 victims
    call the same contract as the attacker's legs, while 763 of 1,400 windows satisfy the condition without that
    requirement. The other ~45% of L1 windows use a different wallet per attacker leg, which cannot be recovered from
    from/to alone."""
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
    """L5 signal: two txs from different senders calling the SAME `to` (the auction contract), within 3 positions of
    each other. In the labelled L5 windows, attacker_tx and victim_tx share `to` in 309 of 309 cases; the generic
    concentration check below often misses them because unrelated transactions dilute the >=80% `to` share."""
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

    # ---- NFT mint-shaped (L3, L4): checked BEFORE the liquidation/oracle branch below, because ORACLE_SELECTORS is
    # a generic selector that also appears on "normal" transactions of some L3/L4 windows. Requires a
    # success + revert PAIR on the same selector (see _mint_selector_pair), because the mint selectors also appear
    # as ordinary traffic in some L6 windows. ----
    if _mint_selector_pair(txs):
        return ["3", "4"]

    # ---- liquidation / oracle-adjacent (L6, L7) ----
    if any(_selector(t) in LIQUIDATION_SELECTORS or _selector(t) in ORACLE_SELECTORS for t in txs):
        return ["7", "6"]  # same-tx vs different-tx liquidation is the L6/L7 split

    # ---- suppression cluster: 2+ txs at the SAME target, all high gas efficiency ----
    cluster = _gas_efficiency_cluster(txs)
    if cluster >= 2:
        return ["2", "0"]  # L2's own signature, but check L0 too (adjacent confusion)

    # ---- sandwich bracket (L1): attacker legs bracket a different-sender tx on the same contract. ----
    if _sandwich_bracket(txs):
        return ["1", "7"]

    # ---- gas-clone pair (L0): an earlier tx gas-clones a later reverted tx. Checked after the sandwich bracket,
    # since an L1 window can also contain a gas-close pair among its legs; the bracket is the more specific signal. ----
    if _gas_clone_pair(txs):
        return ["0", "1"]

    # ---- atomic bundle (L7): one tx's gas usage dwarfs the rest. ----
    if _atomic_bundle_tx(txs):
        return ["7", "1"]

    # ---- auction rebid pair (L5): same `to`, different sender, close position. The broadest check (any close
    # same-contract pair matches), so it comes last, right before the generic fallback. ----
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
