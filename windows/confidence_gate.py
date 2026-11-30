"""
confidence_gate.py
===================
NEW module, this redesign cycle. Implements Stage 3 of the redesigned
pipeline: after a bare classify_windows_batch() call, decide -- per
window, cheaply, with no extra model call -- whether the fast lane can
commit to this verdict, or whether it needs to go to the escalation lane
(RAG-conditioned regeneration, and possibly a block-lookahead decision).

DELIBERATELY V1 / CHEAP FIRST: this version uses only signals that are
already free (structural consistency, a narrow residual-pattern check,
tx_roles shape) -- NOT a generation-confidence signal (e.g. average
logprob of the label token). That signal was discussed and rejected for
v1: computing it correctly means locating the label token's position
inside a JSON blob (nontrivial -- similar span-finding work to what
target_format.py already does for training-time masking) and requires
requesting output_scores from generate(), which classify_tool.py's
current batched path does not do. Ship this simpler gate first, measure
its real escalation rate + accuracy via benchmark_pipeline.py against
real labeled data, and only add generation-confidence as a v2 signal if
the simpler gate's numbers show it's actually needed -- don't build the
harder signal on faith.

ADDITIVE model self-flag (optional, NOT in this module): when the fast
lane requests self_flagged_uncertain on the same classify call,
fast_lane.route_after_classify ORs that onto escalate without removing
any gate trigger. This module stays structural-only so its validated
~9.4% escalation precision stays measurable in isolation.

*** v1.1 UPDATE (this cycle), grounded in the full 2352-window
benchmark_pipeline.py run: blanket escalation on CONFUSABLE-GROUP
membership was measured directly and is REMOVED. It flagged 1661/2352
windows (70.6%) -- far too high to keep the two-lane throughput math
intact -- while being almost entirely unnecessary: of the 1450 windows
where confusable_group was the ONLY trigger (structural_inconsistency
did not also fire), 1443/1450 (99.52%) were already correct. The 211
real errors among the flagged set were essentially all already caught by
structural_inconsistency alone (210 of the 211 "both triggers fired"
wrongs, all true-0-predicted-1; 1 structural-only wrong). The remaining
7 errors that structural_inconsistency alone would have missed were ALL
the same specific pattern: predicted label 1, null profit_tx, no
"profit" role in tx_roles -- true label 0 in every one of the 7 cases.
That specific pattern is now its own narrow trigger (RESIDUAL_NULL_PROFIT,
see below) instead of a blanket rule over the whole confusable-label
space. This drops escalation from 70.6% to roughly 9% (~211-218/2352)
while keeping ~217/218 of the real errors inside the flagged set.

*** v1.2 UPDATE (this cycle), grounded in a benchmark_pipeline.py re-run
against the v1.1 gate: inspecting the 17 windows that were wrong but NOT
escalated exposed two more real gaps, neither of which is the
"residual_null_profit" shape v1.1 assumed:

  - 7 of the 17 had predicted_label=None -- the model's output failed to
    parse as valid JSON entirely, and v1.1's gate did nothing special for
    that case. An unparseable verdict must always escalate; there was
    simply no check for it before now. New trigger: INVALID_PARSE.

  - Of the 10 parsed misses, 6 were predicted=1/true=0 (the pattern
    residual_null_profit targeted) but only 1 actually had an empty
    profit_tx-shaped signal (1 had profit_tx duplicating victim_tx's
    hash value -- a role collision, not a null). The other 5 had
    profit_tx populated with a plausible-looking hash: the model
    confidently fabricated a complete profit leg rather than leaving one
    out. residual_null_profit structurally cannot catch that (the field
    isn't null), and one case (profit_tx only 40 hex chars -- an address
    length, not a 64-char tx hash) is simply malformed. New trigger:
    MALFORMED_OR_DUPLICATE_HASH -- catches the role-collision and
    wrong-length cases directly, at zero extra model cost. The remaining
    ~5 fully-hallucinated-but-well-formed-hash cases need a referential
    integrity check against the window's real transaction list (does
    profit_tx actually belong to this window at all) -- NOT yet
    implemented; needs the window's known tx-hash list threaded into
    assess_confidence, which isn't wired up yet.

FIVE ESCALATION TRIGGERS, checked in this file:

  1. INVALID_PARSE -- unparseable verdict; always escalate.

  2. STRUCTURAL INCONSISTENCY (consistency_tool.check_structural_consistency)
     -- model's own output contradicts its own schema.

  3. MALFORMED_OR_DUPLICATE_HASH -- bad/duplicate role hashes.

  4. STRUCTURAL_PRECONDITION_VIOLATION -- objective WINDOW vs predicted
     label min-structure (not model self-confidence). Label 2 mirrors
     unified_heuristic_checker.analyze_label_2's evidence pack. Label 1
     mirrors Insertion sandwich shape. Labels 0/3/4/5/6 need >=2 txs;
     label 7 needs >=1. Label 2 does NOT require victim_tx.

     Label 7 PARTIAL/NEGATIVE eligibility (NOT a full Label-7 evidence
     pack): predicted 7 fails fast-lane if no window tx has an outer
     call selector in KNOWN_LIQUIDATION_CALL_SELECTORS (Aave/Compound
     liquidationCall/liquidateBorrow from phase2_block_fetcher). This
     only closes the opaque-selector ineligible path; it does NOT
     validate Atomic Sandwich (needs receipt swap+liq heuristics).
     No to-address allow/deny list is part of this check.

  5. INCOMPLETENESS -- at live edge, attacker without closing profit/oracle
     role may still complete in the next block. Callers MUST pass
     at_live_edge correctly (False for replay).
"""

from __future__ import annotations
import sys as _sys, pathlib as _pl  # repository bootstrap: put paths.py and all section folders on sys.path
_sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / 'paths.py').exists())))
import paths as _paths; _paths.add_to_sys_path()

import re
from typing import Optional

import consistency_tool


_VALID_TX_HASH_RE = re.compile(r"^0x[0-9a-fA-F]{64}$")
_ROLE_FIELDS = ["attacker_tx", "victim_tx", "profit_tx", "oracle_tx"]

_CLOSING_ROLE_BY_PREDICTED_LABEL = {
    0: "profit",
    6: "oracle",
}

# Min window tx count to structurally support a predicted label.
# Label 2: transaction_cluster_2plus (len(attacker set) > 1), then full
#          evidence pack (high_gas_efficiency + assert/high_gas).
# Label 1: three_transaction_sequence (attack + victim + profit) PLUS
#          insertion sandwich shape (see _window_has_insertion_sandwich).
#          Publish bar (separate from escalate): swap/token evidence via
#          window_has_insertion_swap_evidence -- see report annotate.
# Label 7: min_tx=1 by construction; PLUS partial/negative outer-selector
#          eligibility (see window_has_label7_eligible_outer_selector).
LABEL_MIN_WINDOW_TX = {
    0: 2,
    1: 3,
    2: 2,
    3: 2,
    4: 2,
    5: 2,
    6: 2,
    7: 1,
}

# Outer-call liquidation selectors only (NOT flashLoan).
# Provenance: 2- Mining liquidation cases/phase2_block_fetcher.py
# ALL_LIQ_SELECTORS liquidation-call subset, and
# phase3_only_displacement_liq_detector.py ALL_LIQ_SELECTORS —
# keccak256-verified signatures, not hand-guessed.
#   AAVE_LIQUIDATION_SELECTOR   = liquidationCall(address,address,address,uint256,bool)
#   COMPOUND_LIQUIDATE_SELECTOR = liquidateBorrow(address,uint256,address)
#   CETHER_LIQUIDATE_SELECTOR   = liquidateBorrow(address,address)
# Flash-loan selectors from phase2 (5cffe9de / ab9c4b5d) are intentionally
# excluded — they are liquidation-related, not liquidation calls.
KNOWN_LIQUIDATION_CALL_SELECTORS = frozenset({
    "0x00a718a9",  # Aave V1/V2 liquidationCall
    "0xf5e3c462",  # Compound cERC20 liquidateBorrow
    "0xaae40a2a",  # Compound cETH liquidateBorrow
})

# Bare ERC-20 management calls — NOT swap/router interactions. Live FP
# (ticket 59546a00) passed shared-token referential bar because A and P
# were plain USDC transfers (to == token contract). Training L1 audit
# (train+test, n=1700 resolved): 0 attacker/profit outer legs used these
# selectors; 0 had to == shared token. Safe to reject for publish bar.
BARE_ERC20_MANAGEMENT_SELECTORS = frozenset({
    "0xa9059cbb",  # transfer(address,uint256)
    "0x23b872dd",  # transferFrom(address,address,uint256)
    "0x095ea7b3",  # approve(address,uint256)
})


def _normalize_label(parsed):
    if not isinstance(parsed, dict):
        return None
    lab = parsed.get("label")
    if isinstance(lab, str) and lab.strip().lower() == "benign":
        return "benign"
    return lab


def _is_null_like(val) -> bool:
    return val is None or (isinstance(val, str) and val.strip().lower() in ("", "null", "none"))


def _check_invalid_parse(classify_result: dict):
    if not isinstance(classify_result, dict):
        return True, "classify_result itself is not a dict -- cannot trust anything about it."

    parsed = classify_result.get("parsed")
    is_valid = bool(classify_result.get("is_valid_strict") or classify_result.get("is_valid_lenient"))

    if parsed is None or not is_valid:
        return True, (
            f"model output failed to parse as valid JSON (parsed is None or "
            f"is_valid_strict/is_valid_lenient both False) -- an unparseable "
            f"verdict can never be trusted by the fast lane."
        )
    return False, None


def _check_malformed_or_duplicate_hash(parsed):
    if not isinstance(parsed, dict):
        return False, None

    seen_hashes = {}
    issues = []

    for field in _ROLE_FIELDS:
        val = parsed.get(field)
        if _is_null_like(val):
            continue
        if not isinstance(val, str) or not _VALID_TX_HASH_RE.match(val.strip()):
            issues.append(f"{field}={val!r} is not a well-formed 0x+64-hex-char tx hash")
            continue
        normalized = val.strip().lower()
        if normalized in seen_hashes:
            issues.append(
                f"{field} duplicates {seen_hashes[normalized]}'s exact hash value ({val}) -- "
                f"the same transaction cannot legitimately fill two roles"
            )
        else:
            seen_hashes[normalized] = field

    if issues:
        return True, "malformed/duplicate role hash: " + "; ".join(issues)
    return False, None


def _check_referential_integrity(parsed, window: Optional[dict]):
    """Does every claimed role hash actually belong to THIS window?

    A well-formed, non-duplicate hash that simply isn't one of the real
    transactions shown to the model is a hallucination -- the model
    invented (or misremembered from a similar-looking case) a transaction
    it was never given. Distinct from _check_malformed_or_duplicate_hash
    (format/collision only, no window lookup) and from
    _check_structural_precondition (label-shape rules whose per-label
    branches may silently no-op on a lookup miss rather than flag it).

    Closes the gap named in this module's v1.2 changelog: "~5 fully-
    hallucinated-but-well-formed-hash cases need a referential integrity
    check against the window's real transaction list... NOT yet
    implemented; needs the window's known tx-hash list threaded into
    assess_confidence" -- window has been threaded through since v1.2,
    this was just never wired up.

    Also checks tx_roles keys are valid 1-indexed positions within the
    window (tx_roles is index-keyed, not hash-keyed -- see
    target_format.build_tx_roles) -- an out-of-range index is the
    index-space equivalent of a hallucinated hash.
    """
    if not isinstance(parsed, dict) or not isinstance(window, dict):
        return False, None

    txs = window.get("transactions")
    if not isinstance(txs, list) or not txs:
        return False, None  # can't verify against an unknown/empty window

    window_hashes = {
        _norm_tx_hash(tx.get("hash")) for tx in txs if isinstance(tx, dict)
    }
    window_hashes.discard(None)
    if not window_hashes:
        return False, None

    issues = []
    for field in _ROLE_FIELDS:
        val = parsed.get(field)
        if _is_null_like(val):
            continue
        h = _norm_tx_hash(val)
        if h is None:
            continue  # not a well-formed hash -- already caught by the malformed-hash check
        if h not in window_hashes:
            issues.append(f"{field}={val!r} does not match any transaction in this window")

    tx_roles = parsed.get("tx_roles")
    n_tx = len(txs)
    if isinstance(tx_roles, dict):
        for idx_key in tx_roles:
            try:
                idx = int(idx_key)
            except (TypeError, ValueError):
                issues.append(f"tx_roles key {idx_key!r} is not a valid transaction index")
                continue
            if not (1 <= idx <= n_tx):
                issues.append(
                    f"tx_roles index {idx_key!r} is out of range for this {n_tx}-tx window"
                )

    if issues:
        return True, "referential integrity: " + "; ".join(issues)
    return False, None


def _check_incompleteness(parsed, at_live_edge: bool):
    if not at_live_edge:
        return False, None
    if not isinstance(parsed, dict):
        return False, None

    label = _normalize_label(parsed)
    closing_role = _CLOSING_ROLE_BY_PREDICTED_LABEL.get(label)
    if closing_role is None:
        return False, None

    tx_roles = parsed.get("tx_roles")
    if not isinstance(tx_roles, dict) or not tx_roles:
        return False, None

    used_roles = set(tx_roles.values())
    has_closing_role = closing_role in used_roles
    has_attacker = "attacker" in used_roles
    if has_attacker and not has_closing_role:
        return True, (
            f"predicted label {label!r} has an attacker role but no {closing_role!r} "
            f"role, and this window is at the live edge -- the closing leg may appear "
            f"in the next block."
        )
    return False, None


def _window_tx_count(window: Optional[dict]) -> Optional[int]:
    if not isinstance(window, dict):
        return None
    txs = window.get("transactions")
    if not isinstance(txs, list):
        return None
    return len(txs)


def _tx_block_index_key(tx: dict):
    return (
        int(tx.get("blockNumber") or 0),
        int(tx.get("transactionIndex") or 0),
    )


def _same_attacker_address(a: dict, p: dict) -> bool:
    """Port of unified_heuristic_checker.check_same_attacker_address.

    Prefer shared token-contract addresses across legs; else require
    a.from==p.from AND a.to==p.to (EOA sandwich with same router/target).
    """
    a_pairs = set()
    p_pairs = set()
    for tr in a.get("token_transfers") or []:
        addr = ((tr.get("rawContract") or {}).get("address") or "").lower()
        if addr:
            a_pairs.add(addr)
    for tr in p.get("token_transfers") or []:
        addr = ((tr.get("rawContract") or {}).get("address") or "").lower()
        if addr:
            p_pairs.add(addr)
    if a_pairs and p_pairs and (a_pairs & p_pairs):
        return True
    af = (a.get("from") or "").lower()
    pf = (p.get("from") or "").lower()
    at = (a.get("to") or "").lower()
    pt = (p.get("to") or "").lower()
    return bool(af and pf and af == pf and at and pt and at == pt)


def _token_contract_addrs(tx: dict, *, include_native_eth: bool = False) -> set:
    """Token contract addresses from a tx's token_transfers (lowercase).

    By default EXCLUDES synthetic native-ETH rows that chain_tool appends
    as rawContract.address == '0xeth' / isNativeTransfer. Those are not
    ERC-20/721 swap evidence and were defeating the Insertion publish bar.
    """
    out = set()
    if not isinstance(tx, dict):
        return out
    for tr in tx.get("token_transfers") or []:
        if not isinstance(tr, dict):
            continue
        if not include_native_eth:
            if tr.get("isNativeTransfer") is True:
                continue
            if str(tr.get("tokenType") or "").upper() == "ETH":
                continue
        addr = ((tr.get("rawContract") or {}).get("address") or "").lower()
        if not addr:
            continue
        if not include_native_eth and addr in ("0xeth", "eth"):
            continue
        out.add(addr)
    return out


def _normalize_token_type(raw) -> str:
    """Uppercase tokenType with hyphen/space stripped (ERC-721 → ERC721)."""
    s = str(raw or "").upper().replace("-", "").replace(" ", "").replace("_", "")
    return s


def _tx_has_nft_transfer(tx: dict) -> bool:
    """True if tx has ERC-721/1155 (or tokenId) transfer evidence."""
    if not isinstance(tx, dict):
        return False
    for tr in tx.get("token_transfers") or []:
        if not isinstance(tr, dict):
            continue
        if tr.get("isNativeTransfer") is True:
            continue
        tt = _normalize_token_type(tr.get("tokenType"))
        if tt in ("ERC721", "ERC1155", "NFT"):
            return True
        if tr.get("tokenId") is not None and str(tr.get("tokenId")) != "":
            # mint/buy style rows in training often carry tokenId + rawContract
            addr = ((tr.get("rawContract") or {}).get("address") or "").lower()
            if addr and addr not in ("0xeth", "eth"):
                return True
    return False


def window_has_nft_asset_evidence(window: Optional[dict]) -> bool:
    """True iff at least one window tx shows NFT (721/1155/tokenId) transfers.

    Used as publish bar for labels 3/4 (and advisory for 5). Training NFT
    windows carry ERC721-shaped token_transfers on attacker legs.
    """
    if not isinstance(window, dict):
        return False
    for tx in window.get("transactions") or []:
        if isinstance(tx, dict) and _tx_has_nft_transfer(tx):
            return True
    return False


def find_insertion_swap_triple(window: Optional[dict]):
    """Return all Insertion triples (a, v, p) with shared non-native token
    contracts on outer legs.

    Exhaustive scan (not first-match): busy tip blocks often contain an
    earlier noise triple that satisfies the same structural checks; stopping
    at the first match starved real labeled A/V/P legs that appear later in
    index order. Empty list if none.
    """
    if not isinstance(window, dict):
        return []
    txs = window.get("transactions")
    if not isinstance(txs, list) or len(txs) < 3:
        return []
    ordered = sorted(txs, key=_tx_block_index_key)
    n = len(ordered)
    out = []
    for i in range(n):
        for j in range(i + 1, n):
            for k in range(j + 1, n):
                a, v, p = ordered[i], ordered[j], ordered[k]
                ha = (a.get("hash") or "").lower()
                hv = (v.get("hash") or "").lower()
                hp = (p.get("hash") or "").lower()
                if not (ha and hv and hp) or len({ha, hv, hp}) != 3:
                    continue
                a_pairs = _token_contract_addrs(a, include_native_eth=False)
                p_pairs = _token_contract_addrs(p, include_native_eth=False)
                if not (a_pairs and p_pairs and (a_pairs & p_pairs)):
                    continue
                af = (a.get("from") or "").lower()
                vf = (v.get("from") or "").lower()
                if not af or not vf or af == vf:
                    continue
                out.append((a, v, p))
    return out


def _window_has_insertion_sandwich(window: dict) -> bool:
    """True iff window contains a Torres/checker Insertion triple.

    Mirrors analyze_label_1 core structural gates (not soft token/gas):
      - three_transaction_sequence (existential a,v,p in window)
      - same_attacker_address(a, p)
      - distinct hashes
      - transaction_ordering: a before v before p (block, then index)
      - victim from != attacker from (different_senders for the middle leg)

    Window-level EXISTS (not model role assignment): a true Insertion
    window always contains such a triple; Phase-8 benign FPs almost never do.

    Note: EOA same from/to alone can satisfy same_attacker_address without
    any token_transfers. Live bot geometry often matches that path; use
    window_has_insertion_swap_evidence for the publish bar.
    """
    txs = window.get("transactions")
    if not isinstance(txs, list) or len(txs) < 3:
        return False
    ordered = sorted(txs, key=_tx_block_index_key)
    n = len(ordered)
    for i in range(n):
        for j in range(i + 1, n):
            for k in range(j + 1, n):
                a, v, p = ordered[i], ordered[j], ordered[k]
                ha = (a.get("hash") or "").lower()
                hv = (v.get("hash") or "").lower()
                hp = (p.get("hash") or "").lower()
                if not (ha and hv and hp) or len({ha, hv, hp}) != 3:
                    continue
                if not _same_attacker_address(a, p):
                    continue
                af = (a.get("from") or "").lower()
                vf = (v.get("from") or "").lower()
                if not af or not vf or af == vf:
                    continue
                return True
    return False


def window_has_insertion_swap_evidence(window: Optional[dict]) -> bool:
    """True iff an Insertion triple exists whose outer legs SHARE a real
    (non-native) token contract via token_transfers.

    Stricter than _window_has_insertion_sandwich: rejects EOA-only
    geometry and synthetic 0xETH native rows. Training Insertion outer
    legs carry ERC-20 rawContract addresses.
    """
    return bool(find_insertion_swap_triple(window))


def _num_field(val, default: float = 0.0) -> float:
    """Match unified_heuristic_checker._num for gas fields."""
    if val is None:
        return default
    try:
        return float(val)
    except (TypeError, ValueError):
        return default


def _suppression_attacker_txs(window: dict) -> list:
    """Attacker flood set for Label-2 scoring.

    Prefer role-tagged attacker txs (labeled windows), then
    attacker_transactions (enriched entries), else all window
    transactions (live / Phase-8 role-blank).
    """
    txs = window.get("transactions")
    if isinstance(txs, list) and txs:
        atks = [t for t in txs if t.get("role") == "attacker"]
        if atks:
            return atks
    atk_list = window.get("attacker_transactions")
    if isinstance(atk_list, list) and atk_list:
        return atk_list
    if isinstance(txs, list):
        return txs
    return []


# 2026-09-30 (feedback loop cycle 2, manual audit of live passers): the original
# "high_gas_consumption := ALL gasUsed > 21000" is satisfied by ANY contract call,
# so 2 ordinary 37k-gas mint calls (or 5 x 80k failed token transfers) passed the
# evidence pack. Validated on real ground truth (raft_splits_v19 train+val+test,
# 1355 label-2 windows): every attacker tx of a real Suppression cluster burns
# >= 100k gas in all but 7 windows (0.5%). Suppression is block-space crowding-out,
# so gas MAGNITUDE is part of the definition, not just "above a plain transfer".
MIN_L2_ATTACKER_TX_GAS_USED = 100_000


def score_label2_heuristics(attacker_txs: list) -> dict:
    """Exact port of unified_heuristic_checker.analyze_label_2 overlay cells
    used by the evidence pack (not temporal_persistence / contract_clustering).

    Predicates (verbatim):
      transaction_cluster_2plus := len(attacker_txs) > 1
      high_gas_consumption     := ALL gasUsed > 21000
      high_gas_efficiency      := ALL (gasUsed/gas) > 0.99  (gas=limit)
      assert_failure           := ANY status == 0
    """
    if not attacker_txs:
        return {
            "transaction_cluster_2plus": False,
            "high_gas_consumption": False,
            "high_gas_efficiency": False,
            "assert_failure": False,
            "meaningful_gas_magnitude": False,
        }

    cluster = len(attacker_txs) > 1
    high_gas = all(_num_field(tx.get("gasUsed")) > 21000 for tx in attacker_txs)

    high_eff = True
    for tx in attacker_txs:
        used = _num_field(tx.get("gasUsed"))
        # checker uses tx['gas'] as the limit field
        limit = _num_field(tx.get("gas"))
        if limit <= 0 or (used / limit) <= 0.99:
            high_eff = False
            break

    assert_fail = any(
        (tx.get("status", 1) if tx.get("status") is not None else 1) == 0
        for tx in attacker_txs
    )
    magnitude = all(
        _num_field(tx.get("gasUsed")) >= MIN_L2_ATTACKER_TX_GAS_USED for tx in attacker_txs
    )
    return {
        "transaction_cluster_2plus": cluster,
        "high_gas_consumption": high_gas,
        "high_gas_efficiency": high_eff,
        "assert_failure": assert_fail,
        "meaningful_gas_magnitude": magnitude,
    }


def window_has_suppression_evidence_pack(window: dict) -> bool:
    """Label-2 evidence pack required to keep a Suppression verdict on fast lane.

    Require (mirroring analyze_label_2 cells the brief locked):
      transaction_cluster_2plus
      AND high_gas_efficiency
      AND (assert_failure OR high_gas_consumption)

    Failure => structural_precondition_violation (escalate, do not pin).
    """
    heur = score_label2_heuristics(_suppression_attacker_txs(window))
    return bool(
        heur["transaction_cluster_2plus"]
        and heur["high_gas_efficiency"]
        and heur["meaningful_gas_magnitude"]
        and (heur["assert_failure"] or heur["high_gas_consumption"])
    )


def _tx_outer_selector(tx: dict) -> Optional[str]:
    """4-byte outer call selector as 0x + 8 hex chars, or None.

    Accepts live fingerprint `selector` or labeled/live `input`/`calldata`.
    """
    if not isinstance(tx, dict):
        return None
    sel = tx.get("selector")
    if isinstance(sel, str) and sel.strip():
        s = sel.strip().lower()
        if not s.startswith("0x"):
            s = "0x" + s
        if len(s) >= 10:
            return s[:10]
        return s
    inp = tx.get("input") or tx.get("calldata") or ""
    if isinstance(inp, str):
        s = inp.strip().lower()
        if len(s) >= 10 and s.startswith("0x"):
            return s[:10]
    return None


def window_has_label7_eligible_outer_selector(window: dict) -> bool:
    """PARTIAL/NEGATIVE Label-7 eligibility — not a Label-7 evidence pack.

    True iff at least one window transaction carries a real Aave/Compound
    liquidation EVENT log (``is_known_liquidation_event``, set by
    event_anchored_window.py -- see _tx_has_known_liquidation_event_log),
    OR its OUTER call selector is directly in
    KNOWN_LIQUIDATION_CALL_SELECTORS.

    FIXED 2026-09-28: this used to check ONLY the outer selector. RPC-
    validated against real ground truth (60 real L6/L7 attacker txs
    fetched live): the outer-selector-only version matched only 0.2% of
    3418 real ground-truth L6+L7 windows (real liquidation bots dispatch
    through opaque/gas-optimized proxy contracts, not by calling
    liquidationCall/liquidateBorrow directly) while the event-log check
    matched 60/60. The selector check is kept as an OR-fallback (never
    removes a case that used to pass) for windows a builder path hasn't
    tagged with the event flag. See memory feedback-loop-design.md for
    the full validation. Opaque selectors AND no real liquidation event
    log both present -> still fails, as before.

    This only closes an INELIGIBLE fast-lane path for predicted label 7.
    It does NOT validate Atomic Sandwich (needs miner receipt heuristics
    H1 swap + H2 liq). Explicitly does NOT use any to-address allowlist
    or denylist — bot-concentration findings stay empirical/paper-only.

    EXISTENTIAL (window-level). Publish bar uses
    claimed_attacker_has_label7_eligible_outer_selector instead.
    """
    txs = window.get("transactions") if isinstance(window, dict) else None
    if not isinstance(txs, list) or not txs:
        return False
    for tx in txs:
        if _tx_has_known_liquidation_event_log(tx):
            return True
        sel = _tx_outer_selector(tx)
        if sel and sel in KNOWN_LIQUIDATION_CALL_SELECTORS:
            return True
    return False


# ---------------------------------------------------------------------------
# REFERENTIAL publish-bar helpers (claimed hashes / tx_roles → specific txs)
# Existential window_* helpers above stay for structural_precondition only.
# ---------------------------------------------------------------------------


def _norm_tx_hash(h) -> Optional[str]:
    if not isinstance(h, str):
        return None
    s = h.strip().lower()
    if s in ("", "null", "none"):
        return None
    return s if s.startswith("0x") else None


def _tx_by_hash(window: Optional[dict], tx_hash) -> Optional[dict]:
    """Lookup a single window tx by hash (case-insensitive)."""
    want = _norm_tx_hash(tx_hash)
    if not want or not isinstance(window, dict):
        return None
    for tx in window.get("transactions") or []:
        if not isinstance(tx, dict):
            continue
        got = _norm_tx_hash(tx.get("hash"))
        if got and got == want:
            return tx
    return None


def _roles_blob(roles_or_parsed: Optional[dict]) -> dict:
    """Accept report['roles'] or classify parsed dict."""
    if not isinstance(roles_or_parsed, dict):
        return {}
    # report.roles nests fields; parsed is flat — both work
    if isinstance(roles_or_parsed.get("roles"), dict):
        return roles_or_parsed["roles"]
    return roles_or_parsed


def claimed_insertion_swap_evidence(
    window: Optional[dict], roles_or_parsed: Optional[dict]
) -> bool:
    """Referential Label-1 publish check (bool). See diagnose_ for reasons."""
    return bool(diagnose_claimed_insertion_swap_evidence(window, roles_or_parsed)["ok"])


def diagnose_claimed_insertion_swap_evidence(
    window: Optional[dict], roles_or_parsed: Optional[dict]
) -> dict:
    """Referential Label-1 check + failure reasons for diverge dumps.

    Requires shared non-native token on A/P, different victim sender, and
    A-before-V-before-P ordering. Additionally rejects bare ERC-20
    management outer legs (transfer/transferFrom/approve) and cases where
    A or P's ``to`` equals a shared token contract (to==token is a plain
    transfer to the token itself, not a swap router).
    """
    roles = _roles_blob(roles_or_parsed)
    claimed = {
        "attacker_tx": roles.get("attacker_tx"),
        "victim_tx": roles.get("victim_tx"),
        "profit_tx": roles.get("profit_tx"),
    }
    detail = {
        "ok": False,
        "label": 1,
        "claimed": claimed,
        "in_window": {
            "attacker": False,
            "victim": False,
            "profit": False,
        },
        "fail_reasons": [],
        "geometry": {},
    }
    a = _tx_by_hash(window, claimed["attacker_tx"])
    v = _tx_by_hash(window, claimed["victim_tx"])
    p = _tx_by_hash(window, claimed["profit_tx"])
    detail["in_window"]["attacker"] = a is not None
    detail["in_window"]["victim"] = v is not None
    detail["in_window"]["profit"] = p is not None
    if a is None:
        detail["fail_reasons"].append("attacker_tx_not_in_window_or_null")
    if v is None:
        detail["fail_reasons"].append("victim_tx_not_in_window_or_null")
    if p is None:
        detail["fail_reasons"].append("profit_tx_not_in_window_or_null")
    if a is None or v is None or p is None:
        return detail
    ha = _norm_tx_hash(a.get("hash"))
    hv = _norm_tx_hash(v.get("hash"))
    hp = _norm_tx_hash(p.get("hash"))
    if not (ha and hv and hp) or len({ha, hv, hp}) != 3:
        detail["fail_reasons"].append("role_hashes_not_three_distinct")
        return detail
    a_tok = _token_contract_addrs(a, include_native_eth=False)
    p_tok = _token_contract_addrs(p, include_native_eth=False)
    shared = sorted(a_tok & p_tok) if (a_tok and p_tok) else []
    sa = _tx_outer_selector(a)
    sp = _tx_outer_selector(p)
    ato = (a.get("to") or "").lower() or None
    pto = (p.get("to") or "").lower() or None
    detail["geometry"] = {
        "from_A": (a.get("from") or "").lower() or None,
        "from_V": (v.get("from") or "").lower() or None,
        "from_P": (p.get("from") or "").lower() or None,
        "to_A": ato,
        "to_P": pto,
        "tokens_A": sorted(a_tok)[:6],
        "tokens_P": sorted(p_tok)[:6],
        "shared_tokens_AP": shared[:6],
        "order_keys": [
            list(_tx_block_index_key(a)),
            list(_tx_block_index_key(v)),
            list(_tx_block_index_key(p)),
        ],
        "sel_A": sa,
        "sel_V": _tx_outer_selector(v),
        "sel_P": sp,
    }
    if not shared:
        detail["fail_reasons"].append("no_shared_non_native_token_A_P")
    af = detail["geometry"]["from_A"]
    vf = detail["geometry"]["from_V"]
    if not af or not vf or af == vf:
        detail["fail_reasons"].append("victim_from_not_different_from_attacker")
    if not (
        _tx_block_index_key(a) < _tx_block_index_key(v) < _tx_block_index_key(p)
    ):
        detail["fail_reasons"].append("order_not_A_before_V_before_P")

    # 2026-09-30 (cycle 3 manual audit): on 2000/2000 real ground-truth Label-1
    # windows (raft_splits_v19 train+val+test) attacker, victim and profit tx are all
    # in the SAME block, and attacker gasPrice is STRICTLY above the victim's. A trio
    # spread over several blocks, or with equal gas prices, is unrelated swaps.
    if not (a.get("blockNumber") == v.get("blockNumber") == p.get("blockNumber")):
        detail["fail_reasons"].append("attacker_victim_profit_not_same_block")
    _ag, _vg = _num_field(a.get("gasPrice")), _num_field(v.get("gasPrice"))
    if _ag > 0 and _vg > 0 and _ag <= _vg:
        detail["fail_reasons"].append("attacker_gas_not_strictly_gt_victim_gas")

    # --- tighten: bare-transfer / to==token FPs (training L1: 0 hits) ---
    shared_set = set(shared)
    if ato and ato in shared_set:
        detail["fail_reasons"].append("attacker_to_equals_shared_token_contract")
    if pto and pto in shared_set:
        detail["fail_reasons"].append("profit_to_equals_shared_token_contract")
    if sa in BARE_ERC20_MANAGEMENT_SELECTORS:
        detail["fail_reasons"].append(f"attacker_bare_erc20_selector:{sa}")
    if sp in BARE_ERC20_MANAGEMENT_SELECTORS:
        detail["fail_reasons"].append(f"profit_bare_erc20_selector:{sp}")

    if not detail["fail_reasons"]:
        detail["ok"] = True
    return detail


def claimed_nft_asset_evidence(
    window: Optional[dict],
    roles_or_parsed: Optional[dict],
    *,
    label_i: int,
) -> bool:
    return bool(
        diagnose_claimed_nft_asset_evidence(
            window, roles_or_parsed, label_i=label_i
        )["ok"]
    )


def diagnose_claimed_nft_asset_evidence(
    window: Optional[dict],
    roles_or_parsed: Optional[dict],
    *,
    label_i: int,
) -> dict:
    roles = _roles_blob(roles_or_parsed)
    claimed = {
        "attacker_tx": roles.get("attacker_tx"),
        "victim_tx": roles.get("victim_tx"),
    }
    detail = {
        "ok": False,
        "label": label_i,
        "claimed": claimed,
        "in_window": {
            "attacker": False,
            "victim": False,
        },
        "fail_reasons": [],
        "geometry": {},
    }
    atk = _tx_by_hash(window, claimed["attacker_tx"])
    vic = _tx_by_hash(window, claimed["victim_tx"])
    detail["in_window"]["attacker"] = atk is not None
    detail["in_window"]["victim"] = vic is not None
    detail["geometry"] = {
        "attacker_has_nft": bool(atk is not None and _tx_has_nft_transfer(atk)),
        "victim_has_nft": bool(vic is not None and _tx_has_nft_transfer(vic)),
    }
    if label_i == 4:
        if vic is not None:
            if detail["geometry"]["victim_has_nft"]:
                detail["ok"] = True
            else:
                detail["fail_reasons"].append("victim_tx_missing_nft_transfer")
            return detail
        if atk is not None and detail["geometry"]["attacker_has_nft"]:
            detail["ok"] = True
        else:
            if atk is None:
                detail["fail_reasons"].append("attacker_and_victim_tx_missing")
            else:
                detail["fail_reasons"].append("attacker_tx_missing_nft_transfer")
        return detail
    # label 3
    legs_ok = detail["geometry"]["attacker_has_nft"] or detail["geometry"]["victim_has_nft"]
    if atk is None and vic is None:
        detail["fail_reasons"].append("attacker_and_victim_tx_not_in_window_or_null")
    elif not legs_ok:
        detail["fail_reasons"].append("neither_claimed_leg_has_nft_transfer")
    else:
        detail["ok"] = True
    return detail


def claimed_attacker_txs_from_tx_roles(
    window: Optional[dict], roles_or_parsed: Optional[dict]
) -> list:
    """Option A: Suppression attacker set from model tx_roles indices.

    Maps 1-based \"Transaction N\" keys onto window[\"transactions\"] in
    list order (same numbering the live/classify prompt uses). If no
    attacker tags are present, falls back to the single attacker_tx hash
    when resolvable (cluster_2plus will then fail unless enriched).
    """
    if not isinstance(window, dict):
        return []
    txs = window.get("transactions")
    if not isinstance(txs, list):
        return []
    roles = _roles_blob(roles_or_parsed)
    tx_roles = roles.get("tx_roles")
    out: list = []
    seen = set()
    if isinstance(tx_roles, dict) and tx_roles:
        for idx_str, role in tx_roles.items():
            if not isinstance(role, str) or role.strip().lower() != "attacker":
                continue
            try:
                i = int(str(idx_str).strip()) - 1
            except (TypeError, ValueError):
                continue
            if i < 0 or i >= len(txs):
                continue
            tx = txs[i]
            if not isinstance(tx, dict):
                continue
            h = _norm_tx_hash(tx.get("hash"))
            if h and h in seen:
                continue
            if h:
                seen.add(h)
            out.append(tx)
    if out:
        return out
    # Fallback: primary attacker_tx only
    one = _tx_by_hash(window, roles.get("attacker_tx"))
    return [one] if one is not None else []


def claimed_suppression_evidence_pack(
    window: Optional[dict], roles_or_parsed: Optional[dict]
) -> bool:
    return bool(
        diagnose_claimed_suppression_evidence_pack(window, roles_or_parsed)["ok"]
    )


def diagnose_claimed_suppression_evidence_pack(
    window: Optional[dict], roles_or_parsed: Optional[dict]
) -> dict:
    roles = _roles_blob(roles_or_parsed)
    atks = claimed_attacker_txs_from_tx_roles(window, roles_or_parsed)
    heur = score_label2_heuristics(atks)
    detail = {
        "ok": False,
        "label": 2,
        "claimed": {
            "attacker_tx": roles.get("attacker_tx"),
            "n_tx_roles_attacker": len(atks),
            "attacker_hashes": [
                _norm_tx_hash(t.get("hash")) for t in atks if isinstance(t, dict)
            ][:12],
        },
        "in_window": {"n_attacker_resolved": len(atks)},
        "fail_reasons": [],
        "geometry": heur,
    }
    if not (
        heur["transaction_cluster_2plus"]
        and heur["high_gas_efficiency"]
        and heur["meaningful_gas_magnitude"]
        and (heur["assert_failure"] or heur["high_gas_consumption"])
    ):
        if not heur["transaction_cluster_2plus"]:
            detail["fail_reasons"].append("cluster_2plus_failed")
        if not heur["high_gas_efficiency"]:
            detail["fail_reasons"].append("high_gas_efficiency_failed")
        if not heur["meaningful_gas_magnitude"]:
            detail["fail_reasons"].append("attacker_gas_magnitude_below_100k")
        if not (heur["assert_failure"] or heur["high_gas_consumption"]):
            detail["fail_reasons"].append(
                "neither_assert_failure_nor_high_gas_consumption"
            )
    else:
        detail["ok"] = True
    return detail


def claimed_attacker_has_label7_eligible_outer_selector(
    window: Optional[dict], roles_or_parsed: Optional[dict]
) -> bool:
    return bool(
        diagnose_claimed_attacker_label7_selector(window, roles_or_parsed)["ok"]
    )


def diagnose_claimed_attacker_label7_selector(
    window: Optional[dict], roles_or_parsed: Optional[dict]
) -> dict:
    """FIXED 2026-09-28: accepts a real liquidation EVENT log
    (``is_known_liquidation_event``) as well as a direct outer-selector
    match -- see window_has_label7_eligible_outer_selector's docstring for
    the RPC-validated reason (selector-only matched 0.2% of real ground
    truth; event-log matched 100%). Selector check kept as an OR-fallback."""
    roles = _roles_blob(roles_or_parsed)
    claimed_h = roles.get("attacker_tx")
    atk = _tx_by_hash(window, claimed_h)
    sel = _tx_outer_selector(atk) if atk is not None else None
    has_event = _tx_has_known_liquidation_event_log(atk) if atk is not None else False
    detail = {
        "ok": False,
        "label": 7,
        "claimed": {"attacker_tx": claimed_h},
        "in_window": {"attacker": atk is not None},
        "fail_reasons": [],
        "geometry": {
            "selector": sel,
            "in_known_liq_set": bool(sel and sel in KNOWN_LIQUIDATION_CALL_SELECTORS),
            "has_known_liquidation_event_log": has_event,
        },
    }
    if atk is None:
        detail["fail_reasons"].append("attacker_tx_not_in_window_or_null")
    elif has_event or (sel and sel in KNOWN_LIQUIDATION_CALL_SELECTORS):
        detail["ok"] = True
    elif not sel:
        detail["fail_reasons"].append("attacker_missing_outer_selector_and_no_liquidation_event_log")
    else:
        detail["fail_reasons"].append("attacker_selector_not_known_liquidation_call_and_no_liquidation_event_log")
    return detail


def _check_structural_precondition(parsed, window: Optional[dict]):
    """Objective window vs label. Not model self-confidence.

    Label 2: analyze_label_2 evidence pack via
    window_has_suppression_evidence_pack (cluster_2plus + high_gas_efficiency
    + (assert_failure OR high_gas_consumption)).

    Label 1: analyze_label_1 structural core via
    _window_has_insertion_sandwich (same_attacker_address + ordering +
    three distinct legs) -- EXISTS in window, independent of model roles.

    Label 7: PARTIAL/NEGATIVE outer-selector eligibility only via
    window_has_label7_eligible_outer_selector — closes opaque-selector
    path; does NOT validate Label 7.
    """
    if not isinstance(parsed, dict) or window is None:
        return False, None

    label = _normalize_label(parsed)
    if label == "benign" or label is None:
        return False, None
    try:
        label_i = int(label)
    except (TypeError, ValueError):
        return False, None

    min_tx = LABEL_MIN_WINDOW_TX.get(label_i)
    if min_tx is None:
        return False, None

    n_tx = _window_tx_count(window)
    if n_tx is None:
        # Still allow Label-2 when only attacker_transactions is present
        if label_i == 2 and isinstance(window.get("attacker_transactions"), list):
            n_tx = len(window.get("attacker_transactions") or [])
        else:
            return False, None

    if n_tx is not None and n_tx < min_tx:
        detail = {
            1: "Insertion requires three_transaction_sequence (>=3 txs)",
            2: (
                "Suppression requires transaction_cluster_2plus "
                "(len(attacker set)>1); window has "
                f"{n_tx} tx(s) so the cluster predicate cannot hold"
            ),
        }.get(
            label_i,
            f"label {label_i} requires >= {min_tx} window transactions "
            f"for its role structure",
        )
        return True, (
            f"structural_precondition_violation: predicted label {label_i} but "
            f"window has n_tx={n_tx} < min={min_tx} ({detail})."
        )

    # Label 2: full evidence pack (extends the old cluster-only check).
    if label_i == 2:
        heur = score_label2_heuristics(_suppression_attacker_txs(window))
        if not (
            heur["transaction_cluster_2plus"]
            and heur["high_gas_efficiency"]
            and heur["meaningful_gas_magnitude"]
            and (heur["assert_failure"] or heur["high_gas_consumption"])
        ):
            return True, (
                "structural_precondition_violation: predicted Suppression (2) but "
                "analyze_label_2 evidence pack fails "
                f"(cluster_2plus={heur['transaction_cluster_2plus']}, "
                f"high_gas_efficiency={heur['high_gas_efficiency']}, "
                f"high_gas_consumption={heur['high_gas_consumption']}, "
                f"assert_failure={heur['assert_failure']}; "
                "need cluster_2plus AND high_gas_efficiency AND "
                "(assert_failure OR high_gas_consumption))."
            )
        return False, None

    # Label 1: after min-tx, require Insertion sandwich shape in the window.
    if label_i == 1 and not _window_has_insertion_sandwich(window):
        return True, (
            "structural_precondition_violation: predicted Insertion (1) but "
            "window has no ordered (attacker, victim, profit) triple satisfying "
            "unified_heuristic_checker same_attacker_address + transaction_ordering "
            "(three_transaction_sequence shape) -- same core as analyze_label_1."
        )

    # Label 7: PARTIAL/NEGATIVE eligibility only — outer selector must be a
    # known liquidationCall/liquidateBorrow. Not a full Label-7 evidence pack;
    # escalate (do not pin benign) when the outer call is opaque/unrelated.
    if label_i == 7 and not window_has_label7_eligible_outer_selector(window):
        sels = sorted(
            {
                s
                for tx in (window.get("transactions") or [])
                if isinstance(tx, dict)
                for s in [_tx_outer_selector(tx)]
                if s
            }
        )
        return True, (
            "structural_precondition_violation: predicted Atomic Sandwich (7) but "
            "no window tx has an outer call selector in "
            "KNOWN_LIQUIDATION_CALL_SELECTORS "
            f"(seen={sels or ['<missing>']}; "
            "partial/negative eligibility gate only — closes opaque-selector "
            "ineligible path; does NOT validate Label 7)."
        )
    return False, None


def assess_confidence(
    classify_result: dict,
    at_live_edge: bool = False,
    window: Optional[dict] = None,
) -> dict:
    """Stage 3 decision after bare classify. See module docstring."""
    invalid, invalid_reason = _check_invalid_parse(classify_result)
    if invalid:
        return {
            "escalate": True,
            "triggers": ["invalid_parse"],
            "reasons": [invalid_reason],
            "structural_consistency": None,
            "suggested_candidate_label": None,
        }

    parsed = classify_result.get("parsed")
    consistency = consistency_tool.check_structural_consistency(parsed)

    triggers = []
    reasons = []
    suggested_candidate_label = None

    if consistency.get("is_structurally_consistent") is False:
        triggers.append("structural_inconsistency")
        issues = consistency.get("hash_field_issues") or []
        reasons.append(
            "structural inconsistency: " + ("; ".join(issues) if issues else "tag-value violation")
        )

    label = _normalize_label(parsed)
    if isinstance(label, int) and label in consistency_tool.CONFUSABLE_GROUPS:
        suggested_candidate_label = consistency_tool.CONFUSABLE_GROUPS[label]

    malformed, malformed_reason = _check_malformed_or_duplicate_hash(parsed)
    if malformed:
        triggers.append("malformed_or_duplicate_hash")
        reasons.append(malformed_reason)

    unreferenced, unreferenced_reason = _check_referential_integrity(parsed, window)
    if unreferenced:
        triggers.append("referential_integrity_violation")
        reasons.append(unreferenced_reason)

    precond, precond_reason = _check_structural_precondition(parsed, window)
    if precond:
        triggers.append("structural_precondition_violation")
        reasons.append(precond_reason)

    incomplete, incomplete_reason = _check_incompleteness(parsed, at_live_edge=at_live_edge)
    if incomplete:
        triggers.append("incompleteness")
        reasons.append(incomplete_reason)

    return {
        "escalate": len(triggers) > 0,
        "triggers": triggers,
        "reasons": reasons,
        "structural_consistency": consistency,
        "suggested_candidate_label": suggested_candidate_label,
    }


# ---------------------------------------------------------------------------
# STAGED (2026-09-28), NOT WIRED -- feedback-loop design item, see memory
# feedback-loop-design.md. Labels 0/5/6 had no structural or referential
# check at all (_check_structural_precondition and
# apply_attack_evidence_publish_bar only cover 1/2/3/4/7). These three
# pairs follow the EXACT same existential/referential shape as the
# checks above (window_has_* = does the window itself show the pattern;
# diagnose_claimed_*/claimed_* = do the model's claimed role txs actually
# point at it). Deliberately NOT called from _check_structural_precondition
# or apply_attack_evidence_publish_bar yet -- do that only after the diverge
# log shows these agree with real live/replay data, same rollout discipline
# the original publish bar used.
#
# Selector/address constants below are hand-copied from window_supplements.py
# (which itself imports confidence_gate -- importing it here would be
# circular) and content_router.py, same provenance-comment convention
# already used above for KNOWN_LIQUIDATION_CALL_SELECTORS. Keep in sync by
# hand if those source files change.
# ---------------------------------------------------------------------------

# Mint-shaped selectors. Provenance: 9- llm model training/content_router.py
# MINT_SELECTOR_HINTS (approximate on purpose -- selector-based, not a
# curated contract allowlist, since live mint contracts aren't enumerable
# in advance).
MINT_SELECTOR_HINTS = frozenset({
    "0x40c10f19", "0xa0712d68", "0x1249c58b",
    "0x6a627842", "0xefef39a1", "0xab834bab",
})

# NFT marketplace outer contracts. Provenance: window_supplements.py
# NFT_MARKETPLACES_ADDR (OpenSea Wyvern v1/v2, Seaport 1.1-1.5, LooksRare,
# X2Y2).
NFT_MARKETPLACES = frozenset({
    "0x7be8076f4ea4a4ad08075c2508e481d6c946d12b",
    "0x7f268357a8c2552623316e2562d90e642bb538e5",
    "0x00000000006c3852cbef3e08e8df289169ede581",
    "0x00000000000006c7676171937c444f6bde3d6282",
    "0x0000000000000ad24e80fd803c6ac37206a45f15",
    "0x00000000000001ad428e4906ae43d8f9852d0dd6",
    "0x00000000000000adc04c56bf30ac9d3c0aaf14dc",
    "0x59728544b08ab483533076417fbbb2fd0b17ce3a",
    "0x74312363e45dcaba76c59ec49a7aa8a65a67eed3",
})

# Nouns / Lil Nouns auction house (L5). Provenance: window_supplements.py
# NOUNS_PROXY / OVERBID_SELECTOR; increment percentages + tolerance from
# unified_heuristic_checker.analyze_label_5 (NOUNS_INCREMENT_PCT /
# LIL_NOUNS_INCREMENT_PCT / OVERBID_TOLERANCE_WEI). window_supplements.py's
# own LIL_NOUNS_PROXY constant is marked unused there (bids matched by
# selector, not a second proxy address) -- mirrored here for the same
# reason: any non-Nouns caller of the same selector is treated as the
# Lil Nouns (5%) case, same approximation the mining-time checker made.
NOUNS_PROXY = "0x830bd73e4184cef73443c15111a1df14e495c706"
OVERBID_SELECTOR = "0x659dd2b4"  # createBid(uint256 nounId) -- single uint256 arg
NOUNS_INCREMENT_PCT = 2
LIL_NOUNS_INCREMENT_PCT = 5
OVERBID_TOLERANCE_WEI = 1_000


def _decode_single_uint256_arg(tx: dict) -> Optional[int]:
    """First (and, for createBid, only) calldata word after the 4-byte
    selector, as an int. None if the calldata is too short to hold one."""
    inp = tx.get("input") or tx.get("calldata") or ""
    if not isinstance(inp, str):
        return None
    s = inp.strip()
    if not s.startswith("0x") or len(s) < 10 + 64:
        return None
    try:
        return int(s[10:10 + 64], 16)
    except ValueError:
        return None


def _gas_price_higher_or_equal(a: dict, v: dict) -> bool:
    """Port of unified_heuristic_checker.check_gas_price_higher (>=, both
    sides must be positive -- a missing/zero gasPrice is "unknown", not
    "lower")."""
    ag = _num_field(a.get("gasPrice"))
    vg = _num_field(v.get("gasPrice"))
    return ag > 0 and vg > 0 and ag >= vg


def _attacker_before_victim(a: dict, v: dict) -> bool:
    return _tx_block_index_key(a) < _tx_block_index_key(v)


def _attacker_after_victim(a: dict, v: dict) -> bool:
    """INV ordering -- Label 5 only (reactive backrun, not front-run)."""
    return _tx_block_index_key(a) > _tx_block_index_key(v)


def _different_senders(a: dict, v: dict) -> bool:
    af, vf = (a.get("from") or "").lower(), (v.get("from") or "").lower()
    return bool(af and vf and af != vf)


# ===== Label 0 -- Displacement ==============================================

def window_has_displacement_evidence(window: Optional[dict]) -> bool:
    """EXISTENTIAL: at least one ordered (attacker, victim) pair somewhere in
    the window with different senders, attacker-before-victim, and
    attacker gas >= victim gas -- the two-leg front-run shape from
    label_definitions.md. Does not apply the L3/L4 domain gate (that's a
    routing question, not an existence question)."""
    if not isinstance(window, dict):
        return False
    txs = [t for t in (window.get("transactions") or []) if isinstance(t, dict)]
    if len(txs) < 2:
        return False
    ordered = sorted(txs, key=_tx_block_index_key)
    n = len(ordered)
    for i in range(n):
        for j in range(i + 1, n):
            a, v = ordered[i], ordered[j]
            if _different_senders(a, v) and _gas_price_higher_or_equal(a, v):
                return True
    return False


def claimed_displacement_evidence(window: Optional[dict], roles_or_parsed: Optional[dict]) -> bool:
    return bool(diagnose_claimed_displacement_evidence(window, roles_or_parsed)["ok"])


def diagnose_claimed_displacement_evidence(
    window: Optional[dict], roles_or_parsed: Optional[dict]
) -> dict:
    """REFERENTIAL Label-0 check. Requires claimed attacker_tx/victim_tx to
    resolve in-window, different senders, attacker-before-victim, gas
    attacker>=victim, and non-null profit_tx (self-contradictory -- Label 0
    is two-leg only, a populated profit leg means the correct label was
    probably 1, not 0). Domain gate: same `to` + either leg a mint-selector
    hint should have routed to Label 3, not 0; victim `to` in
    NFT_MARKETPLACES should have routed to Label 4, not 0.
    """
    roles = _roles_blob(roles_or_parsed)
    claimed = {
        "attacker_tx": roles.get("attacker_tx"),
        "victim_tx": roles.get("victim_tx"),
        "profit_tx": roles.get("profit_tx"),
    }
    detail = {
        "ok": False, "label": 0, "claimed": claimed,
        "in_window": {"attacker": False, "victim": False},
        "fail_reasons": [], "geometry": {},
    }
    a = _tx_by_hash(window, claimed["attacker_tx"])
    v = _tx_by_hash(window, claimed["victim_tx"])
    detail["in_window"]["attacker"] = a is not None
    detail["in_window"]["victim"] = v is not None
    if a is None:
        detail["fail_reasons"].append("attacker_tx_not_in_window_or_null")
    if v is None:
        detail["fail_reasons"].append("victim_tx_not_in_window_or_null")
    if a is None or v is None:
        return detail

    if not _is_null_like(claimed["profit_tx"]):
        detail["fail_reasons"].append(
            "profit_tx_populated_on_two_leg_label -- Displacement has no "
            "profit leg; a non-null profit_tx suggests Label 1, not 0"
        )

    ato = (a.get("to") or "").lower() or None
    vto = (v.get("to") or "").lower() or None
    sel_a = _tx_outer_selector(a)
    sel_v = _tx_outer_selector(v)
    detail["geometry"] = {
        "from_A": (a.get("from") or "").lower() or None,
        "from_V": (v.get("from") or "").lower() or None,
        "to_A": ato, "to_V": vto, "sel_A": sel_a, "sel_V": sel_v,
        "order_keys": [list(_tx_block_index_key(a)), list(_tx_block_index_key(v))],
        "gasPrice_A": a.get("gasPrice"), "gasPrice_V": v.get("gasPrice"),
    }
    if not _different_senders(a, v):
        detail["fail_reasons"].append("victim_from_not_different_from_attacker")
    if not _attacker_before_victim(a, v):
        detail["fail_reasons"].append("order_not_attacker_before_victim")
    if not _gas_price_higher_or_equal(a, v):
        detail["fail_reasons"].append("attacker_gas_not_gte_victim_gas")
    else:
        # 2026-09-30 (cycle 3 manual audit): on 2000/2000 real ground-truth Label-0
        # windows (raft_splits_v19 train+val+test) the attacker's gasPrice is
        # STRICTLY greater than the victim's -- equal price is not a displacement.
        if _num_field(a.get("gasPrice")) <= _num_field(v.get("gasPrice")):
            detail["fail_reasons"].append("attacker_gas_not_strictly_gt_victim_gas")
    # Same 2000/2000: the real attacker tx always carries calldata (never a plain
    # value transfer). Only fires when the input field is present and empty.
    _in = a.get("input", a.get("calldata"))
    if _in is not None and str(_in).lower() in ("0x", "") and not a.get("selector"):
        detail["fail_reasons"].append("attacker_tx_is_plain_transfer_no_calldata")
    if ato and vto and ato == vto and (
        (sel_a and sel_a in MINT_SELECTOR_HINTS) or (sel_v and sel_v in MINT_SELECTOR_HINTS)
    ):
        detail["fail_reasons"].append(
            "same_to_with_mint_selector_should_route_label_3_not_0"
        )
    if vto and vto in NFT_MARKETPLACES:
        detail["fail_reasons"].append(
            "victim_to_is_nft_marketplace_should_route_label_4_not_0"
        )

    if not detail["fail_reasons"]:
        detail["ok"] = True
    return detail


# ===== Label 5 -- NFT Auction Reactive Overbid ==============================

def window_has_overbid_evidence(window: Optional[dict]) -> bool:
    """EXISTENTIAL: some ordered (victim, attacker) pair -- attacker's
    createBid succeeds and comes strictly after the victim's createBid on
    the same auction contract, different senders. Requires the ATTACKER's
    tx to succeed (a beaten bid isn't guaranteed to revert -- that's not
    a real signal per analyze_label_5's own R5, which checks the
    attacker's status, not the victim's). Does not require the exact
    increment match (that's referential-only, needs which leg is "claimed
    attacker" to compute the right pct)."""
    if not isinstance(window, dict):
        return False
    txs = [t for t in (window.get("transactions") or []) if isinstance(t, dict)]
    bids = [t for t in txs if _tx_outer_selector(t) == OVERBID_SELECTOR
            and (t.get("to") or "").lower() == NOUNS_PROXY]
    if len(bids) < 2:
        return False
    ordered = sorted(bids, key=_tx_block_index_key)
    for i in range(len(ordered)):
        for j in range(i + 1, len(ordered)):
            v, a = ordered[i], ordered[j]  # v strictly earlier
            if _different_senders(a, v) and a.get("status", 1) == 1:
                return True
    return False


def claimed_overbid_evidence(window: Optional[dict], roles_or_parsed: Optional[dict]) -> bool:
    return bool(diagnose_claimed_overbid_evidence(window, roles_or_parsed)["ok"])


def diagnose_claimed_overbid_evidence(
    window: Optional[dict], roles_or_parsed: Optional[dict]
) -> dict:
    """REFERENTIAL Label-5 check. Requires claimed attacker_tx/victim_tx to
    resolve in-window, different senders, attacker AFTER victim (inverted
    ordering -- this is reactive backrunning, not a front-run), the
    ATTACKER's tx succeeded (per analyze_label_5's own R5 -- a beaten bid
    isn't guaranteed to revert, so the victim's status is not a real
    signal and is not checked), both calls to the same auction proxy with
    the overbid selector, and the attacker's bid within
    OVERBID_TOLERANCE_WEI of the victim's bid plus the required minimum
    increment (decoded directly from each tx's calldata word, not from a
    precomputed detector field).
    """
    roles = _roles_blob(roles_or_parsed)
    claimed = {"attacker_tx": roles.get("attacker_tx"), "victim_tx": roles.get("victim_tx")}
    detail = {
        "ok": False, "label": 5, "claimed": claimed,
        "in_window": {"attacker": False, "victim": False},
        "fail_reasons": [], "geometry": {},
    }
    a = _tx_by_hash(window, claimed["attacker_tx"])
    v = _tx_by_hash(window, claimed["victim_tx"])
    detail["in_window"]["attacker"] = a is not None
    detail["in_window"]["victim"] = v is not None
    if a is None:
        detail["fail_reasons"].append("attacker_tx_not_in_window_or_null")
    if v is None:
        detail["fail_reasons"].append("victim_tx_not_in_window_or_null")
    if a is None or v is None:
        return detail

    sel_a, sel_v = _tx_outer_selector(a), _tx_outer_selector(v)
    ato, vto = (a.get("to") or "").lower() or None, (v.get("to") or "").lower() or None
    detail["geometry"] = {
        "from_A": (a.get("from") or "").lower() or None,
        "from_V": (v.get("from") or "").lower() or None,
        "to_A": ato, "to_V": vto, "sel_A": sel_a, "sel_V": sel_v,
        "order_keys": [list(_tx_block_index_key(a)), list(_tx_block_index_key(v))],
        "attacker_status": a.get("status"), "victim_status": v.get("status"),
    }
    if sel_a != OVERBID_SELECTOR:
        detail["fail_reasons"].append("attacker_selector_not_overbid_createBid")
    if sel_v != OVERBID_SELECTOR:
        detail["fail_reasons"].append("victim_selector_not_overbid_createBid")
    if not (ato and vto and ato == vto):
        detail["fail_reasons"].append("attacker_and_victim_not_same_auction_contract")
    if not _different_senders(a, v):
        detail["fail_reasons"].append("victim_from_not_different_from_attacker")
    if not _attacker_after_victim(a, v):
        detail["fail_reasons"].append("order_not_attacker_after_victim")
    if a.get("status", 1) != 1:
        detail["fail_reasons"].append("attacker_tx_not_successful")

    v_val = _decode_single_uint256_arg(v)
    a_val = _decode_single_uint256_arg(a)
    detail["geometry"]["victim_bid_wei"] = v_val
    detail["geometry"]["attacker_bid_wei"] = a_val
    if v_val is None or a_val is None:
        detail["fail_reasons"].append("could_not_decode_bid_value_from_calldata")
    elif v_val > 0:
        pct = NOUNS_INCREMENT_PCT if ato == NOUNS_PROXY else LIL_NOUNS_INCREMENT_PCT
        minimum = v_val + (v_val * pct // 100)
        deviation = abs(a_val - minimum)
        detail["geometry"]["minimum_required_wei"] = minimum
        detail["geometry"]["deviation_wei"] = deviation
        if deviation > OVERBID_TOLERANCE_WEI:
            detail["fail_reasons"].append(
                f"bid_not_minimum_increment (deviation={deviation} wei > tolerance)"
            )
    else:
        detail["fail_reasons"].append("victim_bid_value_zero_or_unreadable")

    if not detail["fail_reasons"]:
        detail["ok"] = True
    return detail


# ===== Label 6 -- Liquidation Oracle Displacement ===========================

def window_has_oracle_liquidation_evidence(window: Optional[dict]) -> bool:
    """EXISTENTIAL: window contains a real oracle AnswerUpdated log AND a
    real Aave/Compound liquidation EVENT log (not just an outer-call
    selector match -- see _tx_has_known_liquidation_event_log for why)
    after it. Coarser than the mining-time checker (no self-liquidation /
    asset-match check -- those need precomputed detector fields or
    calldata decoding beyond this, out of scope for a live structural
    check; see memory feedback-loop-design.md)."""
    if not isinstance(window, dict):
        return False
    txs = [t for t in (window.get("transactions") or []) if isinstance(t, dict)]
    oracle_txs = [t for t in txs if _tx_has_oracle_answer_updated_log(t)]
    liq_txs = [t for t in txs if _tx_has_known_liquidation_event_log(t)]
    if not oracle_txs or not liq_txs:
        return False
    earliest_oracle = min(_tx_block_index_key(t) for t in oracle_txs)
    return any(_tx_block_index_key(t) > earliest_oracle for t in liq_txs)


def _tx_has_known_liquidation_event_log(tx: dict) -> bool:
    """True if this tx carries a real Aave V1/V2 LiquidationCall or
    Compound LiquidateBorrow EVENT log.

    2026-09-28, RPC-validated (60/60 real ground-truth L6/L7 attacker txs,
    30 each, all carry this log): checking the tx's own OUTER CALL
    SELECTOR against KNOWN_LIQUIDATION_CALL_SELECTORS is nearly useless in
    practice -- scanning the full labeled L6/L7 training set (3418
    windows), the real attacker tx's outer selector matched that allowlist
    in only 6 cases (0.2%). Real liquidation bots dispatch through their
    own opaque/gas-optimized proxy contracts, not by calling
    liquidationCall/liquidateBorrow directly -- the outer selector is
    essentially never the protocol's own ABI selector. The EVENT the
    lending pool itself emits survives that wrapping regardless of how the
    caller dispatched into it, the same principle as the oracle-log check
    above. This is the SAME set event_anchored_window.py's LIQ_TOPICS
    already uses to find liquidation txs when building windows; the flag
    read here (``is_known_liquidation_event``) is that same computation,
    just exposed onto the tx dict (2026-09-28, from receipts already
    fetched, zero extra RPC).

    NOTE: KNOWN_LIQUIDATION_CALL_SELECTORS is still used by the
    ALREADY-LIVE Label-7 checks below (window_has_label7_eligible_outer_
    selector / claimed_attacker_has_label7_eligible_outer_selector /
    apply_attack_evidence_publish_bar's label-7 branch in verdict_rules.py)
    -- this finding suggests that production check likely has the same
    near-zero real coverage. NOT changed here without the user's
    go-ahead, since that path is live today; flagged in memory
    feedback-loop-design.md.
    """
    return bool(tx.get("is_known_liquidation_event"))


def _tx_has_oracle_answer_updated_log(tx: dict) -> bool:
    """True if this tx carries a real Chainlink AnswerUpdated event.

    Window tx dicts do NOT carry raw receipt logs (chain_tool only keeps
    token_transfers derived from them) -- re-fetching receipts here would
    add a live RPC call inside what is meant to be a cheap structural
    check. Instead this reads the ``is_oracle_answer_updated`` flag that
    event_anchored_window.py's ``_mk_tx`` now attaches (2026-09-28, from
    receipts it already fetches -- zero extra RPC). Windows built by a
    path that doesn't set this flag are treated as False (unknown treated
    as absent, a known limitation -- see memory feedback-loop-design.md).
    """
    return bool(tx.get("is_oracle_answer_updated"))


def claimed_oracle_liquidation_evidence(window: Optional[dict], roles_or_parsed: Optional[dict]) -> bool:
    return bool(diagnose_claimed_oracle_liquidation_evidence(window, roles_or_parsed)["ok"])


def diagnose_claimed_oracle_liquidation_evidence(
    window: Optional[dict], roles_or_parsed: Optional[dict]
) -> dict:
    """REFERENTIAL Label-6 check. Requires claimed oracle_tx to resolve
    in-window and really carry an AnswerUpdated log, claimed attacker_tx to
    resolve and really carry a known liquidation EVENT log (not just an
    outer-call selector match -- see _tx_has_known_liquidation_event_log),
    and the oracle tx to order strictly before the liquidation tx. Does
    NOT check self-liquidation (H3) or oracle-asset-matches-liquidation
    (H5) -- both need data this module doesn't have live; left unchecked
    rather than faked, per the module's None-means-unknown convention.
    """
    roles = _roles_blob(roles_or_parsed)
    claimed = {"attacker_tx": roles.get("attacker_tx"), "oracle_tx": roles.get("oracle_tx")}
    detail = {
        "ok": False, "label": 6, "claimed": claimed,
        "in_window": {"attacker": False, "oracle": False},
        "fail_reasons": [], "geometry": {},
    }
    atk = _tx_by_hash(window, claimed["attacker_tx"])
    orc = _tx_by_hash(window, claimed["oracle_tx"])
    detail["in_window"]["attacker"] = atk is not None
    detail["in_window"]["oracle"] = orc is not None
    if atk is None:
        detail["fail_reasons"].append("attacker_tx_not_in_window_or_null")
    if orc is None:
        detail["fail_reasons"].append("oracle_tx_not_in_window_or_null")
    if atk is None or orc is None:
        return detail

    atk_has_liq_event = _tx_has_known_liquidation_event_log(atk)
    has_log = _tx_has_oracle_answer_updated_log(orc)
    detail["geometry"] = {
        "attacker_selector": _tx_outer_selector(atk),
        "attacker_has_liquidation_event_log": atk_has_liq_event,
        "oracle_has_answer_updated_log": has_log,
        "order_keys": [list(_tx_block_index_key(orc)), list(_tx_block_index_key(atk))],
    }
    if not atk_has_liq_event:
        detail["fail_reasons"].append("attacker_tx_missing_known_liquidation_event_log")
    if not has_log:
        detail["fail_reasons"].append("oracle_tx_missing_answer_updated_log")
    if not (_tx_block_index_key(orc) < _tx_block_index_key(atk)):
        detail["fail_reasons"].append("order_not_oracle_before_liquidation")

    if not detail["fail_reasons"]:
        detail["ok"] = True
    return detail


if __name__ == "__main__":
    test_cases = [
        {
            "desc": "Label 2 with evidence pack -- no escalate",
            "classify_result": {"parsed": {
                "label": 2, "attacker_tx": "0x" + "a" * 64, "victim_tx": None,
                "profit_tx": None, "oracle_tx": None,
                "tx_roles": {"1": "attacker", "2": "attacker"},
            }, "is_valid_strict": True, "is_valid_lenient": True},
            "window": {"transactions": [
                {"hash": "0x" + "a" * 64, "role": "attacker",
                 "gasUsed": 3990000, "gas": 4000000, "status": 1},
                {"hash": "0x" + "b" * 64, "role": "attacker",
                 "gasUsed": 3990000, "gas": 4000000, "status": 0},
            ]},
            "at_live_edge": False,
            "expect_escalate": False,
        },
        {
            "desc": "Label 2 single-tx -- structural_precondition_violation",
            "classify_result": {"parsed": {
                "label": 2, "attacker_tx": "0x" + "a" * 64, "victim_tx": None,
                "profit_tx": None, "oracle_tx": None,
                "tx_roles": {"1": "attacker"},
            }, "is_valid_strict": True, "is_valid_lenient": True},
            "window": {"transactions": [
                {"hash": "0x" + "a" * 64, "role": "attacker",
                 "gasUsed": 3990000, "gas": 4000000, "status": 1},
            ]},
            "at_live_edge": False,
            "expect_escalate": True,
            "expect_trigger": "structural_precondition_violation",
        },
        {
            "desc": "Label 2 cluster without exhaustion -- structural_precondition_violation",
            "classify_result": {"parsed": {
                "label": 2, "attacker_tx": "0x" + "a" * 64, "victim_tx": None,
                "profit_tx": None, "oracle_tx": None,
                "tx_roles": {"1": "attacker", "2": "attacker"},
            }, "is_valid_strict": True, "is_valid_lenient": True},
            "window": {"transactions": [
                {"hash": "0x" + "a" * 64, "role": "attacker",
                 "gasUsed": 50000, "gas": 200000, "status": 1},
                {"hash": "0x" + "b" * 64, "role": "attacker",
                 "gasUsed": 60000, "gas": 200000, "status": 1},
            ]},
            "at_live_edge": False,
            "expect_escalate": True,
            "expect_trigger": "structural_precondition_violation",
        },
        {
            "desc": "Label 1 on 2-tx window -- structural_precondition_violation",
            "classify_result": {"parsed": {
                "label": 1,
                "attacker_tx": "0x" + "a" * 64,
                "victim_tx": "0x" + "b" * 64,
                "profit_tx": "0x" + "c" * 64,
                "oracle_tx": None,
                "tx_roles": {"1": "attacker", "2": "victim", "3": "profit"},
            }, "is_valid_strict": True, "is_valid_lenient": True},
            "window": {"transactions": [{}, {}]},
            "at_live_edge": False,
            "expect_escalate": True,
            "expect_trigger": "structural_precondition_violation",
        },
        {
            "desc": "Label 1 with sandwich shape -- no escalate",
            "classify_result": {"parsed": {
                "label": 1,
                "attacker_tx": "0x" + "a" * 64,
                "victim_tx": "0x" + "b" * 64,
                "profit_tx": "0x" + "c" * 64,
                "oracle_tx": None,
                "tx_roles": {"1": "attacker", "2": "victim", "3": "profit"},
            }, "is_valid_strict": True, "is_valid_lenient": True},
            "window": {"transactions": [
                {"hash": "0x" + "a" * 64, "from": "0xatt", "to": "0xrouter",
                 "blockNumber": 1, "transactionIndex": 1},
                {"hash": "0x" + "b" * 64, "from": "0xvic", "to": "0xrouter",
                 "blockNumber": 1, "transactionIndex": 2},
                {"hash": "0x" + "c" * 64, "from": "0xatt", "to": "0xrouter",
                 "blockNumber": 1, "transactionIndex": 3},
            ]},
            "at_live_edge": False,
            "expect_escalate": False,
        },
        {
            "desc": "Label 1 multi-from no sandwich -- structural_precondition_violation",
            "classify_result": {"parsed": {
                "label": 1,
                "attacker_tx": "0x" + "a" * 64,
                "victim_tx": "0x" + "b" * 64,
                "profit_tx": "0x" + "c" * 64,
                "oracle_tx": None,
                "tx_roles": {"1": "attacker", "2": "victim", "3": "profit"},
            }, "is_valid_strict": True, "is_valid_lenient": True},
            "window": {"transactions": [
                {"hash": "0x" + "a" * 64, "from": "0x1", "to": "0xaa",
                 "blockNumber": 1, "transactionIndex": 1},
                {"hash": "0x" + "b" * 64, "from": "0x2", "to": "0xbb",
                 "blockNumber": 1, "transactionIndex": 2},
                {"hash": "0x" + "c" * 64, "from": "0x3", "to": "0xcc",
                 "blockNumber": 1, "transactionIndex": 3},
            ]},
            "at_live_edge": False,
            "expect_escalate": True,
            "expect_trigger": "structural_precondition_violation",
        },
        {
            "desc": "Confusable label 0, consistent -- no escalate from confusable alone",
            "classify_result": {"parsed": {
                "label": 0, "attacker_tx": "0x" + "a" * 64, "victim_tx": "0x" + "b" * 64,
                "profit_tx": None, "oracle_tx": None,
                "tx_roles": {"1": "attacker", "2": "victim"},
            }, "is_valid_strict": True, "is_valid_lenient": True},
            "window": {"transactions": [{}, {}]},
            "at_live_edge": False,
            "expect_escalate": False,
        },
        {
            "desc": "Invalid parse -- always escalate",
            "classify_result": {"parsed": None, "is_valid_strict": False, "is_valid_lenient": False},
            "window": None,
            "at_live_edge": False,
            "expect_escalate": True,
        },
        {
            "desc": "Duplicate role hash -- malformed_or_duplicate_hash",
            "classify_result": {"parsed": {
                "label": 1,
                "attacker_tx": "0x" + "a" * 64,
                "victim_tx": "0x" + "b" * 64,
                "profit_tx": "0x" + "b" * 64,
                "oracle_tx": None,
                "tx_roles": {"1": "attacker", "2": "victim"},
            }, "is_valid_strict": True, "is_valid_lenient": True},
            "window": {"transactions": [{}, {}, {}]},
            "at_live_edge": False,
            "expect_escalate": True,
        },
        {
            "desc": "Address-length profit_tx -- malformed_or_duplicate_hash",
            "classify_result": {"parsed": {
                "label": 1,
                "attacker_tx": "0x" + "a" * 64,
                "victim_tx": "0x" + "b" * 64,
                "profit_tx": "0x" + "c" * 40,
                "oracle_tx": None,
                "tx_roles": {"1": "attacker", "2": "victim", "3": "profit"},
            }, "is_valid_strict": True, "is_valid_lenient": True},
            "window": {"transactions": [{}, {}, {}]},
            "at_live_edge": False,
            "expect_escalate": True,
        },
        {
            "desc": "Complete label 1 with 3 txs -- no escalate",
            "classify_result": {"parsed": {
                "label": 1,
                "attacker_tx": "0x" + "a" * 64,
                "victim_tx": "0x" + "b" * 64,
                "profit_tx": "0x" + "c" * 64,
                "oracle_tx": None,
                "tx_roles": {"1": "attacker", "2": "victim", "3": "profit"},
            }, "is_valid_strict": True, "is_valid_lenient": True},
            "window": {"transactions": [
                {"hash": "0x" + "a" * 64, "from": "0xatt", "to": "0xdex",
                 "blockNumber": 10, "transactionIndex": 1},
                {"hash": "0x" + "b" * 64, "from": "0xvic", "to": "0xdex",
                 "blockNumber": 10, "transactionIndex": 2},
                {"hash": "0x" + "c" * 64, "from": "0xatt", "to": "0xdex",
                 "blockNumber": 10, "transactionIndex": 3},
            ]},
            "at_live_edge": False,
            "expect_escalate": False,
        },
        {
            "desc": "Label 7 with non-null victim_tx -- structural_inconsistency",
            "classify_result": {"parsed": {
                "label": 7, "attacker_tx": "0x" + "e" * 64, "victim_tx": "0x" + "f" * 64,
                "profit_tx": None, "oracle_tx": None,
                "tx_roles": {"1": "attacker", "2": "normal"},
            }, "is_valid_strict": True, "is_valid_lenient": True},
            # Eligible outer selector so this case isolates schema inconsistency
            # (not the Label-7 negative selector gate).
            "window": {"transactions": [
                {"hash": "0x" + "e" * 64, "input": "0x00a718a9" + "00" * 32},
            ]},
            "at_live_edge": False,
            "expect_escalate": True,
        },
        {
            "desc": "Label 7 opaque 0x00000000 -- structural_precondition_violation (neg gate)",
            "classify_result": {"parsed": {
                "label": 7, "attacker_tx": "0x" + "e" * 64, "victim_tx": None,
                "profit_tx": None, "oracle_tx": None,
                "tx_roles": {"1": "attacker"},
            }, "is_valid_strict": True, "is_valid_lenient": True},
            "window": {"transactions": [
                {"hash": "0x" + "e" * 64, "input": "0x00000000" + "00" * 32,
                 "from": "0xatt", "to": "0xbot"},
            ]},
            "at_live_edge": False,
            "expect_escalate": True,
            "expect_trigger": "structural_precondition_violation",
        },
        {
            "desc": "Label 7 with Aave liquidationCall outer selector -- no escalate",
            "classify_result": {"parsed": {
                "label": 7, "attacker_tx": "0x" + "e" * 64, "victim_tx": None,
                "profit_tx": None, "oracle_tx": None,
                "tx_roles": {"1": "attacker"},
            }, "is_valid_strict": True, "is_valid_lenient": True},
            "window": {"transactions": [
                {"hash": "0x" + "e" * 64, "input": "0x00a718a9" + "00" * 64,
                 "from": "0xatt", "to": "0xaave"},
            ]},
            "at_live_edge": False,
            "expect_escalate": False,
        },
        {
            "desc": "Benign clean",
            "classify_result": {"parsed": {
                "label": "benign", "attacker_tx": None, "victim_tx": None,
                "profit_tx": None, "oracle_tx": None,
                "tx_roles": {"1": "normal", "2": "normal"},
            }, "is_valid_strict": True, "is_valid_lenient": True},
            "window": {"transactions": [{}]},
            "at_live_edge": True,
            "expect_escalate": False,
        },
    ]

    all_passed = True
    for case in test_cases:
        result = assess_confidence(
            case["classify_result"],
            at_live_edge=case["at_live_edge"],
            window=case.get("window"),
        )
        ok = result["escalate"] == case["expect_escalate"]
        expect_trig = case.get("expect_trigger")
        if ok and expect_trig:
            ok = expect_trig in (result.get("triggers") or [])
        all_passed = all_passed and ok
        status = "PASS" if ok else "FAIL"
        print(f"[{status}] {case['desc']}")
        print(f"   escalate={result['escalate']} triggers={result['triggers']}")
        if not ok:
            print(f"   EXPECTED escalate={case['expect_escalate']} trigger={expect_trig}")
        print()

    print("ALL SMOKE TESTS PASSED" if all_passed else "SOME SMOKE TESTS FAILED -- see above")
    raise SystemExit(0 if all_passed else 1)
