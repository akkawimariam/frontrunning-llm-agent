"""
live_window_filter.py
=====================
Evidence-anchored transaction cap for live / role-blank classify windows.

Training uses max_normal_attack=0 on role-tagged gold windows (~2-3 txs).
Live and historical-replay classify windows are role-blank (no role tags),
so the old path passed every transaction uncapped (15-26 txs).

v1 (evidence-anchored pack):
  Score txs, expand chronologically to LIVE_ROLE_BLANK_MAX_TX (4).

v2 (training-shaped pack + resource-key tie-break):
  1. Score each tx (+ tip, interesting selector, token transfer, gas).
  2. Boost / tag txs touching builder resource_key (_live_construction).
  3. Set internal role ``evidence`` on tagged txs (filter-only; stripped
     from model-visible JSON by prompt_format.format_transaction).
  4. Apply max_normal_attack=0 (keep evidence legs, drop background).
  5. If still > max_tx, trim chronologically around top-score span.

Does NOT use ground-truth attacker/victim labels.
"""

from __future__ import annotations
import sys as _sys, pathlib as _pl  # repository bootstrap: put paths.py and all section folders on sys.path
_sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / 'paths.py').exists())))
import paths as _paths; _paths.add_to_sys_path()

import copy
import os
from typing import Any, Dict, List, Optional, Set, Tuple

# Was 4 to mimic the v12 role-based cap-0 training shape (attacker+victim only).
# v13 retrains on role-blind windows keeping ~12 background txs, so the live
# packer should pass most of the built window through instead of hard-isolating
# a 2-tx displacement pair. Keep in sync with the retrain's
# --max-normal-txns-attack / --max-normal-txns-benign value.
# Overridable via env for the replay cap-sweep ablation (0/4/8/12/uncapped);
# 0 or negative = no cap (pass the whole built window).
try:
    LIVE_ROLE_BLANK_MAX_TX = int(os.environ.get("LIVE_ROLE_BLANK_MAX_TX", "20"))
except ValueError:
    LIVE_ROLE_BLANK_MAX_TX = 20
if LIVE_ROLE_BLANK_MAX_TX <= 0:
    LIVE_ROLE_BLANK_MAX_TX = 10_000  # effectively uncapped

# The 2-tx "displacement pair" shortcut in prepare_role_blank_prompt_window
# dropped the gold attacker/victim legs 37-63% of the time for L0/L1/L7
# (measured on the v14 replay): it picks a pair by gas-price ordering, which
# often is not the real pair, then that pair REPLACES the whole window.
# Disabled by default -- always use the mandatory-first / filtered pack, which
# keeps the evidence-tagged legs and score-fills to LIVE_ROLE_BLANK_MAX_TX
# (leg preservation 98-100% at max_tx=20). Re-enable via env for ablation.
DISPLACEMENT_PAIR_SHORTCUT = os.environ.get("LIVE_DISPLACEMENT_PAIR_SHORTCUT", "0") == "1"
EVIDENCE_SCORE_THRESHOLD = 200
EVIDENCE_INTERNAL_ROLE = "evidence"
RESOURCE_KEY_SCORE_BOOST = 300


def _tx_sort_key(tx: dict) -> Tuple[int, int]:
    bn = tx.get("blockNumber")
    if bn is None:
        bn = tx.get("block_number")
    ti = tx.get("transactionIndex")
    if ti is None:
        ti = tx.get("transaction_index")
    try:
        return (int(bn or 0), int(ti or 0))
    except (TypeError, ValueError):
        return (0, 0)


def _tip_block(window: dict) -> Optional[int]:
    meta = window.get("_live_construction") or {}
    tip = meta.get("tip_block")
    if tip is not None:
        try:
            return int(tip)
        except (TypeError, ValueError):
            pass
    bns: List[int] = []
    for tx in window.get("transactions") or []:
        if not isinstance(tx, dict):
            continue
        try:
            bns.append(int(tx.get("blockNumber") or tx.get("block_number") or 0))
        except (TypeError, ValueError):
            pass
    return max(bns) if bns else None


def _has_non_native_transfer(tx: dict) -> bool:
    for tr in tx.get("token_transfers") or []:
        if not isinstance(tr, dict):
            continue
        rc = tr.get("rawContract") if isinstance(tr.get("rawContract"), dict) else {}
        addr = (rc.get("address") or tr.get("address") or "")
        s = str(addr).strip().upper()
        if s and s not in ("0XETH", "ETH"):
            return True
        if tr.get("tokenType") in ("ERC20", "ERC721", "ERC1155"):
            return True
    return False


def _score_tx(tx: dict, tip: Optional[int], interesting_fn) -> int:
    score = 0
    try:
        bn = int(tx.get("blockNumber") or tx.get("block_number") or 0)
    except (TypeError, ValueError):
        bn = 0
    if tip is not None and bn == tip:
        score += 1000
    if interesting_fn(tx):
        score += 500
    if _has_non_native_transfer(tx):
        score += 200
    try:
        gp = int(tx.get("gasPrice") or 0)
        score += min(gp // 1_000_000_000, 100)
    except (TypeError, ValueError):
        pass
    return score


def _anchor_indices(txs: List[dict], tip: Optional[int], interesting_fn) -> List[int]:
    scores = [_score_tx(t, tip, interesting_fn) for t in txs]
    anchors = [i for i, s in enumerate(scores) if s >= 500]
    if anchors:
        return anchors
    anchors = [i for i, s in enumerate(scores) if s >= 1000]
    if anchors:
        return anchors
    if len(txs) <= 1:
        return [0] if txs else []
    return [0, len(txs) - 1]


def _expand_span(lo: int, hi: int, n: int, max_tx: int) -> Tuple[int, int]:
    while hi - lo + 1 < max_tx and (lo > 0 or hi < n - 1):
        if lo > 0 and hi < n - 1:
            if lo <= (n - 1 - hi):
                lo -= 1
            else:
                hi += 1
        elif lo > 0:
            lo -= 1
        else:
            hi += 1
    if hi - lo + 1 > max_tx:
        mid = (lo + hi) // 2
        half = max_tx // 2
        lo = max(0, mid - half)
        hi = min(n - 1, lo + max_tx - 1)
        lo = max(0, hi - max_tx + 1)
    return lo, hi


def _norm_addr(addr: Any) -> str:
    if addr is None:
        return ""
    s = str(addr).strip().lower()
    if s in ("", "none", "null", "0xeth", "eth"):
        return ""
    if not s.startswith("0x"):
        s = "0x" + s
    return s


def _resource_key(window: dict) -> str:
    meta = window.get("_live_construction") or {}
    return _norm_addr(meta.get("resource_key"))


def _tx_touches_resource_key(tx: dict, resource_key: str) -> bool:
    if not resource_key:
        return False
    rk = resource_key.lower()
    if _norm_addr(tx.get("from")) == rk or _norm_addr(tx.get("to")) == rk:
        return True
    for tr in tx.get("token_transfers") or []:
        if not isinstance(tr, dict):
            continue
        rc = tr.get("rawContract") if isinstance(tr.get("rawContract"), dict) else {}
        if _norm_addr(rc.get("address")) == rk:
            return True
        if _norm_addr(tr.get("address")) == rk:
            return True
    return False


def score_tx_for_evidence(tx: dict, tip: Optional[int], interesting_fn) -> int:
    """Public scorer for probes / tests."""
    score = _score_tx(tx, tip, interesting_fn)
    return score


def _effective_scores(
    txs: List[dict], tip: Optional[int], interesting_fn, resource_key: str
) -> List[int]:
    scores = [_score_tx(t, tip, interesting_fn) for t in txs]
    if resource_key:
        for i, tx in enumerate(txs):
            if _tx_touches_resource_key(tx, resource_key):
                scores[i] += RESOURCE_KEY_SCORE_BOOST
    return scores


def _tag_evidence_transactions(
    window: dict,
    *,
    resource_key: str,
    interesting_fn,
) -> Tuple[dict, List[int]]:
    """Return window copy with internal evidence roles + effective scores."""
    out = copy.deepcopy(window)
    txs = [t for t in (out.get("transactions") or []) if isinstance(t, dict)]
    tip = _tip_block(out)
    scores = _effective_scores(txs, tip, interesting_fn, resource_key)
    tagged: List[dict] = []
    for tx, score in zip(txs, scores):
        t = copy.deepcopy(tx)
        touches = _tx_touches_resource_key(t, resource_key)
        if score >= EVIDENCE_SCORE_THRESHOLD or touches:
            t["role"] = EVIDENCE_INTERNAL_ROLE
        tagged.append(t)
    out["transactions"] = tagged
    return out, scores


def _gas_price(tx: dict) -> int:
    try:
        return int(tx.get("gasPrice") or 0)
    except (TypeError, ValueError):
        return 0


def _extend_displacement_pair(
    pair: List[dict],
    filtered: List[dict],
    *,
    resource_key: str,
    max_tx: int,
) -> List[dict]:
    """Grow a bare [attacker, victim] displacement pair with any trailing legs
    that let the model distinguish Displacement (L0, two legs) from Insertion
    (L1, attacker/victim/attacker-profit) itself.

    A hard 2-tx return structurally hides the back-run leg of an insertion
    sandwich, which collapsed L1 recall (86%% -> 17%%) in historical replay.
    We add ONLY txs AFTER the victim that share the attacker's ``from``
    address (the searcher closing / profiting on its own position) — a
    specific insertion-sandwich signature. Trailing txs that merely touch
    ``resource_key`` are NOT added: padding pure displacement windows toward
    3-4 txs is what made the model over-call L1 (L0 accuracy 0%) in v7.
    Chronological order is preserved; nothing before the attacker is added.
    ``resource_key`` is accepted for signature symmetry but unused here.
    """
    if len(pair) < 2 or max_tx <= 2:
        return pair[:max_tx] if max_tx > 0 else pair

    attacker, victim = pair[0], pair[1]
    atk_from = _norm_addr(attacker.get("from"))
    if not atk_from:
        return pair
    victim_key = _tx_sort_key(victim)
    seen = {(t.get("hash") or "").lower() for t in pair}

    backrun = [
        t
        for t in filtered
        if (t.get("hash") or "").lower() not in seen
        and _tx_sort_key(t) > victim_key
        and _norm_addr(t.get("from")) == atk_from
    ]

    out = list(pair)
    for t in sorted(backrun, key=_tx_sort_key):
        if len(out) >= max_tx:
            break
        out.append(t)
    out.sort(key=_tx_sort_key)
    return out


def _try_displacement_pair_pack(
    filtered: List[dict],
    *,
    tip: Optional[int],
    resource_key: str,
    max_tx: int = LIVE_ROLE_BLANK_MAX_TX,
) -> Optional[List[dict]]:
    """Detect a 2-leg displacement pattern (higher-gas tx before lower-gas victim).

    Returns [attacker, victim] (plus any trailing profit/back-run legs, so the
    model can still tell L0 from L1 — see _extend_displacement_pair) when
    visible from gas ordering + resource_key touches alone, no ground-truth
    roles. Matches gold cap-0 packs on cases like w_entry372 (cross-block) and
    typical same-block L0 windows.
    """
    if not resource_key or len(filtered) < 2:
        return None

    rk_txs = [t for t in filtered if _tx_touches_resource_key(t, resource_key)]
    if len(rk_txs) < 2:
        return None

    tip_i = tip
    if tip_i is None:
        try:
            tip_i = max(int(t.get("blockNumber") or t.get("block_number") or 0) for t in rk_txs)
        except (TypeError, ValueError):
            return None

    tip_rk = [
        t
        for t in rk_txs
        if int(t.get("blockNumber") or t.get("block_number") or 0) == int(tip_i)
    ]
    if not tip_rk:
        return None

    victim = min(tip_rk, key=_gas_price)
    victim_gp = _gas_price(victim)
    victim_key = _tx_sort_key(victim)
    try:
        victim_bn = int(victim.get("blockNumber") or victim.get("block_number") or 0)
    except (TypeError, ValueError):
        victim_bn = 0

    prior = [t for t in rk_txs if _tx_sort_key(t) < victim_key]
    prior_other_blocks = [
        t
        for t in prior
        if int(t.get("blockNumber") or t.get("block_number") or 0) < victim_bn
    ]
    if prior_other_blocks:
        try:
            latest_prior_bn = max(
                int(t.get("blockNumber") or t.get("block_number") or 0)
                for t in prior_other_blocks
            )
        except (TypeError, ValueError):
            return None
        block_txs = sorted(
            (
                t
                for t in prior_other_blocks
                if int(t.get("blockNumber") or t.get("block_number") or 0) == latest_prior_bn
            ),
            key=_tx_sort_key,
        )
        for tx in block_txs:
            if _gas_price(tx) > victim_gp:
                return _extend_displacement_pair(
                    [tx, victim], filtered, resource_key=resource_key, max_tx=max_tx
                )
        return None

    same = sorted(tip_rk, key=_tx_sort_key)
    victim_h = (victim.get("hash") or "").lower()
    for i, tx in enumerate(same):
        if (tx.get("hash") or "").lower() != victim_h:
            continue
        for j in range(i - 1, -1, -1):
            if _gas_price(same[j]) > victim_gp:
                return _extend_displacement_pair(
                    [same[j], victim], filtered, resource_key=resource_key, max_tx=max_tx
                )
        break
    return None


def _trim_dense_resource_key_mandatory(
    mandatory: List[dict],
    *,
    max_tx: int,
    tip: Optional[int],
    rank_key,
) -> List[dict]:
    """When many txs share one resource_key, keep tip-block legs plus the
    chronologically first tx on each earlier block (preserves cross-block
    displacement pairs like attacker-on-prior-block + victim-on-tip)."""
    if len(mandatory) <= max_tx:
        return list(mandatory)

    by_block: Dict[int, List[dict]] = {}
    for tx in mandatory:
        try:
            bn = int(tx.get("blockNumber") or tx.get("block_number") or 0)
        except (TypeError, ValueError):
            bn = 0
        by_block.setdefault(bn, []).append(tx)

    picked: List[dict] = []
    seen: Set[str] = set()

    def _add(tx: dict) -> None:
        h = (tx.get("hash") or "").lower()
        if h and h not in seen:
            seen.add(h)
            picked.append(tx)

    tip_i = int(tip) if tip is not None else None
    if tip_i is not None and tip_i in by_block:
        for tx in sorted(by_block[tip_i], key=_tx_sort_key):
            _add(tx)

    for bn in sorted(by_block.keys()):
        if tip_i is not None and bn == tip_i:
            continue
        block_txs = sorted(by_block[bn], key=_tx_sort_key)
        if block_txs:
            _add(block_txs[0])

    picked.sort(key=_tx_sort_key)
    if len(picked) <= max_tx:
        return picked
    return sorted(picked, key=rank_key)[:max_tx]


def _trim_filtered_to_max_tx(
    filtered: List[dict],
    *,
    scores: List[int],
    tagged_txs: List[dict],
    max_tx: int,
    resource_key: str,
    interesting_fn,
    window: Optional[dict] = None,
) -> List[dict]:
    """Keep mandatory evidence legs (resource_key / interesting) then best scores."""
    if len(filtered) <= max_tx:
        return list(filtered)

    score_by_hash = {
        (t.get("hash") or "").lower(): scores[i]
        for i, t in enumerate(tagged_txs)
    }

    def _score(tx: dict) -> int:
        return score_by_hash.get((tx.get("hash") or "").lower(), 0)

    def _rank_key(tx: dict) -> Tuple[int, Tuple[int, int]]:
        return (-_score(tx), _tx_sort_key(tx))

    mandatory: List[dict] = []
    optional: List[dict] = []
    for tx in filtered:
        if resource_key and _tx_touches_resource_key(tx, resource_key):
            mandatory.append(tx)
        else:
            optional.append(tx)

    if len(mandatory) > max_tx:
        trimmed = _trim_dense_resource_key_mandatory(
            mandatory,
            max_tx=max_tx,
            tip=_tip_block(window or {"transactions": filtered}),
            rank_key=_rank_key,
        )
    else:
        slots = max_tx - len(mandatory)
        optional_ranked = sorted(
            optional,
            key=lambda t: (
                0 if interesting_fn(t) else 1,
                _rank_key(t),
            ),
        )
        trimmed = mandatory + optional_ranked[:slots]

    trimmed.sort(key=_tx_sort_key)
    return trimmed


def _pack_resource_key_mandatory_first(
    txs_in: List[dict],
    *,
    scores: List[int],
    tagged_txs: List[dict],
    max_tx: int,
    resource_key: str,
    interesting_fn,
    window: dict,
) -> Tuple[List[dict], str]:
    """When builder set resource_key: keep ALL rk-touch legs, score-fill the rest.

    Mandatory txs are included regardless of evidence score. Only non-rk
    txs compete on tip/selector/transfer score for remaining slots.
    """
    score_by_hash = {
        (t.get("hash") or "").lower(): scores[i]
        for i, t in enumerate(tagged_txs)
    }

    def _score(tx: dict) -> int:
        return score_by_hash.get((tx.get("hash") or "").lower(), 0)

    def _rank_key(tx: dict) -> Tuple[int, Tuple[int, int]]:
        return (-_score(tx), _tx_sort_key(tx))

    mandatory = [tx for tx in txs_in if _tx_touches_resource_key(tx, resource_key)]
    optional = [tx for tx in txs_in if not _tx_touches_resource_key(tx, resource_key)]
    path_note = (
        f"resource_key_mandatory_first: {len(mandatory)} rk legs + "
        f"score-fill to max_tx={max_tx}"
    )

    if len(mandatory) > max_tx:
        mandatory = _trim_dense_resource_key_mandatory(
            mandatory,
            max_tx=max_tx,
            tip=_tip_block(window),
            rank_key=_rank_key,
        )
        return mandatory, path_note + " (trimmed dense rk mandatory)"

    slots = max_tx - len(mandatory)
    if slots <= 0:
        return mandatory, path_note

    optional_ranked = sorted(
        optional,
        key=lambda t: (
            0 if interesting_fn(t) else 1,
            _rank_key(t),
        ),
    )
    return mandatory + optional_ranked[:slots], path_note


def _mark_prompt_evidence_roles(txs: List[dict]) -> List[dict]:
    """Tag every packed tx with internal ``evidence`` role for cap=0 filtering.

    ``format_prompt(..., max_normal_attack=0)`` drops all ``normal``/untagged
    txs. Displacement and resource-key pack paths return bare txs (role None),
    which previously produced ``--- WINDOW: 0 transactions ---`` and forced
    the model to hallucinate (mostly label 7 → escalation → benign).

    ``evidence`` is stripped from model-visible JSON by ``format_transaction``;
    it only survives until ``get_filtered_transactions`` runs inside
    ``format_prompt``.
    """
    out: List[dict] = []
    for tx in txs:
        if not isinstance(tx, dict):
            continue
        t = copy.deepcopy(tx)
        role = t.get("role")
        if role in (None, "normal"):
            t["role"] = EVIDENCE_INTERNAL_ROLE
        out.append(t)
    return out


def _finalize_prompt_window(window: dict, txs: List[dict]) -> dict:
    out = copy.deepcopy(window)
    out["transactions"] = _mark_prompt_evidence_roles(txs)
    out["_prompt_prepacked"] = True
    return out


def prepare_role_blank_prompt_window(
    window: dict,
    *,
    max_tx: int = LIVE_ROLE_BLANK_MAX_TX,
) -> dict:
    """Training-shaped pack for role-blank live classify (v2).

    Returns a new window dict whose ``transactions`` list is ready for
    ``format_prompt(..., max_normal_attack=0)``.

    Expects ``window`` txs already passed through
    ``prompt_parity.normalize_window_for_training_prompt`` when live_mode.
    """
    import live_ingest
    from window_filtering import get_filtered_transactions

    txs_in = [t for t in (window.get("transactions") or []) if isinstance(t, dict)]
    if not txs_in:
        return copy.deepcopy(window)

    resource_key = _resource_key(window)
    tagged, scores = _tag_evidence_transactions(
        window, resource_key=resource_key, interesting_fn=live_ingest.is_interesting_transaction
    )
    tagged_txs = [t for t in (tagged.get("transactions") or []) if isinstance(t, dict)]
    filtered = get_filtered_transactions(tagged, max_normal_attack=0, max_normal_benign=None)
    if not filtered:
        filtered = filter_live_role_blank_transactions_v1(window, max_tx=max_tx)
        return _finalize_prompt_window(window, filtered)

    tip = _tip_block(window)
    if resource_key:
        if DISPLACEMENT_PAIR_SHORTCUT and len(txs_in) > 2:
            displacement = _try_displacement_pair_pack(
                txs_in,
                tip=tip,
                resource_key=resource_key,
                max_tx=max_tx,
            )
            if displacement:
                return _finalize_prompt_window(window, displacement)
        packed, _note = _pack_resource_key_mandatory_first(
            txs_in,
            scores=scores,
            tagged_txs=tagged_txs,
            max_tx=max_tx,
            resource_key=resource_key,
            interesting_fn=live_ingest.is_interesting_transaction,
            window=window,
        )
        return _finalize_prompt_window(window, packed)

    if DISPLACEMENT_PAIR_SHORTCUT and len(txs_in) > 2:
        displacement = _try_displacement_pair_pack(
            txs_in,
            tip=tip,
            resource_key=resource_key,
            max_tx=max_tx,
        )
        if displacement:
            return _finalize_prompt_window(window, displacement)

    if len(filtered) > max_tx:
        filtered = _trim_filtered_to_max_tx(
            filtered,
            scores=scores,
            tagged_txs=tagged_txs,
            max_tx=max_tx,
            resource_key=resource_key,
            interesting_fn=live_ingest.is_interesting_transaction,
            window=window,
        )

    return _finalize_prompt_window(window, filtered)


def filter_live_role_blank_transactions_v1(
    window: dict,
    *,
    max_tx: int = LIVE_ROLE_BLANK_MAX_TX,
) -> List[dict]:
    """v1 evidence-anchored chronological cap (legacy / fallback)."""
    txs = [t for t in (window.get("transactions") or []) if isinstance(t, dict)]
    if not txs:
        return []
    if len(txs) <= max_tx:
        return list(txs)

    import live_ingest

    tip = _tip_block(window)
    anchors = _anchor_indices(txs, tip, live_ingest.is_interesting_transaction)
    lo = min(anchors)
    hi = max(anchors)
    lo, hi = _expand_span(lo, hi, len(txs), max_tx)
    return list(txs[lo : hi + 1])


def filter_live_role_blank_transactions(
    window: dict,
    *,
    max_tx: int = LIVE_ROLE_BLANK_MAX_TX,
) -> List[dict]:
    """Return ≤max_tx transactions for a role-blank live window (v2)."""
    prepared = prepare_role_blank_prompt_window(window, max_tx=max_tx)
    return list(prepared.get("transactions") or [])


def filter_summary(window: dict, *, max_tx: int = LIVE_ROLE_BLANK_MAX_TX) -> dict:
    """Debug helper: before/after hash lists for probe scripts."""
    txs = window.get("transactions") or []
    filt = filter_live_role_blank_transactions(window, max_tx=max_tx)
    resource_key = _resource_key(window)
    tip = _tip_block(window)
    import live_ingest

    scores = _effective_scores(
        [t for t in txs if isinstance(t, dict)],
        tip,
        live_ingest.is_interesting_transaction,
        resource_key,
    )
    return {
        "n_before": len(txs),
        "n_after": len(filt),
        "hashes_before": [
            (t.get("hash") or "")[:18] for t in txs if isinstance(t, dict)
        ],
        "hashes_after": [
            (t.get("hash") or "")[:18] for t in filt if isinstance(t, dict)
        ],
        "tip_block": tip,
        "resource_key": resource_key or None,
        "scores_before": scores if scores else None,
        "cap_mode": "v2_evidence_attack_cap0",
    }


if __name__ == "__main__":
    print("live_window_filter self-check: empty window ->", filter_live_role_blank_transactions({}))
