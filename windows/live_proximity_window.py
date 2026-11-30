"""
live_proximity_window.py
========================
Training-faithful live window construction + tip-first hot path (2026-08-26).

Hot path (live default) — post-selector / Pass-2-strong baseline:
  1. Tip = max block in lookback; lean bodies already in range.
  2. Stage-1 scan tip only -- if no interesting txs, skip (no GPU).
  3. Receipt-enrich tip survivors; discover evidence candidates.
  4. Pass-2 lookback enrich only if tip has NO strong-kind anchors
     (sandwich / NFT / liq / oracle). suppression_cluster alone does
     NOT short-circuit. Still require a tip-touching anchor.
  5. Prefer tip-touching anchors (discovery order), cap MAX_ANCHORS=6.
  6. Expand with ±3 neighbors; cap window txs (~15).

Cold path (escalation / agent_tool_loop): widen ±blocks + RAG -- not here.
"""

from __future__ import annotations
import sys as _sys, pathlib as _pl  # repository bootstrap: put paths.py and all section folders on sys.path
_sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / 'paths.py').exists())))
import paths as _paths; _paths.add_to_sys_path()

import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import chain_tool
import confidence_gate
import live_ingest

# Hot-path neighbor radius (training default was 6; agent can widen on escalate).
_THESIS = Path(__file__).resolve().parents[1]
_SAMPLER_DIR = _THESIS / "windows"
if str(_SAMPLER_DIR) not in sys.path:
    sys.path.insert(0, str(_SAMPLER_DIR))
import normal_tx_sampling_core as _ntx  # noqa: E402

N_BEFORE = 3
N_AFTER = 3
MAX_ANCHORS = 6
MAX_WINDOW_TX = 15
MAX_INTERESTING_TIP = 20
MAX_INTERESTING_LOOKBACK = 15

# Tip-first Pass-2 gate: only these kinds are "strong" enough to skip
# lookback enrichment. suppression_cluster alone is too trigger-happy.
STRONG_ANCHOR_KINDS = frozenset(
    {
        "insertion_erc20_sandwich",
        "nft_asset",
        "liquidation_outer",
        "oracle_selector",
    }
)

# (block, index, hash, kind)
AnchorRec = Tuple[int, int, str, str]


def _norm_hash(h: Any) -> Optional[str]:
    if not isinstance(h, str):
        return None
    s = h.strip().lower()
    return s if s.startswith("0x") and len(s) >= 10 else None


def _anchor_key(tx: dict) -> Optional[Tuple[int, int, str]]:
    h = _norm_hash(tx.get("hash"))
    if not h:
        return None
    try:
        bn = int(tx.get("blockNumber") if tx.get("blockNumber") is not None else -1)
        idx = int(
            tx.get("transactionIndex")
            if tx.get("transactionIndex") is not None
            else -1
        )
    except (TypeError, ValueError):
        return None
    if bn < 0 or idx < 0:
        return None
    return bn, idx, h


def discover_candidate_anchors(
    enriched: List[dict],
) -> Tuple[List[Tuple[int, int, str]], List[str], List[AnchorRec]]:
    """Return (anchor tuples capped later by caller, kinds, full uncapped recs).

    Discovery order is preserved. Same hash may appear once (first kind wins
    unless a later stronger kind replaces — we keep first-seen kind for
    tip-prefer baseline fidelity; multi-kind noted only via kinds list).
    """
    anchors: List[Tuple[int, int, str]] = []
    kinds: List[str] = []
    recs: List[AnchorRec] = []
    seen: Set[str] = set()

    def _add(tx: dict, kind: str) -> None:
        ak = _anchor_key(tx)
        if ak is None:
            return
        bn, idx, h = ak
        if h in seen:
            return
        seen.add(h)
        anchors.append((bn, idx, h))
        recs.append((bn, idx, h, kind))
        if kind not in kinds:
            kinds.append(kind)

    bag = {"transactions": enriched}

    # Exhaustive: anchor every leg of every valid Insertion triple (deduped).
    triples = confidence_gate.find_insertion_swap_triple(bag)
    if triples:
        if "insertion_erc20_sandwich" not in kinds:
            kinds.append("insertion_erc20_sandwich")
        for triple in triples:
            for tx in triple:
                _add(tx, "insertion_erc20_sandwich")
        # Flag: many sandwich legs can crowd tip-prefer MAX_ANCHORS=6.
        n_sandwich_legs = sum(
            1 for _bn, _idx, _h, k in recs if k == "insertion_erc20_sandwich"
        )
        if n_sandwich_legs > MAX_ANCHORS:
            print(
                f"[live_proximity] sandwich legs {n_sandwich_legs} > "
                f"MAX_ANCHORS={MAX_ANCHORS} from {len(triples)} triples "
                f"(existing tip-prefer truncate still applies)"
            )

    for tx in enriched:
        if confidence_gate._tx_has_nft_transfer(tx):
            _add(tx, "nft_asset")

    if confidence_gate.window_has_label7_eligible_outer_selector(bag):
        if "liquidation_outer" not in kinds:
            kinds.append("liquidation_outer")
        for tx in enriched:
            sel = confidence_gate._tx_outer_selector(tx)
            if sel and sel in confidence_gate.KNOWN_LIQUIDATION_CALL_SELECTORS:
                _add(tx, "liquidation_outer")

    for tx in enriched:
        sel = live_ingest.extract_selector(tx.get("input") or "")
        if sel == "c9807539":
            _add(tx, "oracle_selector")

    by_from: Dict[str, List[dict]] = {}
    for tx in enriched:
        f = (tx.get("from") or "").lower()
        if f:
            by_from.setdefault(f, []).append(tx)
    for f, group in by_from.items():
        if len(group) >= 2:
            if "suppression_cluster" not in kinds:
                kinds.append("suppression_cluster")
            for tx in group[:4]:
                _add(tx, "suppression_cluster")

    return anchors, kinds, recs


def _kinds_are_strong(kinds: List[str]) -> bool:
    """True if any strong evidence kind is present (not suppression-only)."""
    return any(k in STRONG_ANCHOR_KINDS for k in (kinds or []))


def _select_lookback_fallback_anchors(
    anchors: List[Tuple[int, int, str]],
    tip_bn: int,
    recs: Optional[List[AnchorRec]] = None,
    *,
    max_anchors: int = MAX_ANCHORS,
) -> Optional[List[Tuple[int, int, str]]]:
    """When tip has no anchors, use lookback evidence (L2 suppression, NFT)."""
    lb = [(bn, idx, h) for bn, idx, h in anchors if bn != tip_bn]
    if not lb:
        return None
    kind_by_h = {h: k for _bn, _idx, h, k in (recs or [])}
    priority = {
        "suppression_cluster": 0,
        "nft_asset": 1,
        "insertion_erc20_sandwich": 2,
        "liquidation_outer": 3,
        "oracle_selector": 4,
    }

    def sort_key(item: Tuple[int, int, str]) -> Tuple[int, int, int]:
        bn, idx, h = item
        return (priority.get(kind_by_h.get(h, ""), 9), -bn, idx)

    lb.sort(key=sort_key)
    return lb[:max_anchors]


def _select_tip_anchors(
    anchors: List[Tuple[int, int, str]],
    tip_bn: int,
    *,
    max_anchors: int = MAX_ANCHORS,
    recs: Optional[List[AnchorRec]] = None,
) -> Optional[List[Tuple[int, int, str]]]:
    """Keep tip-touching anchors in discovery order; truncate to max_anchors."""
    tip_touch = [(bn, idx, h) for bn, idx, h in anchors if bn == tip_bn]
    if not tip_touch:
        return None
    n_before = len(tip_touch)
    selected = tip_touch[:max_anchors]
    if n_before > max_anchors:
        kind_by_h = {}
        if recs:
            for bn, idx, h, kind in recs:
                kind_by_h[h] = kind
        dropped = [
            f"{bn}:{idx}:{h[:10]}:{kind_by_h.get(h, '?')}"
            for bn, idx, h in tip_touch[max_anchors:]
        ]
        print(
            f"[live_proximity] MAX_ANCHORS truncate {n_before}->{max_anchors} "
            f"dropped={dropped[:8]}"
            + ("..." if len(dropped) > 8 else "")
        )
    return selected


def explain_detector_misses(tx: Optional[dict], enriched: List[dict]) -> Dict[str, Any]:
    """Why a labeled hash was not added as an anchor (best-effort)."""
    out: Dict[str, Any] = {
        "in_enriched_bag": tx is not None,
        "checks": {},
    }
    if tx is None:
        out["primary"] = "not_in_enriched_bag"
        return out

    bag = {"transactions": enriched}
    h = _norm_hash(tx.get("hash"))
    triples = confidence_gate.find_insertion_swap_triple(bag)
    in_triple = False
    if triples and h:
        for triple in triples:
            for t in triple:
                if _norm_hash(t.get("hash")) == h:
                    in_triple = True
                    break
            if in_triple:
                break
    out["checks"]["find_insertion_swap_triple"] = {
        "triple_found": bool(triples),
        "n_triples": len(triples),
        "hash_in_triple": in_triple,
    }
    out["checks"]["_tx_has_nft_transfer"] = bool(
        confidence_gate._tx_has_nft_transfer(tx)
    )
    sel = confidence_gate._tx_outer_selector(tx)
    out["checks"]["liquidation_outer"] = {
        "outer_selector": sel,
        "known": bool(
            sel and sel in confidence_gate.KNOWN_LIQUIDATION_CALL_SELECTORS
        ),
        "window_eligible": bool(
            confidence_gate.window_has_label7_eligible_outer_selector(bag)
        ),
    }
    isel = live_ingest.extract_selector(tx.get("input") or "")
    out["checks"]["oracle_selector"] = {
        "selector": isel,
        "is_c9807539": isel == "c9807539",
    }
    frm = (tx.get("from") or "").lower()
    same_from = 0
    if frm:
        for t in enriched:
            if (t.get("from") or "").lower() == frm:
                same_from += 1
    out["checks"]["suppression_cluster"] = {
        "from": frm[:12] if frm else None,
        "same_from_enriched_count": same_from,
        "would_qualify": same_from >= 2,
        "note": "only first 4 per from are added",
    }
    if in_triple:
        out["primary"] = "should_have_been_sandwich_leg"
    elif out["checks"]["_tx_has_nft_transfer"]:
        out["primary"] = "should_have_been_nft_asset"
    elif out["checks"]["liquidation_outer"]["known"]:
        out["primary"] = "should_have_been_liquidation_outer"
    elif out["checks"]["oracle_selector"]["is_c9807539"]:
        out["primary"] = "should_have_been_oracle_selector"
    elif out["checks"]["suppression_cluster"]["would_qualify"]:
        out["primary"] = "should_have_been_suppression_but_maybe_truncated"
    else:
        out["primary"] = "no_detector_matched"
    return out


def _blocks_index(
    block_range_results: List[Dict],
) -> Dict[int, Dict[str, Any]]:
    """Map block_number -> {transactions: lean txs with index}."""
    out: Dict[int, Dict[str, Any]] = {}
    for block in block_range_results:
        bn = block.get("block_number")
        if bn is None:
            continue
        try:
            bn_i = int(bn)
        except (TypeError, ValueError):
            continue
        txs = []
        for tx in block.get("transactions") or []:
            if not isinstance(tx, dict):
                continue
            t = dict(tx)
            t.setdefault("blockNumber", bn_i)
            txs.append(t)
        out[bn_i] = {"transactions": txs}
    return out


def _lean_index(block_map: Dict[int, Dict[str, Any]]) -> Dict[str, dict]:
    """hash -> lean body from current block_map."""
    out: Dict[str, dict] = {}
    for block in block_map.values():
        for tx in block.get("transactions") or []:
            if not isinstance(tx, dict):
                continue
            h = _norm_hash(tx.get("hash"))
            if h:
                out[h] = tx
    return out


def _tip_block_number(block_range_results: List[Dict]) -> Optional[int]:
    tips: List[int] = []
    for block in block_range_results:
        bn = block.get("block_number")
        if bn is None:
            continue
        try:
            tips.append(int(bn))
        except (TypeError, ValueError):
            continue
    return max(tips) if tips else None


def expand_proximity(
    anchors: List[Tuple[int, int, str]],
    block_map: Dict[int, Dict[str, Any]],
    rpc_url: Optional[str],
    *,
    already_enriched: Optional[Dict[str, dict]] = None,
    n_before: int = N_BEFORE,
    n_after: int = N_AFTER,
    max_window_tx: int = MAX_WINDOW_TX,
) -> Tuple[List[dict], Dict[str, Any]]:
    """±n neighbors around each anchor, then receipt-enrich.

    Returns (txs, expand_diag).
    """
    expand_diag: Dict[str, Any] = {
        "n_anchors": len(anchors),
        "n_neighbors_collected": 0,
        "n_hashes_before_cap": 0,
        "n_hashes_after_cap": 0,
        "capped_by_max_window_tx": False,
        "hashes_dropped_by_cap": [],
        "neighbor_hashes": [],
    }
    if not anchors:
        return [], expand_diag

    def get_block(bn: int) -> Dict[str, Any]:
        if bn in block_map:
            return block_map[bn]
        fetched = chain_tool.fetch_block_range(bn, bn, rpc_url=rpc_url, full_transactions=False)
        if not fetched:
            return {"transactions": []}
        b = fetched[0]
        txs = []
        for tx in b.get("transactions") or []:
            t = dict(tx)
            t.setdefault("blockNumber", int(b["block_number"]))
            txs.append(t)
        block_map[bn] = {"transactions": txs}
        return block_map[bn]

    ex_hashes: Set[str] = {h for _, _, h in anchors}
    ex_addrs: Set[str] = set()
    neighbor_hashes: List[str] = []
    seen_n: Set[str] = set()

    for bn, idx, _h in anchors:
        picked, _ = _ntx.sample_around_anchor(
            bn, idx, n_before, n_after, ex_hashes, ex_addrs, get_block
        )
        for t in picked:
            nh = _norm_hash(t.get("hash"))
            if nh and nh not in seen_n and nh not in ex_hashes:
                seen_n.add(nh)
                neighbor_hashes.append(nh)

    all_hashes = [h for _, _, h in anchors] + neighbor_hashes
    expand_diag["n_neighbors_collected"] = len(neighbor_hashes)
    expand_diag["neighbor_hashes"] = list(neighbor_hashes)
    expand_diag["n_hashes_before_cap"] = len(all_hashes)
    if len(all_hashes) > max_window_tx:
        expand_diag["capped_by_max_window_tx"] = True
        expand_diag["hashes_dropped_by_cap"] = all_hashes[max_window_tx:]
        all_hashes = all_hashes[:max_window_tx]
    expand_diag["n_hashes_after_cap"] = len(all_hashes)

    prior = already_enriched or {}
    lean_by_h = _lean_index(block_map)
    bodies: List[dict] = []
    for h in all_hashes:
        if h in prior and isinstance(prior[h], dict):
            bodies.append(prior[h])
            continue
        if h in lean_by_h:
            bodies.append(lean_by_h[h])
        else:
            bodies.append({"hash": h})

    enriched = chain_tool.enrich_transactions_from_bodies(bodies, rpc_url=rpc_url)
    txs = [t for t in enriched if t is not None]

    def sort_key(tx: dict):
        return confidence_gate._tx_block_index_key(tx)

    txs.sort(key=sort_key)
    return txs, expand_diag


def _rec_dicts(recs: List[AnchorRec]) -> List[dict]:
    return [
        {"block": bn, "index": idx, "hash": h, "kind": kind}
        for bn, idx, h, kind in recs
    ]


def _selection_cut_report(
    all_recs: List[AnchorRec],
    selected: List[Tuple[int, int, str]],
    tip_bn: Optional[int],
    tip_first: bool,
) -> List[dict]:
    sel_h = {h for _, _, h in selected}
    rows = []
    tip_touch_order = [
        r for r in all_recs if tip_bn is not None and r[0] == tip_bn
    ]
    tip_touch_rank = {r[2]: i for i, r in enumerate(tip_touch_order)}
    for bn, idx, h, kind in all_recs:
        if h in sel_h:
            rows.append(
                {
                    "block": bn,
                    "index": idx,
                    "hash": h,
                    "kind": kind,
                    "status": "selected",
                    "cut_reason": None,
                    "tip_touch": tip_bn is not None and bn == tip_bn,
                    "tip_touch_rank": tip_touch_rank.get(h),
                }
            )
            continue
        tip_touch = tip_bn is not None and bn == tip_bn
        if tip_first and not tip_touch:
            reason = "not_tip_touching"
        elif tip_touch and tip_touch_rank.get(h, 999) >= MAX_ANCHORS:
            reason = "max_anchors_truncate"
        else:
            reason = "not_selected_other"
        rows.append(
            {
                "block": bn,
                "index": idx,
                "hash": h,
                "kind": kind,
                "status": "cut",
                "cut_reason": reason,
                "tip_touch": tip_touch,
                "tip_touch_rank": tip_touch_rank.get(h),
            }
        )
    return rows


def build_training_like_live_window(
    block_range_results: List[Dict],
    rpc_url: Optional[str] = None,
    max_interesting: int = 30,
    *,
    tip_first: bool = True,
) -> Optional[Dict]:
    """Tip-first candidate discovery → ±3 proximity → classify-ready window."""
    t_build0 = time.monotonic()
    tip_bn = _tip_block_number(block_range_results)

    interesting_tip: List[dict] = []
    interesting_lookback: List[dict] = []
    for block in block_range_results:
        bn = block.get("block_number")
        try:
            bn_i = int(bn) if bn is not None else None
        except (TypeError, ValueError):
            bn_i = None
        for tx in block.get("transactions") or []:
            if not live_ingest.is_interesting_transaction(tx):
                continue
            t = dict(tx)
            if bn_i is not None and t.get("blockNumber") is None:
                t["blockNumber"] = bn_i
            if tip_bn is not None and bn_i == tip_bn:
                interesting_tip.append(t)
            else:
                interesting_lookback.append(t)

    if tip_first and not interesting_tip:
        return None
    if not tip_first and not (interesting_tip or interesting_lookback):
        return None

    interesting_tip = interesting_tip[: min(MAX_INTERESTING_TIP, max_interesting)]
    interesting_lookback = interesting_lookback[:MAX_INTERESTING_LOOKBACK]

    t_enrich0 = time.monotonic()
    lookback_pass = False
    lookback_forced_weak_tip = False
    pass1_kinds: List[str] = []
    all_recs: List[AnchorRec] = []
    kinds: List[str] = []

    if tip_first:
        # --- Pass 1: tip survivors only ---
        enriched_tip = [
            t
            for t in chain_tool.enrich_transactions_from_bodies(
                interesting_tip, rpc_url=rpc_url
            )
            if t is not None
        ]
        if not enriched_tip:
            return None
        anchors, kinds, all_recs = discover_candidate_anchors(enriched_tip)
        if tip_bn is not None:
            selected = _select_tip_anchors(anchors, tip_bn, recs=all_recs)
        else:
            selected = anchors[:MAX_ANCHORS] or None
        enriched = enriched_tip
        pass1_kinds = list(kinds)
        pass1_strong = _kinds_are_strong(pass1_kinds)

        # --- Pass 2: lookback if tip has no strong kinds (or no tip anchors) ---
        need_lookback = interesting_lookback and (
            selected is None or not pass1_strong
        )
        if need_lookback:
            if selected is not None and not pass1_strong:
                lookback_forced_weak_tip = True
                print(
                    f"[live_proximity] Pass-2 despite weak tip anchors "
                    f"kinds={pass1_kinds} tip={tip_bn} "
                    f"(suppression/noise must not block lookback enrich)"
                )
            lookback_pass = True
            enriched_lb = [
                t
                for t in chain_tool.enrich_transactions_from_bodies(
                    interesting_lookback, rpc_url=rpc_url
                )
                if t is not None
            ]
            enriched = enriched_tip + enriched_lb
            anchors, kinds, all_recs = discover_candidate_anchors(enriched)
            selected = (
                _select_tip_anchors(anchors, tip_bn, recs=all_recs)
                if tip_bn is not None
                else (anchors[:MAX_ANCHORS] or None)
            )

        if selected is None:
            selected = _select_lookback_fallback_anchors(
                anchors, tip_bn, recs=all_recs
            )
            if selected is not None:
                print(
                    f"[live_proximity] lookback-only anchors tip={tip_bn} "
                    f"n={len(selected)} (suppression/NFT/L2 path)"
                )
        if selected is None:
            if lookback_pass:
                print(
                    f"[live_proximity] candidates after lookback enrich but "
                    f"none on tip block={tip_bn} -- skip classify (tip_first)"
                )
            else:
                print(
                    "[live_proximity] no evidence-backed tip candidates "
                    "(no ERC20 sandwich / NFT / liq / oracle / suppression) -- skip"
                )
            return None
    else:
        interesting_raw = (interesting_tip + interesting_lookback)[:max_interesting]
        enriched = [
            t
            for t in chain_tool.enrich_transactions_from_bodies(
                interesting_raw, rpc_url=rpc_url
            )
            if t is not None
        ]
        if not enriched:
            return None
        anchors, kinds, all_recs = discover_candidate_anchors(enriched)
        selected = anchors[:MAX_ANCHORS] or None
        if not selected:
            print(
                "[live_proximity] no evidence-backed candidates -- skip classify"
            )
            return None

    t_enrich1 = time.monotonic()

    block_map = _blocks_index(block_range_results)
    fixed_anchors: List[Tuple[int, int, str]] = []
    by_hash = {_norm_hash(t.get("hash")): t for t in enriched}
    for bn, idx, h in selected:
        tx = by_hash.get(h)
        if tx is not None:
            ak = _anchor_key(tx)
            if ak is not None:
                fixed_anchors.append(ak)
                continue
        fixed_anchors.append((bn, idx, h))

    cut_report = _selection_cut_report(
        all_recs, fixed_anchors, tip_bn, tip_first=tip_first
    )

    t_prox0 = time.monotonic()
    txs, expand_diag = expand_proximity(
        fixed_anchors,
        block_map,
        rpc_url,
        already_enriched=by_hash,
        n_before=N_BEFORE,
        n_after=N_AFTER,
        max_window_tx=MAX_WINDOW_TX,
    )
    t_prox1 = time.monotonic()
    if not txs:
        return None

    t_build1 = time.monotonic()
    timing = {
        "rpc_enrich_interesting_s": round(t_enrich1 - t_enrich0, 4),
        "rpc_proximity_expand_s": round(t_prox1 - t_prox0, 4),
        "rpc_build_total_s": round(t_build1 - t_build0, 4),
        "n_interesting_tip": len(interesting_tip),
        "n_interesting_lookback": len(interesting_lookback),
        "n_interesting_enriched": len(enriched),
        "lookback_enrich_pass": lookback_pass,
        "lookback_forced_weak_tip": lookback_forced_weak_tip,
        "pass1_kinds": pass1_kinds,
        "pass1_strong": _kinds_are_strong(pass1_kinds) if pass1_kinds else None,
    }

    return {
        "transactions": txs,
        "_live_construction": {
            "mode": "hot_path_tip_first_n3_v1" if tip_first else "candidate_proximity_v1",
            "tip_first": bool(tip_first),
            "tip_block": tip_bn,
            "n_before": N_BEFORE,
            "n_after": N_AFTER,
            "max_window_tx": MAX_WINDOW_TX,
            "max_anchors": MAX_ANCHORS,
            "candidate_kinds": kinds,
            "pass1_kinds": pass1_kinds,
            "lookback_enrich_pass": lookback_pass,
            "lookback_forced_weak_tip": lookback_forced_weak_tip,
            "n_anchors": len(fixed_anchors),
            "n_tx": len(txs),
            "sampler": "normal_tx_sampling_core.sample_around_anchor",
            "enrich": "receipt_only_tip_then_conditional_lookback",
            "cold_path": "agent_tool_loop_widen_and_rag",
            "timing": timing,
            "diag": {
                "discovered_anchors": _rec_dicts(all_recs),
                "selected_anchors": [
                    {"block": bn, "index": idx, "hash": h}
                    for bn, idx, h in fixed_anchors
                ],
                "selection_report": cut_report,
                "expand": expand_diag,
                "enriched_hashes": sorted(
                    h for h in (_norm_hash(t.get("hash")) for t in enriched) if h
                ),
            },
        },
    }
