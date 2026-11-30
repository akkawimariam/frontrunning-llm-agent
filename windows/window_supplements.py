"""
window_supplements.py
=====================
Label-family window supplements for hybrid builder (L0/L2/L3/L4/L5/benign).

Each builder emits additional cap-15 windows without replacing proximity
or token_centric v3 paths.
"""

from __future__ import annotations
import sys as _sys, pathlib as _pl  # repository bootstrap: put paths.py and all section folders on sys.path
_sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / 'paths.py').exists())))
import paths as _paths; _paths.add_to_sys_path()

from collections import defaultdict
from typing import Any, Dict, List, Optional, Set, Tuple

import chain_tool
import confidence_gate
import live_ingest
import nft_calldata_decode as ncd
import token_centric_window as tcw

MAX_WINDOW_TX = 15
ORACLE_MAX_WINDOW_TX = 25
MIN_WINDOW_TX = 2
MAX_NFT_WINDOWS = 24
MAX_NFT_PAIR_PER_BLOCK = 48
MAX_NFT_CROSS_BLOCK_PAIRS = 96
NFT_LOOKBACK_BLOCKS = 3
MAX_SUPPRESSION_WINDOWS = 12
MAX_OVERBID_WINDOWS = 8
MAX_L0_CROSS = 16

# Nouns / Lil Nouns auction (L5)
NOUNS_PROXY = "0x830bd73e4184cef73443c15111a1df14e495c706"
LIL_NOUNS_PROXY = "0x9c8ff314c9b7b6e6e9a5e5a5f5e5e5e5e5e5e5e5"  # unused; bids matched by selector
OVERBID_SELECTOR = "659dd2b4"
ORACLE_SELECTOR = "c9807539"

L2_SELECTORS = frozenset(
    {
        "93e84cd9",
        "b1e29c40",
        "3022510e",
        "27055835",
        "a4e62fc3",
        "b1e29c40",
    }
)

# NFT marketplace outers (lean scan when log index sparse)
NFT_SELECTORS = frozenset(
    {
        "ab834bab",
        "efef39a1",
        "a8174404",
        "b88d4fdd",
        "fb0f3ced",
    }
)

NFT_MARKETPLACES_ADDR = frozenset(
    {
        "0x7be8076f4ea4a4ad08075c2508e481d6c946d12b",
        "0x7f268357a8c2552623316e2562d90e642bb538e5",
        "0x00000000006c3852cbef3e08e8df289169ede581",
        "0x00000000000006c7676171937c444f6bde3d6282",
        "0x0000000000000ad24e80fd803c6ac37206a45f15",
        "0x00000000000001ad428e4906ae43d8f9852d0dd6",
        "0x00000000000000adc04c56bf30ac9d3c0aaf14dc",
        "0x59728544b08ab483533076417fbbb2fd0b17ce3a",
        "0x74312363e45dcaba76c59ec49a7aa8a65a67eed3",
    }
)


def _norm_hash(h: Any) -> Optional[str]:
    if not isinstance(h, str):
        return None
    s = h.strip().lower()
    return s if s.startswith("0x") and len(s) >= 10 else None


def _lean_index(block_range_results: List[Dict]) -> Dict[str, dict]:
    return tcw._lean_index(block_range_results)


def _tip_bn(block_range_results: List[Dict]) -> Optional[int]:
    return tcw._tip_bn(block_range_results)


def _tx_sort_key(tx: dict) -> Tuple[int, int]:
    try:
        bn = int(tx.get("blockNumber"))
    except (TypeError, ValueError):
        bn = -1
    try:
        idx = int(tx.get("transactionIndex"))
    except (TypeError, ValueError):
        idx = -1
    return (bn, idx)


def _ordered_hashes(lean_by_h: Dict[str, dict], touch_hashes: List[str]) -> List[str]:
    ordered: List[Tuple[Tuple[int, int], str]] = []
    seen: Set[str] = set()
    for h in touch_hashes:
        if h in seen or h not in lean_by_h:
            continue
        seen.add(h)
        ordered.append((_tx_sort_key(lean_by_h[h]), h))
    ordered.sort(key=lambda x: x[0])
    return [h for _, h in ordered]


def pack_anchor_union(
    lean_by_h: Dict[str, dict],
    anchor_hashes: List[str],
    tip: int,
    *,
    max_tx: int = MAX_WINDOW_TX,
    tip_first: bool = True,
) -> List[str]:
    """Non-contiguous pack: anchors + nearest lean neighbors."""
    all_ordered = _ordered_hashes(lean_by_h, list(lean_by_h.keys()))
    pos = {h: i for i, h in enumerate(all_ordered)}
    anchors = [h for h in anchor_hashes if h in pos]
    if not anchors:
        return []
    selected: Set[str] = set(anchors)
    if len(selected) > max_tx:
        tip_a = [
            h
            for h in anchors
            if int(lean_by_h[h].get("blockNumber") or -1) == tip
        ]
        lb_a = [h for h in anchors if h not in tip_a]
        # Preserve cross-block legs when truncating (L3/L4 role pairs)
        keep: List[str] = []
        for group in (tip_a, lb_a):
            if not group:
                continue
            ordered_g = _ordered_hashes(lean_by_h, group)
            if len(ordered_g) >= 2:
                keep.extend([ordered_g[0], ordered_g[-1]])
            else:
                keep.extend(ordered_g)
        seen: Set[str] = set()
        deduped: List[str] = []
        for h in keep:
            if h not in seen:
                seen.add(h)
                deduped.append(h)
        selected = set(deduped[:max_tx])
    else:

        def mindist(i: int) -> int:
            return min(abs(i - pos[a]) for a in anchors)

        for i in sorted(range(len(all_ordered)), key=mindist):
            h = all_ordered[i]
            if h in selected:
                continue
            selected.add(h)
            if len(selected) >= max_tx:
                break
    packed = [h for h in all_ordered if h in selected]
    if tip_first and not any(
        int(lean_by_h[h].get("blockNumber") or -1) == tip for h in packed
    ):
        return []
    return packed


def _enrich_lean_hashes(
    lean_by_h: Dict[str, dict],
    hashes: List[str],
    *,
    rpc_url: Optional[str],
) -> Dict[str, dict]:
    """One receipt batch for all unique hashes (avoids per-window enrich loops)."""
    unique = list(dict.fromkeys(h for h in hashes if h in lean_by_h))
    if not unique:
        return {}
    bodies = [lean_by_h[h] for h in unique]
    enriched = chain_tool.enrich_transactions_from_bodies(bodies, rpc_url=rpc_url)
    out: Dict[str, dict] = {}
    for t in enriched:
        if t is None:
            continue
        hh = _norm_hash(t.get("hash"))
        if hh:
            out[hh] = t
    return out


def _window_from_enriched(
    packed: List[str],
    enriched_by_h: Dict[str, dict],
    *,
    mode: str,
    family: str,
    tip: int,
    extra: Optional[dict] = None,
) -> Optional[Dict]:
    if len(packed) < MIN_WINDOW_TX:
        return None
    bag = [enriched_by_h[h] for h in packed if h in enriched_by_h]
    bag.sort(key=confidence_gate._tx_block_index_key)
    if len(bag) < MIN_WINDOW_TX:
        return None
    meta = {
        "mode": mode,
        "family": family,
        "tip_block": tip,
        "n_packed": len(packed),
        "n_tx": len(bag),
        "max_window_tx": MAX_WINDOW_TX,
    }
    if extra:
        meta.update(extra)
    return {"transactions": bag, "_live_construction": meta}


def _enrich_pack_to_window(
    lean_by_h: Dict[str, dict],
    packed: List[str],
    *,
    rpc_url: Optional[str],
    mode: str,
    family: str,
    tip: int,
    extra: Optional[dict] = None,
) -> Optional[Dict]:
    if len(packed) < MIN_WINDOW_TX:
        return None
    enriched_by_h = _enrich_lean_hashes(lean_by_h, packed, rpc_url=rpc_url)
    return _window_from_enriched(
        packed,
        enriched_by_h,
        mode=mode,
        family=family,
        tip=tip,
        extra=extra,
    )


def _nft_selector_hashes(lean_by_h: Dict[str, dict]) -> List[str]:
    out: List[str] = []
    for h, tx in lean_by_h.items():
        sel = live_ingest.extract_selector(tx.get("input") or "")
        if sel and sel in NFT_SELECTORS:
            out.append(h)
    return out


def _pair_key(a: str, b: str) -> Tuple[str, str]:
    return tuple(sorted([a, b]))  # type: ignore[return-value]


def _collect_pair_candidates(
    ordered: List[str],
    *,
    max_pairs: int,
) -> List[Tuple[str, str]]:
    """Ordered hashes -> anchor-only pair candidates (L3/L4 co-pack)."""
    n = len(ordered)
    if n < 2:
        return []
    pairs: List[Tuple[str, str]] = []
    seen: Set[Tuple[str, str]] = set()

    def add(a: str, b: str) -> None:
        if len(pairs) >= max_pairs:
            return
        key = _pair_key(a, b)
        if key in seen:
            return
        seen.add(key)
        pairs.append((a, b))

    add(ordered[0], ordered[-1])
    if n <= 14:
        for i in range(n):
            for j in range(i + 1, n):
                add(ordered[i], ordered[j])
                if len(pairs) >= max_pairs:
                    return pairs
        return pairs

    for i in range(n):
        for j in range(i + 1, min(i + 11, n)):
            add(ordered[i], ordered[j])
    for i in range(n):
        add(ordered[i], ordered[-1])
    stride = max(1, n // 8)
    for i in range(0, n, stride):
        add(ordered[i], ordered[min(i + n // 3, n - 1)])
        add(ordered[i], ordered[min(i + (2 * n) // 3, n - 1)])
    return pairs[:max_pairs]


def _collect_lb_tip_cross_pairs(
    lb_nft: List[str],
    tip_nft: List[str],
    *,
    max_pairs: int,
) -> List[Tuple[str, str]]:
    """Lookback-block NFT txs paired with tip-block NFT txs (L3/L4 cross-block)."""
    if not lb_nft or not tip_nft:
        return []
    pairs: List[Tuple[str, str]] = []
    seen: Set[Tuple[str, str]] = set()
    cross_budget = max_pairs
    if len(lb_nft) * len(tip_nft) <= 256:
        cross_budget = len(lb_nft) * len(tip_nft)

    def add(a: str, b: str) -> None:
        if len(pairs) >= cross_budget:
            return
        key = _pair_key(a, b)
        if key in seen:
            return
        seen.add(key)
        pairs.append((a, b))

    if len(lb_nft) * len(tip_nft) <= cross_budget:
        for a in lb_nft:
            for b in tip_nft:
                add(a, b)
        return pairs

    anchors = {
        lb_nft[0],
        lb_nft[-1],
        lb_nft[len(lb_nft) // 2],
        tip_nft[0],
        tip_nft[-1],
        tip_nft[len(tip_nft) // 2],
    }
    for a in lb_nft:
        add(a, tip_nft[0])
        add(a, tip_nft[-1])
    for b in tip_nft:
        add(lb_nft[0], b)
        add(lb_nft[-1], b)
    for a in anchors & set(lb_nft):
        for b in anchors & set(tip_nft):
            add(a, b)
    lb_step = max(1, len(lb_nft) // 8)
    tip_step = max(1, len(tip_nft) // 8)
    for i in range(0, len(lb_nft), lb_step):
        for j in range(0, len(tip_nft), tip_step):
            add(lb_nft[i], tip_nft[j])
    return pairs[:cross_budget]


def pack_anchors_only(
    lean_by_h: Dict[str, dict],
    anchor_hashes: List[str],
    *,
    max_tx: int = MAX_WINDOW_TX,
) -> List[str]:
    """Minimal window: anchors only (no neighbor fill)."""
    ordered = _ordered_hashes(
        lean_by_h, [h for h in anchor_hashes if h in lean_by_h]
    )
    return ordered[:max_tx]


def _emit_anchor_pair_windows(
    lean_by_h: Dict[str, dict],
    pairs: List[Tuple[str, str]],
    *,
    rpc_url: Optional[str],
    tip: int,
    mode: str,
    family: str,
    extra: Optional[dict] = None,
) -> List[Dict]:
    specs: List[Tuple[Tuple[str, str], List[str]]] = []
    seen: Set[Tuple[str, str]] = set()
    for a, b in pairs:
        key = _pair_key(a, b)
        if key in seen:
            continue
        seen.add(key)
        packed = pack_anchors_only(lean_by_h, [a, b])
        if len(packed) >= MIN_WINDOW_TX:
            specs.append((key, packed))

    if not specs:
        return []

    all_hashes = [h for _key, packed in specs for h in packed]
    enriched_by_h = _enrich_lean_hashes(lean_by_h, all_hashes, rpc_url=rpc_url)

    windows: List[Dict] = []
    for _key, packed in specs:
        w = _window_from_enriched(
            packed,
            enriched_by_h,
            mode=mode,
            family=family,
            tip=tip,
            extra=extra,
        )
        if w:
            windows.append(w)
    return windows


def _group_logs_by_contract(
    logs: List[Dict[str, Any]],
) -> Dict[str, List[str]]:
    groups: Dict[str, List[str]] = defaultdict(list)
    seen: Dict[str, Set[str]] = defaultdict(set)
    for lg in logs or []:
        addr = (lg.get("address") or "").lower()
        h = _norm_hash(lg.get("tx_hash"))
        if not addr or not h or h in seen[addr]:
            continue
        seen[addr].add(h)
        groups[addr].append(h)
    return dict(groups)


def build_nft_centric_windows(
    block_range_results: List[Dict],
    rpc_url: Optional[str] = None,
    *,
    tip_first: bool = True,
) -> List[Dict]:
    """L3/L4: ERC-721 log index grouped by NFT contract."""
    tip = _tip_bn(block_range_results)
    if tip is None:
        return []
    start = min(
        int(b["block_number"])
        for b in block_range_results
        if b.get("block_number") is not None
    )
    lean_by_h = _lean_index(block_range_results)
    logs = chain_tool.get_nft_transfer_logs(start, tip, rpc_url=rpc_url)
    groups = _group_logs_by_contract(logs)

    # Also seed from NFT selectors on lean bodies (mint txs without 721 log yet)
    for h, tx in lean_by_h.items():
        sel = live_ingest.extract_selector(tx.get("input") or "")
        if sel and sel in NFT_SELECTORS:
            to_addr = (tx.get("to") or "").lower()
            if to_addr:
                groups.setdefault(to_addr, [])
                if h not in groups[to_addr]:
                    groups[to_addr].append(h)

    if not groups:
        return []

    candidates: List[Tuple[int, str, List[str]]] = []
    for contract, touches in groups.items():
        touches = [h for h in touches if h in lean_by_h]
        if len(touches) < MIN_WINDOW_TX:
            continue
        tip_anchors = [
            h
            for h in touches
            if int(lean_by_h[h].get("blockNumber") or -1) == tip
        ]
        lb_h = [h for h in touches if h not in tip_anchors]
        if tip_first and not tip_anchors and not lb_h:
            continue
        candidates.append((len(touches), contract, touches))

    candidates.sort(key=lambda x: (x[0], x[1]))
    candidates = candidates[:MAX_NFT_WINDOWS]

    windows: List[Dict] = []
    for n_touch, contract, touches in candidates:
        tip_anchors = [
            h
            for h in touches
            if int(lean_by_h[h].get("blockNumber") or -1) == tip
        ]
        lb_h = [h for h in touches if h not in tip_anchors]
        packed = tcw.pack_token_group(
            lean_by_h,
            touches,
            tip_anchors or touches[:2],
            max_tx=MAX_WINDOW_TX,
        )
        w = _enrich_pack_to_window(
            lean_by_h,
            packed,
            rpc_url=rpc_url,
            mode="nft_group_v1",
            family="nft_centric",
            tip=tip,
            extra={"nft_contract": contract, "n_log_touch_hashes": n_touch},
        )
        if w:
            windows.append(w)

        if tip_anchors and lb_h:
            anchors = tip_anchors[:3] + lb_h[:3]
            union = pack_anchor_union(
                lean_by_h, anchors, tip, tip_first=False
            )
            w2 = _enrich_pack_to_window(
                lean_by_h,
                union,
                rpc_url=rpc_url,
                mode="nft_anchor_union_v1",
                family="nft_centric",
                tip=tip,
                extra={"nft_contract": contract},
            )
            if w2:
                windows.append(w2)

        # Co-pack all contract touchers when they fit (L3/L4 same-window roles)
        if MIN_WINDOW_TX <= len(touches) <= MAX_WINDOW_TX:
            w3 = _enrich_pack_to_window(
                lean_by_h,
                _ordered_hashes(lean_by_h, touches),
                rpc_url=rpc_url,
                mode="nft_full_group_v1",
                family="nft_centric",
                tip=tip,
                extra={"nft_contract": contract},
            )
            if w3:
                windows.append(w3)
        elif len(touches) > MAX_WINDOW_TX:
            union_all = pack_anchor_union(
                lean_by_h, touches[:8], tip, tip_first=False
            )
            w4 = _enrich_pack_to_window(
                lean_by_h,
                union_all,
                rpc_url=rpc_url,
                mode="nft_wide_union_v1",
                family="nft_centric",
                tip=tip,
                extra={"nft_contract": contract},
            )
            if w4:
                windows.append(w4)

        # Anchor-only pairs within contract group (L3/L4 same-window roles)
        ordered_touch = _ordered_hashes(lean_by_h, touches)
        pair_candidates = _collect_pair_candidates(
            ordered_touch, max_pairs=MAX_NFT_PAIR_PER_BLOCK
        )
        if tip_anchors and lb_h:
            cross: List[Tuple[str, str]] = []
            for a in tip_anchors[:6]:
                for b in lb_h[:6]:
                    cross.append((a, b))
            pair_candidates = cross + pair_candidates
        windows.extend(
            _emit_anchor_pair_windows(
                lean_by_h,
                pair_candidates[:MAX_NFT_PAIR_PER_BLOCK],
                rpc_url=rpc_url,
                tip=tip,
                mode="nft_contract_pair_v1",
                family="nft_centric",
                extra={"nft_contract": contract},
            )
        )

    return windows[: MAX_NFT_WINDOWS * 4]


def build_suppression_windows(
    block_range_results: List[Dict],
    rpc_url: Optional[str] = None,
    *,
    tip_first: bool = True,
) -> List[Dict]:
    """L2: same-sender multi-tx clusters from full lean range (not selector-only)."""
    tip = _tip_bn(block_range_results)
    if tip is None:
        return []
    lean_by_h = _lean_index(block_range_results)
    by_from: Dict[str, List[str]] = defaultdict(list)
    for h, tx in lean_by_h.items():
        f = (tx.get("from") or "").lower()
        if f:
            by_from[f].append(h)

    clusters = [(f, hs) for f, hs in by_from.items() if len(hs) >= 2]
    clusters.sort(key=lambda x: len(x[1]))

    windows: List[Dict] = []
    for sender, touch_hashes in clusters[:MAX_SUPPRESSION_WINDOWS]:
        tip_anchors = [
            h
            for h in touch_hashes
            if int(lean_by_h[h].get("blockNumber") or -1) == tip
        ]
        if tip_first and not tip_anchors:
            # L2 lookback-only clusters: still pack (replay containment path)
            packed = pack_anchor_union(
                lean_by_h, touch_hashes[:6], tip, tip_first=False
            )
        else:
            anchors = tip_anchors or touch_hashes[:4]
            packed = pack_anchor_union(
                lean_by_h, anchors, tip, tip_first=tip_first
            )
            if not packed:
                packed = tcw.pack_token_group(
                    lean_by_h, touch_hashes, anchors, max_tx=MAX_WINDOW_TX
                )
        w = _enrich_pack_to_window(
            lean_by_h,
            packed,
            rpc_url=rpc_url,
            mode="suppression_cluster_v1",
            family="suppression_centric",
            tip=tip,
            extra={"sender": sender, "n_cluster_tx": len(touch_hashes)},
        )
        if w:
            windows.append(w)
    return windows


def build_overbid_windows(
    block_range_results: List[Dict],
    rpc_url: Optional[str] = None,
    *,
    tip_first: bool = True,
) -> List[Dict]:
    """L5: Nouns-style auction bid txs (selector + proxy to)."""
    tip = _tip_bn(block_range_results)
    if tip is None:
        return []
    lean_by_h = _lean_index(block_range_results)
    bid_hashes: List[str] = []
    for h, tx in lean_by_h.items():
        sel = live_ingest.extract_selector(tx.get("input") or "")
        to_addr = (tx.get("to") or "").lower()
        val = tx.get("value") or 0
        try:
            val_i = int(val) if not isinstance(val, str) else int(val, 16) if val.startswith("0x") else int(val)
        except (TypeError, ValueError):
            val_i = 0
        is_bid = (
            sel == OVERBID_SELECTOR
            or to_addr == NOUNS_PROXY
            or (val_i > 0 and sel in NFT_SELECTORS)
        )
        if is_bid:
            bid_hashes.append(h)

    if len(bid_hashes) < MIN_WINDOW_TX:
        return []

    # Group by block — pack bids in same block together
    by_block: Dict[int, List[str]] = defaultdict(list)
    for h in bid_hashes:
        try:
            bn = int(lean_by_h[h].get("blockNumber"))
        except (TypeError, ValueError):
            continue
        by_block[bn].append(h)

    windows: List[Dict] = []
    for bn in sorted(by_block.keys(), reverse=True):
        touches = by_block[bn]
        tip_anchors = [h for h in touches if bn == tip]
        if tip_first and bn != tip:
            continue
        packed = tcw.pack_token_group(
            lean_by_h, touches, tip_anchors or touches, max_tx=MAX_WINDOW_TX
        )
        w = _enrich_pack_to_window(
            lean_by_h,
            packed,
            rpc_url=rpc_url,
            mode="overbid_block_v1",
            family="overbid_centric",
            tip=tip,
            extra={"bid_block": bn},
        )
        if w:
            windows.append(w)
        if len(windows) >= MAX_OVERBID_WINDOWS:
            break

    # Cross-block union for bids on different blocks (attacker tip, victim lb)
    if len(bid_hashes) >= MIN_WINDOW_TX:
        union = pack_anchor_union(
            lean_by_h, bid_hashes[:8], tip, tip_first=False
        )
        w = _enrich_pack_to_window(
            lean_by_h,
            union,
            rpc_url=rpc_url,
            mode="overbid_union_v1",
            family="overbid_centric",
            tip=tip,
        )
        if w:
            windows.append(w)
    return windows[:MAX_OVERBID_WINDOWS]


def _is_nft_related_tx(tx: dict, nft_collection_addrs: Set[str]) -> bool:
    to_a = (tx.get("to") or "").strip().lower()
    if to_a and not to_a.startswith("0x"):
        to_a = "0x" + to_a
    sel = live_ingest.extract_selector(tx.get("input") or "")
    return bool(
        to_a in NFT_MARKETPLACES_ADDR
        or to_a in nft_collection_addrs
        or (sel and sel in NFT_SELECTORS)
    )


def build_nft_contract_to_windows(
    block_range_results: List[Dict],
    rpc_url: Optional[str] = None,
    *,
    tip_first: bool = True,
    max_windows: int = 16,
) -> List[Dict]:
    """L3/L4: group by tx.to (includes reverted victims with no transfer logs)."""
    tip = _tip_bn(block_range_results)
    if tip is None:
        return []
    lean_by_h = _lean_index(block_range_results)
    start = min(
        int(b["block_number"])
        for b in block_range_results
        if b.get("block_number") is not None
    )
    nft_addrs: Set[str] = set()
    for tx in lean_by_h.values():
        to_a = (tx.get("to") or "").strip().lower()
        if to_a and not to_a.startswith("0x"):
            to_a = "0x" + to_a
        if to_a and len(to_a) == 42:
            sel = live_ingest.extract_selector(tx.get("input") or "")
            if to_a in NFT_MARKETPLACES_ADDR or (sel and sel in NFT_SELECTORS):
                nft_addrs.add(to_a)

    by_to: Dict[str, Set[str]] = defaultdict(set)
    for h, tx in lean_by_h.items():
        to_a = (tx.get("to") or "").strip().lower()
        if to_a and not to_a.startswith("0x"):
            to_a = "0x" + to_a
        if not to_a or len(to_a) != 42:
            continue
        if _is_nft_related_tx(tx, nft_addrs):
            by_to[to_a].add(h)

    windows: List[Dict] = []
    for to_a, touch in sorted(by_to.items(), key=lambda x: (-len(x[1]), x[0])):
        if len(touch) < MIN_WINDOW_TX:
            continue
        tip_anchors = [
            h for h in touch if int(lean_by_h[h].get("blockNumber") or -1) == tip
        ]
        if tip_first and not tip_anchors:
            continue
        packed = tcw.pack_token_group(
            lean_by_h,
            sorted(touch),
            tip_anchors or sorted(touch)[:4],
            max_tx=MAX_WINDOW_TX,
        )
        w = _enrich_pack_to_window(
            lean_by_h,
            packed,
            rpc_url=rpc_url,
            mode="nft_contract_to_v1",
            family="nft_contract_to",
            tip=tip,
            extra={"tx_to": to_a, "range": [start, tip]},
        )
        if w:
            windows.append(w)
        if len(windows) >= max_windows:
            break
    return windows


def build_nft_block_union_windows(
    block_range_results: List[Dict],
    rpc_url: Optional[str] = None,
    *,
    tip_first: bool = True,
    max_windows: int = 8,
) -> List[Dict]:
    """L3/L4: all NFT-related txs on a block in one window (cross-contract co-pack)."""
    tip = _tip_bn(block_range_results)
    if tip is None:
        return []
    lean_by_h = _lean_index(block_range_results)
    start = min(
        int(b["block_number"])
        for b in block_range_results
        if b.get("block_number") is not None
    )
    nft_addrs: Set[str] = set()
    for tx in lean_by_h.values():
        to_a = (tx.get("to") or "").strip().lower()
        if to_a and not to_a.startswith("0x"):
            to_a = "0x" + to_a
        if to_a and len(to_a) == 42:
            sel = live_ingest.extract_selector(tx.get("input") or "")
            if to_a in NFT_MARKETPLACES_ADDR or (sel and sel in NFT_SELECTORS):
                nft_addrs.add(to_a)

    by_block: Dict[int, Set[str]] = defaultdict(set)
    for h, tx in lean_by_h.items():
        if not _is_nft_related_tx(tx, nft_addrs):
            continue
        try:
            bn = int(tx.get("blockNumber"))
        except (TypeError, ValueError):
            continue
        by_block[bn].add(h)

    windows: List[Dict] = []
    for bn in sorted(by_block.keys(), reverse=True):
        touch = by_block[bn]
        if len(touch) < MIN_WINDOW_TX:
            continue
        if tip_first and bn != tip:
            continue
        packed = tcw.pack_token_group(
            lean_by_h,
            sorted(touch),
            sorted(touch)[:4],
            max_tx=MAX_WINDOW_TX,
        )
        w = _enrich_pack_to_window(
            lean_by_h,
            packed,
            rpc_url=rpc_url,
            mode="nft_block_union_v1",
            family="nft_block_union",
            tip=tip,
            extra={"block": bn, "range": [start, tip]},
        )
        if w:
            windows.append(w)
        if len(windows) >= max_windows:
            break
    return windows


def build_nft_asset_windows(
    block_range_results: List[Dict],
    rpc_url: Optional[str] = None,
    *,
    tip_first: bool = True,
    max_windows: int = 16,
) -> List[Dict]:
    """L3/L4: group by canonical (nft_contract, token_id) — mining pipeline key."""
    tip = _tip_bn(block_range_results)
    if tip is None:
        return []
    start = min(
        int(b["block_number"])
        for b in block_range_results
        if b.get("block_number") is not None
    )
    lean_by_h = _lean_index(block_range_results)
    by_asset: Dict[str, Set[str]] = defaultdict(set)
    tx_has_721: Set[str] = set()

    logs = chain_tool.get_all_transfer_logs(start, tip, rpc_url=rpc_url)
    for lg in logs or []:
        h = _norm_hash(lg.get("tx_hash"))
        addr = (lg.get("address") or "").lower()
        if not h or h not in lean_by_h or not lg.get("is_erc721"):
            continue
        tx_has_721.add(h)
        tid = lg.get("token_id")
        if tid is None:
            continue
        coll = ncd.resolve_collection(addr) or addr
        asset = ncd.canonical_asset_key(coll, int(tid))
        if asset:
            by_asset[asset].add(h)

    for h, tx in lean_by_h.items():
        if h in tx_has_721:
            continue
        intent = ncd.decode_calldata_intent(tx)
        coll = intent.get("nft_contract")
        tid = intent.get("token_id")
        asset = ncd.canonical_asset_key(coll, tid) if coll else None
        if asset:
            by_asset[asset].add(h)

    windows: List[Dict] = []
    for asset_key, touch in sorted(by_asset.items(), key=lambda x: (-len(x[1]), x[0])):
        if len(touch) < MIN_WINDOW_TX:
            continue
        tip_anchors = [
            h for h in touch if int(lean_by_h[h].get("blockNumber") or -1) == tip
        ]
        if tip_first and not tip_anchors:
            continue
        lb = [h for h in touch if h not in tip_anchors]
        if tip_anchors and lb:
            anchors = tip_anchors[:3] + lb[:3]
            packed = pack_anchor_union(lean_by_h, anchors, tip, tip_first=False)
        else:
            packed = tcw.pack_token_group(
                lean_by_h,
                sorted(touch),
                tip_anchors or sorted(touch)[:4],
                max_tx=MAX_WINDOW_TX,
            )
        w = _enrich_pack_to_window(
            lean_by_h,
            packed,
            rpc_url=rpc_url,
            mode="nft_asset_v6",
            family="nft_asset",
            tip=tip,
            extra={"nft_asset": asset_key, "range": [start, tip]},
        )
        if w:
            windows.append(w)
        if len(windows) >= max_windows:
            break
    return windows


def build_oracle_liq_pair_windows(
    block_range_results: List[Dict],
    rpc_url: Optional[str] = None,
    *,
    tip_first: bool = True,
    max_windows: int = 24,
) -> List[Dict]:
    """L6: one window per (oracle, liquidator) same-block pair — one-to-many fix."""
    tip = _tip_bn(block_range_results)
    if tip is None:
        return []
    lean_by_h = _lean_index(block_range_results)
    by_block: Dict[int, Dict[str, List[str]]] = defaultdict(
        lambda: {"oracle": [], "liq": []}
    )
    for h, tx in lean_by_h.items():
        try:
            bn = int(tx.get("blockNumber"))
        except (TypeError, ValueError):
            continue
        if _is_oracle_tx(tx):
            by_block[bn]["oracle"].append(h)
        if _is_liq_tx(tx):
            by_block[bn]["liq"].append(h)

    specs: List[Tuple[str, str]] = []
    for bn in sorted(by_block.keys(), reverse=True):
        if tip_first and bn != tip:
            continue
        for oh in by_block[bn]["oracle"]:
            for lh in by_block[bn]["liq"]:
                if oh != lh:
                    specs.append((oh, lh))
                if len(specs) >= max_windows:
                    break
            if len(specs) >= max_windows:
                break
        if len(specs) >= max_windows:
            break

    return _emit_anchor_pair_windows(
        lean_by_h,
        specs,
        rpc_url=rpc_url,
        tip=tip,
        mode="oracle_liq_pair_v6",
        family="oracle_liq_pair",
    )


def _is_oracle_tx(tx: dict) -> bool:
    sel = live_ingest.extract_selector(tx.get("input") or "")
    outer = confidence_gate._tx_outer_selector(tx)
    return bool(
        sel == ORACLE_SELECTOR or outer == f"0x{ORACLE_SELECTOR}"
    )


def _is_liq_tx(tx: dict) -> bool:
    sel = live_ingest.extract_selector(tx.get("input") or "")
    outer = confidence_gate._tx_outer_selector(tx)
    if sel and sel.lower() in confidence_gate.KNOWN_LIQUIDATION_CALL_SELECTORS:
        return True
    if outer and outer.lower() in confidence_gate.KNOWN_LIQUIDATION_CALL_SELECTORS:
        return True
    return sel in ("00000052", "00a718a9")


def _pack_oracle_liq_cross_block(
    lean_by_h: Dict[str, dict],
    oracle_h: str,
    liq_hashes: List[str],
    tip: int,
    *,
    max_tx: int = ORACLE_MAX_WINDOW_TX,
) -> List[str]:
    """Force oracle + post-oracle liquidators; fill from intervening range."""
    if oracle_h not in lean_by_h:
        return []
    try:
        o_bn = int(lean_by_h[oracle_h].get("blockNumber"))
    except (TypeError, ValueError):
        return []
    must: List[str] = [oracle_h]
    for h in _ordered_hashes(lean_by_h, liq_hashes):
        if h not in must:
            must.append(h)
    range_ordered = _ordered_hashes(
        lean_by_h,
        [
            h
            for h, tx in lean_by_h.items()
            if h not in must
            and tx.get("blockNumber") is not None
            and o_bn <= int(tx.get("blockNumber")) <= tip
        ],
    )
    packed = (must + range_ordered)[:max_tx]
    return packed


def build_oracle_cross_block_windows(
    block_range_results: List[Dict],
    rpc_url: Optional[str] = None,
    *,
    tip_first: bool = True,
    max_windows: int = 12,
) -> List[Dict]:
    """L6: oracle on block B + liquidators on B..tip in one window (cross-block)."""
    tip = _tip_bn(block_range_results)
    if tip is None:
        return []
    lean_by_h = _lean_index(block_range_results)
    start = min(
        int(b["block_number"])
        for b in block_range_results
        if b.get("block_number") is not None
    )

    oracle_hashes = [h for h, tx in lean_by_h.items() if _is_oracle_tx(tx)]
    liq_hashes = [h for h, tx in lean_by_h.items() if _is_liq_tx(tx)]
    if not oracle_hashes or not liq_hashes:
        return []

    windows: List[Dict] = []
    seen: Set[frozenset] = set()

    for oh in _ordered_hashes(lean_by_h, oracle_hashes):
        try:
            o_bn = int(lean_by_h[oh].get("blockNumber"))
        except (TypeError, ValueError):
            continue
        paired = [
            h
            for h in liq_hashes
            if h != oh
            and lean_by_h[h].get("blockNumber") is not None
            and o_bn <= int(lean_by_h[h].get("blockNumber")) <= tip
        ]
        if not paired:
            continue
        packed = _pack_oracle_liq_cross_block(
            lean_by_h, oh, paired, tip, max_tx=ORACLE_MAX_WINDOW_TX
        )
        if len(packed) < MIN_WINDOW_TX:
            continue
        if tip_first:
            tip_touch = any(
                int(lean_by_h[h].get("blockNumber") or -1) == tip for h in packed
            )
            if not tip_touch:
                continue
        fs = frozenset(packed)
        if fs in seen:
            continue
        seen.add(fs)
        w = _enrich_pack_to_window(
            lean_by_h,
            packed,
            rpc_url=rpc_url,
            mode="oracle_cross_block_v5",
            family="oracle_cross_block",
            tip=tip,
            extra={"oracle_block": o_bn, "range": [start, tip]},
        )
        if w:
            windows.append(w)
        if len(windows) >= max_windows:
            break
    return windows


def _collect_nft_addrs(lean_by_h: Dict[str, dict]) -> Set[str]:
    nft_addrs: Set[str] = set()
    for tx in lean_by_h.values():
        to_a = (tx.get("to") or "").strip().lower()
        if to_a and not to_a.startswith("0x"):
            to_a = "0x" + to_a
        if to_a and len(to_a) == 42:
            sel = live_ingest.extract_selector(tx.get("input") or "")
            if to_a in NFT_MARKETPLACES_ADDR or (sel and sel in NFT_SELECTORS):
                nft_addrs.add(to_a)
    return nft_addrs


def _pack_nft_cross_block_range(
    lean_by_h: Dict[str, dict],
    touch: Set[str],
    tip: int,
    *,
    max_tx: int = MAX_WINDOW_TX,
) -> List[str]:
    """Force tip + lookback NFT legs before cap fill."""
    ordered = _ordered_hashes(lean_by_h, list(touch))
    if len(ordered) <= max_tx:
        return ordered
    tip_h = [
        h for h in ordered if int(lean_by_h[h].get("blockNumber") or -1) == tip
    ]
    lb_h = [h for h in ordered if h not in tip_h]
    must: List[str] = []
    for group in (tip_h, lb_h):
        if not group:
            continue
        og = _ordered_hashes(lean_by_h, group)
        if len(og) >= 2:
            must.extend([og[0], og[-1]])
        else:
            must.extend(og)
    seen: Set[str] = set()
    deduped: List[str] = []
    for h in must:
        if h not in seen:
            seen.add(h)
            deduped.append(h)
    rest = [h for h in ordered if h not in seen]
    return (deduped + rest)[:max_tx]


def build_nft_range_union_windows(
    block_range_results: List[Dict],
    rpc_url: Optional[str] = None,
    *,
    tip_first: bool = True,
    max_windows: int = 8,
) -> List[Dict]:
    """L3/L4: one window spanning NFT txs across the full fetch range."""
    tip = _tip_bn(block_range_results)
    if tip is None:
        return []
    lean_by_h = _lean_index(block_range_results)
    start = min(
        int(b["block_number"])
        for b in block_range_results
        if b.get("block_number") is not None
    )
    nft_addrs = _collect_nft_addrs(lean_by_h)

    all_nft: Set[str] = set()
    by_to: Dict[str, Set[str]] = defaultdict(set)
    for h, tx in lean_by_h.items():
        if not _is_nft_related_tx(tx, nft_addrs):
            continue
        all_nft.add(h)
        to_a = (tx.get("to") or "").strip().lower()
        if to_a and not to_a.startswith("0x"):
            to_a = "0x" + to_a
        if to_a and len(to_a) == 42:
            by_to[to_a].add(h)

    windows: List[Dict] = []
    seen: Set[frozenset] = set()

    def _emit(touch: Set[str], mode: str, extra: Optional[dict]) -> None:
        if len(windows) >= max_windows or len(touch) < MIN_WINDOW_TX:
            return
        tip_touch = any(
            int(lean_by_h[h].get("blockNumber") or -1) == tip for h in touch
        )
        lb_touch = any(
            int(lean_by_h[h].get("blockNumber") or -1) < tip for h in touch
        )
        if tip_first and not tip_touch:
            return
        if not lb_touch:
            return
        packed = _pack_nft_cross_block_range(lean_by_h, touch, tip)
        if len(packed) < MIN_WINDOW_TX:
            return
        fs = frozenset(packed)
        if fs in seen:
            return
        seen.add(fs)
        w = _enrich_pack_to_window(
            lean_by_h,
            packed,
            rpc_url=rpc_url,
            mode=mode,
            family="nft_range_union",
            tip=tip,
            extra=extra,
        )
        if w:
            windows.append(w)

    if len(all_nft) >= MIN_WINDOW_TX:
        _emit(
            all_nft,
            "nft_range_union_v5",
            {"range": [start, tip], "scope": "global"},
        )

    for to_a, touch in sorted(by_to.items(), key=lambda x: (-len(x[1]), x[0])):
        if len(windows) >= max_windows:
            break
        if len(touch) < MIN_WINDOW_TX:
            continue
        _emit(
            touch,
            "nft_range_union_v5",
            {"range": [start, tip], "tx_to": to_a, "scope": "contract"},
        )

    return windows


def build_l2_selector_windows(
    block_range_results: List[Dict],
    rpc_url: Optional[str] = None,
    *,
    tip_first: bool = True,
) -> List[Dict]:
    """L2: pack txs matching suppression-role selectors (+ neighbors)."""
    tip = _tip_bn(block_range_results)
    if tip is None:
        return []
    lean_by_h = _lean_index(block_range_results)
    hits: List[str] = []
    for h, tx in lean_by_h.items():
        sel = live_ingest.extract_selector(tx.get("input") or "")
        if sel and sel in L2_SELECTORS:
            hits.append(h)
    windows: List[Dict] = []
    for h in hits[:12]:
        packed = pack_anchor_union(lean_by_h, [h], tip, tip_first=False)
        w = _enrich_pack_to_window(
            lean_by_h,
            packed,
            rpc_url=rpc_url,
            mode="l2_selector_v1",
            family="l2_selector",
            tip=tip,
            extra={"seed_hash": h[:12]},
        )
        if w:
            windows.append(w)
    if len(hits) >= 2:
        union = pack_anchor_union(
            lean_by_h, hits[:8], tip, tip_first=False
        )
        w = _enrich_pack_to_window(
            lean_by_h,
            union,
            rpc_url=rpc_url,
            mode="l2_selector_union_v1",
            family="l2_selector",
            tip=tip,
        )
        if w:
            windows.append(w)
    return windows


def build_marketplace_selector_windows(
    block_range_results: List[Dict],
    rpc_url: Optional[str] = None,
    *,
    tip_first: bool = True,
    max_windows: Optional[int] = None,
) -> List[Dict]:
    """L3/L4: anchor-only pairs for NFT-marketplace selector txs.

    When ``max_windows`` is set (resource_key path), pair candidates are
    capped *before* receipt enrichment so dense NFT tips do not RPC-loop
    hundreds of 2-tx enrich batches.
    """
    tip = _tip_bn(block_range_results)
    if tip is None:
        return []
    lean_by_h = _lean_index(block_range_results)
    start = min(
        int(b["block_number"])
        for b in block_range_results
        if b.get("block_number") is not None
    )
    nft_txs = _nft_selector_hashes(lean_by_h)
    by_block: Dict[int, List[str]] = defaultdict(list)
    for h in nft_txs:
        try:
            bn = int(lean_by_h[h].get("blockNumber"))
            by_block[bn].append(h)
        except (TypeError, ValueError):
            pass

    # Collect pair specs in priority order; enrich once at the end.
    PairSpec = Tuple[Tuple[str, str], str, str, Optional[dict]]
    specs: List[PairSpec] = []
    seen_pairs: Set[Tuple[str, str, str]] = set()

    def _add_spec(
        pair: Tuple[str, str],
        mode: str,
        extra: Optional[dict] = None,
    ) -> None:
        if max_windows is not None and len(specs) >= max_windows:
            return
        pkey = _pair_key(pair[0], pair[1])
        dedupe = (pkey, mode)
        if dedupe in seen_pairs:
            return
        seen_pairs.add(dedupe)
        specs.append((pair, mode, "nft_selector", extra))

    for bn in sorted(by_block.keys()):
        block_nft = by_block[bn]
        if len(block_nft) < 2:
            continue
        ordered_nft = _ordered_hashes(lean_by_h, block_nft)
        pairs = _collect_pair_candidates(
            ordered_nft, max_pairs=MAX_NFT_PAIR_PER_BLOCK
        )
        for pair in pairs:
            _add_spec(pair, "nft_selector_pair_v2", {"block": bn})

    tip_nft = _ordered_hashes(lean_by_h, by_block.get(tip, []))
    tip_cross_pairs: List[Tuple[str, str]] = []
    if tip_nft:
        lookback_blocks = sorted(
            (
                bn
                for bn in by_block
                if bn < tip and tip - bn <= NFT_LOOKBACK_BLOCKS
            ),
            key=lambda bn: tip - bn,
        )
        for b in lookback_blocks:
            if max_windows is not None and len(specs) >= max_windows:
                break
            lb_nft = _ordered_hashes(lean_by_h, by_block[b])
            tip_cross_pairs.extend(
                _collect_lb_tip_cross_pairs(
                    lb_nft,
                    tip_nft,
                    max_pairs=MAX_NFT_PAIR_PER_BLOCK,
                )
            )
        for pair in tip_cross_pairs:
            _add_spec(pair, "nft_selector_cross_v2", {"range": [start, tip]})

    cross_pairs: List[Tuple[str, str]] = []
    blocks = sorted(by_block.keys())
    for i, b1 in enumerate(blocks):
        if max_windows is not None and len(specs) >= max_windows:
            break
        for b2 in blocks[i + 1 :]:
            if b2 - b1 > NFT_LOOKBACK_BLOCKS or b2 == tip:
                continue
            n1 = _ordered_hashes(lean_by_h, by_block[b1])
            n2 = _ordered_hashes(lean_by_h, by_block[b2])
            for a in n1[:8]:
                for c in n2[:8]:
                    cross_pairs.append((a, c))
                    if len(cross_pairs) >= MAX_NFT_CROSS_BLOCK_PAIRS:
                        break
                if len(cross_pairs) >= MAX_NFT_CROSS_BLOCK_PAIRS:
                    break
            if len(cross_pairs) >= MAX_NFT_CROSS_BLOCK_PAIRS:
                break
        if len(cross_pairs) >= MAX_NFT_CROSS_BLOCK_PAIRS:
            break
    for pair in cross_pairs[:MAX_NFT_CROSS_BLOCK_PAIRS]:
        _add_spec(pair, "nft_selector_cross_lb_v2", {"range": [start, tip]})

    if len(nft_txs) >= 2:
        ordered_all = _ordered_hashes(lean_by_h, nft_txs)
        range_pairs = _collect_pair_candidates(
            ordered_all, max_pairs=min(16, MAX_NFT_PAIR_PER_BLOCK)
        )
        for pair in range_pairs:
            _add_spec(pair, "nft_selector_range_v2", {"range": [start, tip]})

    if not specs:
        return []

    all_hashes: List[str] = []
    packed_by_spec: List[List[str]] = []
    for (a, b), _mode, _fam, _extra in specs:
        packed = pack_anchors_only(lean_by_h, [a, b])
        packed_by_spec.append(packed)
        all_hashes.extend(packed)

    enriched_by_h = _enrich_lean_hashes(lean_by_h, all_hashes, rpc_url=rpc_url)

    windows: List[Dict] = []
    for (pair_spec, packed) in zip(specs, packed_by_spec):
        pair, mode, family, extra = pair_spec
        w = _window_from_enriched(
            packed,
            enriched_by_h,
            mode=mode,
            family=family,
            tip=tip,
            extra=extra,
        )
        if w:
            windows.append(w)
    return windows


def build_per_block_coverage_windows(
    block_range_results: List[Dict],
    rpc_url: Optional[str] = None,
    *,
    tip_first: bool = True,
) -> List[Dict]:
    """Benign / broad overlap: one cap-15 window per block in range."""
    tip = _tip_bn(block_range_results)
    if tip is None:
        return []
    lean_by_h = _lean_index(block_range_results)
    by_block: Dict[int, List[str]] = defaultdict(list)
    for h, tx in lean_by_h.items():
        try:
            bn = int(tx.get("blockNumber"))
        except (TypeError, ValueError):
            continue
        by_block[bn].append(h)

    windows: List[Dict] = []
    for bn, hashes in by_block.items():
        ordered = _ordered_hashes(lean_by_h, hashes)
        if len(ordered) < MIN_WINDOW_TX:
            continue
        # Slide within hot blocks (benign: 22 txs on one block > cap 15)
        step = 1 if bn == tip else max(1, MAX_WINDOW_TX // 2)
        for i in range(0, max(1, len(ordered) - MAX_WINDOW_TX + 1), step):
            packed = ordered[i : i + MAX_WINDOW_TX]
            if len(packed) < MIN_WINDOW_TX:
                continue
            if tip_first and bn != tip and i > 0:
                break
            w = _enrich_pack_to_window(
                lean_by_h,
                packed,
                rpc_url=rpc_url,
                mode="per_block_v1",
                family="block_coverage",
                tip=tip,
                extra={"block": bn, "slice": i},
            )
            if w:
                windows.append(w)

    # Adjacent block pairs (L4 attacker tip-1, victim on tip)
    blocks = sorted(by_block.keys())
    for i in range(len(blocks) - 1):
        b1, b2 = blocks[i], blocks[i + 1]
        if b2 - b1 > 1:
            continue
        combined = _ordered_hashes(lean_by_h, by_block[b1] + by_block[b2])
        if len(combined) < MIN_WINDOW_TX:
            continue
        union = pack_anchor_union(
            lean_by_h, combined[:10], tip, tip_first=False
        )
        w = _enrich_pack_to_window(
            lean_by_h,
            union,
            rpc_url=rpc_url,
            mode="adjacent_block_union_v1",
            family="block_coverage",
            tip=tip,
            extra={"blocks": [b1, b2]},
        )
        if w:
            windows.append(w)

    if tip_first:
        for bn in sorted(by_block.keys()):
            if bn == tip:
                continue
            ordered = _ordered_hashes(lean_by_h, by_block[bn])[:MAX_WINDOW_TX]
            if len(ordered) < MIN_WINDOW_TX:
                continue
            w = _enrich_pack_to_window(
                lean_by_h,
                ordered,
                rpc_url=rpc_url,
                mode="per_block_lb_v1",
                family="block_coverage",
                tip=tip,
                extra={"block": bn},
            )
            if w:
                windows.append(w)
    return windows[:20]


def build_lean_span_window(
    block_range_results: List[Dict],
    rpc_url: Optional[str] = None,
    *,
    tip_first: bool = True,
) -> List[Dict]:
    """Benign fallback: contiguous lean span centered on tip (max overlap)."""
    tip = _tip_bn(block_range_results)
    if tip is None:
        return []
    lean_by_h = _lean_index(block_range_results)
    ordered = _ordered_hashes(lean_by_h, list(lean_by_h.keys()))
    if len(ordered) < MIN_WINDOW_TX:
        return []
    tip_idx = [
        i
        for i, h in enumerate(ordered)
        if int(lean_by_h[h].get("blockNumber") or -1) == tip
    ]
    mid = tip_idx[len(tip_idx) // 2] if tip_idx else len(ordered) // 2
    lo = max(0, mid - MAX_WINDOW_TX // 2)
    hi = min(len(ordered), lo + MAX_WINDOW_TX)
    lo = max(0, hi - MAX_WINDOW_TX)
    packed = ordered[lo:hi]
    w = _enrich_pack_to_window(
        lean_by_h,
        packed,
        rpc_url=rpc_url,
        mode="lean_span_v1",
        family="lean_span",
        tip=tip,
    )
    return [w] if w else []


def build_l0_cross_supplement_windows(
    block_range_results: List[Dict],
    rpc_url: Optional[str] = None,
    *,
    tip_first: bool = True,
) -> List[Dict]:
    """L0: capped cross-block anchor unions on rare non-base tokens only."""
    tip = _tip_bn(block_range_results)
    if tip is None:
        return []
    start = min(
        int(b["block_number"])
        for b in block_range_results
        if b.get("block_number") is not None
    )
    lean_by_h = _lean_index(block_range_results)
    logs = chain_tool.get_all_transfer_logs(start, tip, rpc_url=rpc_url)
    groups = tcw._group_logs_by_token(logs)

    windows: List[Dict] = []
    for token, touches in groups.items():
        if tcw.is_forbidden_primary_seed(token):
            continue
        touches = [h for h in touches if h in lean_by_h]
        tip_h = [
            h
            for h in touches
            if int(lean_by_h[h].get("blockNumber") or -1) == tip
        ]
        lb_h = [
            h
            for h in touches
            if int(lean_by_h[h].get("blockNumber") or -1) != tip
        ]
        if not tip_h or not lb_h:
            continue
        union = pack_anchor_union(
            lean_by_h, (tip_h + lb_h)[:8], tip, tip_first=False
        )
        w = _enrich_pack_to_window(
            lean_by_h,
            union,
            rpc_url=rpc_url,
            mode="l0_cross_union_v1",
            family="l0_supplement",
            tip=tip,
            extra={"seed_token": token, "n_touch": len(touches)},
        )
        if w:
            windows.append(w)
        if len(windows) >= MAX_L0_CROSS:
            return windows
    return windows


def build_sliding_lean_windows(
    block_range_results: List[Dict],
    rpc_url: Optional[str] = None,
    *,
    tip_first: bool = True,
) -> List[Dict]:
    """Benign: sliding cap-15 spans across full lean ordering."""
    tip = _tip_bn(block_range_results)
    if tip is None:
        return []
    lean_by_h = _lean_index(block_range_results)
    ordered = _ordered_hashes(lean_by_h, list(lean_by_h.keys()))
    if len(ordered) < MIN_WINDOW_TX:
        return []

    windows: List[Dict] = []
    step = max(1, MAX_WINDOW_TX // 3)
    for i in range(0, max(1, len(ordered) - MAX_WINDOW_TX + 1), step):
        packed = ordered[i : i + MAX_WINDOW_TX]
        if len(packed) < MIN_WINDOW_TX:
            continue
        w = _enrich_pack_to_window(
            lean_by_h,
            packed,
            rpc_url=rpc_url,
            mode="lean_slide_v1",
            family="lean_slide",
            tip=tip,
            extra={"offset": i},
        )
        if w:
            windows.append(w)
        if len(windows) >= 6:
            break
    return windows


def build_all_supplement_windows(
    block_range_results: List[Dict],
    rpc_url: Optional[str] = None,
    *,
    tip_first: bool = True,
) -> List[Dict]:
    """Union of all label-family supplements."""
    out: List[Dict] = []
    for builder in (
        build_nft_centric_windows,
        build_marketplace_selector_windows,
        build_l2_selector_windows,
        build_suppression_windows,
        build_overbid_windows,
        build_l0_cross_supplement_windows,
        build_per_block_coverage_windows,
        build_sliding_lean_windows,
        build_lean_span_window,
    ):
        try:
            out.extend(
                builder(
                    block_range_results,
                    rpc_url=rpc_url,
                    tip_first=tip_first,
                )
            )
        except Exception as e:
            print(f"[window_supplements] {builder.__name__} failed: {type(e).__name__}: {e}")
    return out
