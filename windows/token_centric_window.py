"""
token_centric_window.py
=======================
L0/L1: index tip±lookback Transfer logs, group by token, agent classifies.

Pipeline (v3):
  1. One eth_getLogs(Transfer) over tip±lookback (any token) — no receipt sweep.
  2. Group tx hashes by token address.
  3. Emit windows for tokens that are usable seeds:
       - non-base tokens with ≥ MIN_WINDOW_TX touchers and ≥1 tip touch, OR
       - base tokens (WETH/stables) ONLY when the whole group fits in
         MAX_WINDOW_TX (small enough to not be a mega-group).
  4. Prefer rarer tokens first (ascending touch count).
  5. Pack ≤ MAX_WINDOW_TX around tip touchers; batch-enrich once (parallel).

Root-cause fix vs v2: do NOT derive seeds from top-5 interesting-tx frequency
(that dropped the attack's rare pair token). Log index sees every Transfer.
"""

from __future__ import annotations
import sys as _sys, pathlib as _pl  # repository bootstrap: put paths.py and all section folders on sys.path
_sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / 'paths.py').exists())))
import paths as _paths; _paths.add_to_sys_path()

from collections import defaultdict
from typing import Any, Dict, List, Optional, Set, Tuple

import chain_tool
import confidence_gate

WETH_ADDRESS = "0xc02aaa39b223fe8d0a0e5c4f27ead9083c756cc2"
USDT_ADDRESS = "0xdac17f958d2ee523a2206206994597c13d831ec7"
USDC_ADDRESS = "0xa0b86991c6218b36c1d19d4a2e9eb0ce3606eb48"
DAI_ADDRESS = "0x6b175474e89094c44da98b954eedeac495271d0f"

BASE_TOKEN_DENYLIST = frozenset(
    {
        WETH_ADDRESS,
        USDT_ADDRESS,
        USDC_ADDRESS,
        DAI_ADDRESS,
        "0x0000000000000000000000000000000000000000",
        "0xeth",
        "eth",
    }
)

MAX_WINDOWS_PER_TIP = 32
MAX_WINDOW_TX = 15
MIN_WINDOW_TX = 2


def _norm_hash(h: Any) -> Optional[str]:
    if not isinstance(h, str):
        return None
    s = h.strip().lower()
    return s if s.startswith("0x") and len(s) >= 10 else None


def _norm_addr(a: Any) -> Optional[str]:
    if not isinstance(a, str):
        return None
    s = a.strip().lower()
    if not s.startswith("0x"):
        s = "0x" + s
    return s if len(s) == 42 else None


def is_forbidden_primary_seed(addr: str) -> bool:
    return (addr or "").lower() in BASE_TOKEN_DENYLIST


def _tip_bn(block_range_results: List[Dict]) -> Optional[int]:
    tips = []
    for b in block_range_results or []:
        bn = b.get("block_number")
        if bn is None:
            continue
        try:
            tips.append(int(bn))
        except (TypeError, ValueError):
            pass
    return max(tips) if tips else None


def _lean_index(block_range_results: List[Dict]) -> Dict[str, dict]:
    out: Dict[str, dict] = {}
    for b in block_range_results or []:
        try:
            bn = int(b.get("block_number"))
        except (TypeError, ValueError):
            continue
        for tx in b.get("transactions") or []:
            if not isinstance(tx, dict):
                continue
            h = _norm_hash(tx.get("hash"))
            if not h:
                continue
            t = dict(tx)
            t.setdefault("blockNumber", bn)
            out[h] = t
    return out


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


def pack_token_group(
    lean_by_h: Dict[str, dict],
    touch_hashes: List[str],
    anchor_hashes: List[str],
    *,
    max_tx: int = MAX_WINDOW_TX,
) -> List[str]:
    """Pick ≤max_tx hashes from the token group, centered on anchors."""
    ordered: List[Tuple[Tuple[int, int], str]] = []
    seen: Set[str] = set()
    for h in list(touch_hashes) + list(anchor_hashes):
        if h in seen or h not in lean_by_h:
            continue
        seen.add(h)
        ordered.append((_tx_sort_key(lean_by_h[h]), h))
    if not ordered:
        return []
    ordered.sort(key=lambda x: x[0])
    hashes = [h for _, h in ordered]
    n = len(hashes)
    if n <= max_tx:
        return hashes

    anchor_set = {h for h in anchor_hashes if h in lean_by_h}
    anchor_idx = [i for i, h in enumerate(hashes) if h in anchor_set]
    if not anchor_idx:
        return hashes[-max_tx:]

    lo = min(anchor_idx)
    hi = max(anchor_idx)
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
        mid = anchor_idx[len(anchor_idx) // 2]
        lo = max(0, mid - max_tx // 2)
        hi = min(n - 1, lo + max_tx - 1)
        lo = max(0, hi - max_tx + 1)
    return hashes[lo : hi + 1]


def _group_logs_by_token(
    logs: List[Dict[str, Any]],
) -> Dict[str, List[str]]:
    """token_addr -> unique tx hashes (log order)."""
    groups: Dict[str, List[str]] = defaultdict(list)
    seen: Dict[str, Set[str]] = defaultdict(set)
    for lg in logs or []:
        addr = _norm_addr(lg.get("address"))
        h = _norm_hash(lg.get("tx_hash"))
        if not addr or not h:
            continue
        if h in seen[addr]:
            continue
        seen[addr].add(h)
        groups[addr].append(h)
    return dict(groups)


def build_token_centric_windows(
    block_range_results: List[Dict],
    rpc_url: Optional[str] = None,
    *,
    tip_first: bool = True,
) -> List[Dict]:
    """Return token-grouped windows from a full Transfer log index."""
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
    groups = _group_logs_by_token(logs)
    if not groups:
        print(f"[token_centric] tip={tip} no Transfer logs in [{start},{tip}]")
        return []

    candidates: List[Tuple[int, str, List[str], List[str]]] = []
    # (n_touch, token, touch_hashes, tip_anchors)
    for token, touches in groups.items():
        touches = [h for h in touches if h in lean_by_h]
        if len(touches) < MIN_WINDOW_TX:
            continue
        tip_anchors = [
            h
            for h in touches
            if int(lean_by_h[h].get("blockNumber") or -1) == tip
        ]
        if tip_first and not tip_anchors:
            continue
        is_base = is_forbidden_primary_seed(token)
        if is_base and len(touches) > MAX_WINDOW_TX:
            # Mega base groups (USDT/WETH) — skip
            continue
        candidates.append((len(touches), token, touches, tip_anchors))

    # Rarest first so attack pair-tokens win slot budget over semi-popular noise
    candidates.sort(key=lambda x: (x[0], x[1]))
    candidates = candidates[:MAX_WINDOWS_PER_TIP]

    print(
        f"[token_centric] tip={tip} log_tokens={len(groups)} "
        f"candidates={len(candidates)} "
        f"top={[ (t[:10], n) for n, t, _, _ in candidates[:5] ]}"
    )

    planned: List[Tuple[str, List[str], int]] = []
    all_pack_hashes: List[str] = []
    seen_pack: Set[str] = set()
    for n_touch, token, touches, tip_anchors in candidates:
        packed = pack_token_group(
            lean_by_h, touches, tip_anchors, max_tx=MAX_WINDOW_TX
        )
        if len(packed) < MIN_WINDOW_TX:
            continue
        planned.append((token, packed, n_touch))
        for h in packed:
            if h not in seen_pack:
                seen_pack.add(h)
                all_pack_hashes.append(h)

    if not planned:
        print(f"[token_centric] tip={tip} windows=0")
        return []

    bodies = [
        lean_by_h[h] if h in lean_by_h else {"hash": h} for h in all_pack_hashes
    ]
    enriched_list = [
        t
        for t in chain_tool.enrich_transactions_from_bodies(
            bodies, rpc_url=rpc_url
        )
        if t is not None
    ]
    by_h = {_norm_hash(t.get("hash")): t for t in enriched_list}
    by_h = {k: v for k, v in by_h.items() if k}

    windows: List[Dict] = []
    for token, packed, n_touch in planned:
        bag = [by_h[h] for h in packed if h in by_h]
        bag.sort(key=confidence_gate._tx_block_index_key)
        if len(bag) < MIN_WINDOW_TX:
            continue
        windows.append(
            {
                "transactions": bag,
                "_live_construction": {
                    "mode": "token_group_v3_log_index",
                    "family": "token_centric",
                    "tip_first": bool(tip_first),
                    "tip_block": tip,
                    "seed_token": token,
                    "n_log_touch_hashes": n_touch,
                    "n_packed": len(packed),
                    "n_tx": len(bag),
                    "max_window_tx": MAX_WINDOW_TX,
                    "triple_gate": False,
                    "base_allowed_if_fits": True,
                },
            }
        )

    print(
        f"[token_centric] tip={tip} windows={len(windows)} "
        f"enriched_unique={len(by_h)}"
    )
    return windows
