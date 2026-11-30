from __future__ import annotations
import sys as _sys, pathlib as _pl  # repository bootstrap: put paths.py and all section folders on sys.path
_sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / 'paths.py').exists())))
import paths as _paths; _paths.add_to_sys_path()

from typing import Any, Callable, Dict, List, Optional, Set, Tuple

# Defaults match unified collector (6 before / 6 after)
N_BEFORE_DEFAULT = 6
N_AFTER_DEFAULT = 6


def hex_to_int(val: Any) -> int:
    if val is None or val in ("", "0x"):
        return 0
    if isinstance(val, int):
        return val
    if isinstance(val, (bytes, bytearray)):
        if len(val) == 0:
            return 0
        return int.from_bytes(val, "big")
    if isinstance(val, str):
        s = val.strip().lower()
        if s.startswith("0x"):
            try:
                return int(s, 16)
            except ValueError:
                return 0
        if s.isdigit():
            return int(s)
    return 0


def addr(v: Any) -> str:
    return str(v).strip().lower() if v is not None else ""


def exclude_hashes(entry: Dict[str, Any]) -> Set[str]:
    ex: Set[str] = set()
    for k in ("attackTx", "attackerTx", "victimTx", "profitTx"):
        h = (entry.get(k) or "").strip().lower()
        if h:
            ex.add(h)

    at = entry.get("attacker_transactions")
    if isinstance(at, list):
        for t in at:
            if isinstance(t, dict):
                h = (t.get("hash") or "").strip().lower()
            elif isinstance(t, str):
                h = t.strip().lower()
            else:
                h = ""
            if h:
                ex.add(h)

    return ex


def exclude_addresses(entry: Dict[str, Any]) -> Set[str]:
    out: Set[str] = set()
    a = addr(entry.get("attacker"))
    v = addr(entry.get("victim"))
    if a:
        out.add(a)
    if v:
        out.add(v)
    return out


def should_exclude(tx: Dict[str, Any], ex_hashes: Set[str], ex_addrs: Set[str]) -> bool:
    h = addr(tx.get("hash"))
    if h and h in ex_hashes:
        return True
    tx_from = addr(tx.get("from"))
    tx_to = addr(tx.get("to"))
    if ex_addrs and (tx_from in ex_addrs or tx_to in ex_addrs):
        return True
    return False


def required_block_numbers_for_anchors(anchors: List[Tuple[int, int, str]]) -> Set[int]:
    """Blocks needed for sampling: each anchor block plus ±1 for edge borrowing."""
    need: Set[int] = set()
    for bn, _, _ in anchors:
        need.add(bn)
        need.add(bn + 1)
        if bn > 0:
            need.add(bn - 1)
    return need


def sample_around_anchor(
    block_number: int,
    anchor_index: int,
    n_before: int,
    n_after: int,
    ex_hashes: Set[str],
    ex_addrs: Set[str],
    get_block: Callable[[int], Dict[str, Any]],
) -> Tuple[List[Dict[str, Any]], Set[int]]:
    """
    Returns (list of tx dicts in pick order: before chunk then after chunk, each sublist
    time-ordered as built), and set of block numbers touched.
    """
    used_blocks: Set[int] = set()
    block = get_block(block_number)
    used_blocks.add(block_number)

    txs = sorted(block.get("transactions") or [], key=lambda x: hex_to_int(x.get("transactionIndex")))
    before_pool = [t for t in txs if hex_to_int(t.get("transactionIndex")) < anchor_index]
    after_pool = [t for t in txs if hex_to_int(t.get("transactionIndex")) > anchor_index]
    before_pool.reverse()

    picked_before: List[Dict[str, Any]] = []
    for t in before_pool:
        if should_exclude(t, ex_hashes, ex_addrs):
            continue
        picked_before.append(t)
        if len(picked_before) >= n_before:
            break

    picked_after: List[Dict[str, Any]] = []
    for t in after_pool:
        if should_exclude(t, ex_hashes, ex_addrs):
            continue
        picked_after.append(t)
        if len(picked_after) >= n_after:
            break

    # Borrow from previous/next blocks if not enough in the anchor block
    if len(picked_before) < n_before and block_number > 0:
        prev_block_num = block_number - 1
        prev = get_block(prev_block_num)
        used_blocks.add(prev_block_num)
        prev_txs = sorted(prev.get("transactions") or [], key=lambda x: hex_to_int(x.get("transactionIndex")))
        prev_txs.reverse()
        for t in prev_txs:
            if should_exclude(t, ex_hashes, ex_addrs):
                continue
            picked_before.append(t)
            if len(picked_before) >= n_before:
                break

    if len(picked_after) < n_after:
        next_block_num = block_number + 1
        nxt = get_block(next_block_num)
        used_blocks.add(next_block_num)
        next_txs = sorted(nxt.get("transactions") or [], key=lambda x: hex_to_int(x.get("transactionIndex")))
        for t in next_txs:
            if should_exclude(t, ex_hashes, ex_addrs):
                continue
            picked_after.append(t)
            if len(picked_after) >= n_after:
                break

    return (picked_before + picked_after, used_blocks)


def block_from_prefetch(
    block_number: int,
    prefetch: Optional[Dict[int, Dict[str, Any]]],
    fallback_get_block: Callable[[int], Dict[str, Any]],
) -> Dict[str, Any]:
    if prefetch is not None and block_number in prefetch:
        return prefetch[block_number]
    return fallback_get_block(block_number)


def prefetch_blocks_map(
    block_numbers: Set[int],
    get_block: Callable[[int], Dict[str, Any]],
) -> Dict[int, Dict[str, Any]]:
    out: Dict[int, Dict[str, Any]] = {}
    for bn in sorted(block_numbers):
        out[bn] = get_block(bn)
    return out