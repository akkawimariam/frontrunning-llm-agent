"""Window builders shared by training and live detection (Section 4.2.1).

Two builders group the transactions of a few consecutive blocks without access to labels or roles:

* resource-key builder   (resource_key_window.build_resource_key_windows): groups transactions that touch the
  same resource (token, NFT, contract, marketplace, auction, oracle update with nearby liquidations); WETH and
  the major stablecoins are not used as keys. Windows hold at most 15 transactions (oracle clusters 25).
* event-anchored builder (event_anchored_window.build_event_anchored_windows): pairs a successful and a failed
  transaction on the same resource within three blocks, and a liquidation with a preceding oracle update.

Both run on every range and their windows are merged and de-duplicated (``build_all_windows``), exactly as the
live agent does (continuous_ingest.build_windows_for_range(..., window_builder="event_anchored")). Prompts are
then packed to at most 20 transactions by live_window_filter.prepare_role_blank_prompt_window.

``containment_hit`` decides whether a built window contains all attack transactions of a labelled case
("discovered window", Section 4.2.1). Both functions are copied unchanged from the code that built the
training windows.
"""
from __future__ import annotations
import sys as _sys, pathlib as _pl  # repository bootstrap: put paths.py and all section folders on sys.path
_sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / 'paths.py').exists())))
import paths as _paths; _paths.add_to_sys_path()

from typing import Any, List, Optional, Set, Tuple

import chain_tool
import resource_key_window as rkw
import event_anchored_window as eaw

RPC = chain_tool.RPC_URL_ENV_VAR
MAX_PROMPT_TX = 20          # live_window_filter / build_case_windows.LIVE_PACK_MAX_TX


def build_all_windows(blks, *, tip_first=True, max_window_tx=15):
    """resource_key windows + event_anchored windows, merged & deduped by the
    frozenset of tx hashes. This is the ONE window-construction path -- the
    same call the replay/live agent makes (continuous_ingest.build_windows_
    for_range(window_builder='event_anchored'))."""
    def _n(h):
        return (h or "").lower()
    wins = list(rkw.build_resource_key_windows(
        blks, rpc_url=RPC, tip_first=tip_first, max_window_tx=max_window_tx) or [])
    seen = {frozenset(_n(t.get("hash")) for t in (w.get("transactions") or []))
            for w in wins}
    try:
        ea = eaw.build_event_anchored_windows(
            blks, rpc_url=RPC, tip_first=tip_first, max_window_tx=max_window_tx) or []
    except Exception as e:
        print(f"[build_v6] event_anchored failed ({type(e).__name__}: {e}); rkw only")
        ea = []
    for w in ea:
        fs = frozenset(_n(t.get("hash")) for t in (w.get("transactions") or []))
        if fs and fs not in seen:
            seen.add(fs)
            wins.append(w)
    return wins


_build_all_windows = build_all_windows


def _norm_hash(h: Any) -> Optional[str]:
    if h is None:
        return None
    s = str(h).strip().lower()
    if not s or s in ("none", "null"):
        return None
    if not s.startswith("0x"):
        s = "0x" + s
    return s


def window_tx_hashes(w: dict) -> Set[str]:
    out: Set[str] = set()
    for tx in w.get("transactions") or []:
        if isinstance(tx, dict):
            h = _norm_hash(tx.get("hash"))
            if h:
                out.add(h)
    return out


def containment_hit(
    built_windows: List[dict], mode: str, need: Set[str]
) -> Tuple[bool, Optional[dict], Set[str]]:
    """Return (hit, best_window, hashes_in_best).

    P3: among windows with full role containment, prefer max overlap then
    larger windows; do not stop at the first full match in list order.
    """
    if not built_windows:
        return False, None, set()
    best: Optional[dict] = None
    best_hashes: Set[str] = set()
    best_overlap = -1
    best_n_tx = -1
    for bw in built_windows:
        hashes = window_tx_hashes(bw)
        overlap = len(need & hashes)
        if mode == "roles":
            if not (need and need.issubset(hashes)):
                if overlap > best_overlap:
                    best_overlap = overlap
                    best = bw
                    best_hashes = hashes
                continue
        elif overlap <= 0:
            if overlap > best_overlap:
                best_overlap = overlap
                best = bw
                best_hashes = hashes
            continue
        n_tx = len(hashes)
        if overlap > best_overlap or (overlap == best_overlap and n_tx > best_n_tx):
            best_overlap = overlap
            best_n_tx = n_tx
            best = bw
            best_hashes = hashes
    if mode == "roles":
        hit = bool(need and best and need.issubset(best_hashes))
    else:
        hit = best_overlap > 0
    return hit, best, best_hashes
