"""
prompt_parity.py
================
Normalize RPC-enriched live/replay transactions to match the merged
training JSON conventions before ``prompt_format.format_prompt()`` runs.

Systematic RPC vs gold gaps (see probe_prompt_diff_w171):
  - ``timestamp`` missing on live txs
  - ``token_transfers``: native ETH appended last (RPC) vs first (gold);
    ETH ``value`` as int vs str; missing ``isNativeTransfer: false`` on ERC20
  - ``gas`` / ``gasUsed``: merged gold often keeps 0 placeholders when the
    original leg never had receipt gas fields, even though token_transfers
    were enriched later — zero when a native ETH row is present matches the
    majority of swap-like attack legs in final_merged_splits_v4.
"""

from __future__ import annotations
import sys as _sys, pathlib as _pl  # repository bootstrap: put paths.py and all section folders on sys.path
_sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / 'paths.py').exists())))
import paths as _paths; _paths.add_to_sys_path()

import copy
import threading
from typing import Any, Dict, List, Optional, Set

_BLOCK_TS_CACHE: Dict[int, int] = {}
_BLOCK_TS_LOCK = threading.Lock()


def _norm_addr(addr: Any) -> str:
    if addr is None:
        return ""
    s = str(addr).strip().lower()
    if s in ("", "none", "null", "0xeth", "eth"):
        return ""
    if not s.startswith("0x"):
        s = "0x" + s
    return s


def _is_native_transfer(tr: dict) -> bool:
    if not isinstance(tr, dict):
        return False
    if tr.get("isNativeTransfer") is True:
        return True
    tt = str(tr.get("tokenType") or "").upper()
    if tt == "ETH":
        return True
    rc = tr.get("rawContract") if isinstance(tr.get("rawContract"), dict) else {}
    addr = _norm_addr(rc.get("address"))
    return addr in ("0xeth", "eth")


def _coerce_int(val: Any) -> Optional[int]:
    if val is None:
        return None
    if isinstance(val, bool):
        return int(val)
    if isinstance(val, int):
        return val
    if isinstance(val, str):
        s = val.strip()
        if not s:
            return None
        try:
            return int(s, 16) if s.lower().startswith("0x") else int(s)
        except ValueError:
            return None
    return None


def _normalize_transfer(tr: dict, *, native: bool) -> dict:
    from_a = _norm_addr(tr.get("from"))
    to_a = _norm_addr(tr.get("to"))
    val = tr.get("value")

    if native:
        iv = _coerce_int(val)
        value_out: Any = str(iv) if iv is not None else str(val)
        return {
            "from": from_a,
            "to": to_a,
            "value": value_out,
            "rawContract": {"address": "0xETH"},
            "tokenType": "ETH",
            "isNativeTransfer": True,
        }

    rc = tr.get("rawContract") if isinstance(tr.get("rawContract"), dict) else {}
    addr = _norm_addr(rc.get("address") or tr.get("address"))
    iv = _coerce_int(val)
    value_out = iv if iv is not None else val
    tt = str(tr.get("tokenType") or "ERC20")
    if tt.upper() == "ETH":
        tt = "ERC20"
    return {
        "from": from_a,
        "to": to_a,
        "value": value_out,
        "rawContract": {"address": addr},
        "tokenType": tt,
        "isNativeTransfer": False,
    }


def normalize_token_transfers(
    transfers: Any,
    *,
    tx_value: Any = None,
    tx_from: Any = None,
    tx_to: Any = None,
) -> List[dict]:
    """Reorder native ETH first and apply merged-dataset transfer field shapes."""
    if not transfers or not isinstance(transfers, list):
        transfers = []

    native: List[dict] = []
    other: List[dict] = []
    for tr in transfers:
        if not isinstance(tr, dict):
            continue
        if _is_native_transfer(tr):
            native.append(_normalize_transfer(tr, native=True))
        else:
            other.append(_normalize_transfer(tr, native=False))

    # Synthesize native row from tx.value when RPC appended it separately or omitted it.
    tx_val = _coerce_int(tx_value) or 0
    tx_to_n = _norm_addr(tx_to)
    tx_from_n = _norm_addr(tx_from)
    if tx_val > 0 and tx_to_n:
        already = any(
            _coerce_int(n.get("value")) == tx_val
            and _norm_addr(n.get("to")) == tx_to_n
            for n in native
        )
        if not already:
            native.insert(
                0,
                {
                    "from": tx_from_n,
                    "to": tx_to_n,
                    "value": str(tx_val),
                    "rawContract": {"address": "0xETH"},
                    "tokenType": "ETH",
                    "isNativeTransfer": True,
                },
            )

    return native + other


def _block_numbers(window: dict) -> Set[int]:
    out: Set[int] = set()
    for tx in window.get("transactions") or []:
        if not isinstance(tx, dict):
            continue
        bn = tx.get("blockNumber")
        if bn is None:
            bn = tx.get("block_number")
        try:
            if bn is not None:
                out.add(int(bn))
        except (TypeError, ValueError):
            pass
    return out


def _fetch_block_timestamp(block_num: int, rpc_url: Optional[str] = None) -> Optional[int]:
    with _BLOCK_TS_LOCK:
        if block_num in _BLOCK_TS_CACHE:
            return _BLOCK_TS_CACHE[block_num]

    try:
        import chain_tool

        rpc = rpc_url
        if not rpc or not str(rpc).startswith("http"):
            rpc = getattr(chain_tool, "RPC_URL_ENV_VAR", None)
            if rpc and not str(rpc).startswith("http"):
                rpc = None
        w3 = chain_tool.connect(rpc)
        result, err = chain_tool._retry_rpc(
            lambda: w3.eth.get_block(block_num, full_transactions=False)
        )
    except (ValueError, OSError):
        return None
    if result is None:
        return None
    ts = getattr(result, "timestamp", None)
    if ts is None and isinstance(result, dict):
        ts = result.get("timestamp")
    try:
        ts_int = int(ts)
    except (TypeError, ValueError):
        return None
    with _BLOCK_TS_LOCK:
        _BLOCK_TS_CACHE[block_num] = ts_int
    return ts_int


def _resolve_timestamps(window: dict, rpc_url: Optional[str] = None) -> Dict[int, int]:
    need: Set[int] = set()
    for tx in window.get("transactions") or []:
        if not isinstance(tx, dict):
            continue
        if tx.get("timestamp") is not None:
            continue
        bn = tx.get("blockNumber") if tx.get("blockNumber") is not None else tx.get("block_number")
        try:
            if bn is not None:
                need.add(int(bn))
        except (TypeError, ValueError):
            pass
    resolved: Dict[int, int] = {}
    for bn in sorted(need):
        ts = _fetch_block_timestamp(bn, rpc_url=rpc_url)
        if ts is not None:
            resolved[bn] = ts
    return resolved


def normalize_tx_for_training_prompt(
    tx: dict,
    *,
    block_timestamps: Optional[Dict[int, int]] = None,
) -> dict:
    """Return a copy of ``tx`` shaped like merged training JSON."""
    if not isinstance(tx, dict):
        return tx
    out = copy.deepcopy(tx)

    transfers = normalize_token_transfers(
        out.get("token_transfers"),
        tx_value=out.get("value"),
        tx_from=out.get("from"),
        tx_to=out.get("to"),
    )
    out["token_transfers"] = transfers

    if out.get("timestamp") is None and block_timestamps:
        bn = out.get("blockNumber") if out.get("blockNumber") is not None else out.get("block_number")
        try:
            bn_i = int(bn) if bn is not None else None
        except (TypeError, ValueError):
            bn_i = None
        if bn_i is not None and bn_i in block_timestamps:
            out["timestamp"] = block_timestamps[bn_i]

    # NOTE: previously this zeroed out["gas"]/out["gasUsed"] whenever a native
    # ETH transfer was present, on the theory that the merged training set uses
    # 0 placeholders for transfer-only legs. Verified false against
    # final_merged_splits_v4: gold attack legs (e.g. L4 w_entry204915 attacker)
    # carry real receipt gas AND a native ETH transfer, byte-identical to what
    # the replay RPC returns. Zeroing therefore CREATED a mismatch and destroyed
    # the gas-magnitude signal L7 and the attacker/failed-victim gas asymmetry
    # L3/L4 depend on. Pass real receipt gas through unchanged; only fill a
    # genuinely missing field with the 0 placeholder.
    if out.get("gas") in (None, ""):
        out["gas"] = 0
    if out.get("gasUsed") in (None, ""):
        out["gasUsed"] = 0

    return out


def normalize_window_for_training_prompt(
    window: dict,
    *,
    rpc_url: Optional[str] = None,
    enrich_missing_transfers: bool = True,
    resolve_timestamps: bool = True,
) -> dict:
    """Deep-copy ``window`` with every transaction normalized for prompt build.

    ``resolve_timestamps=False`` skips the per-block ``eth_getBlock`` fetch used
    to backfill missing tx timestamps — required for a genuinely RPC-free
    ``--classify-only`` replay (the tip cache carries no timestamps, so this
    otherwise fires thousands of blocking RPC calls). The prompt then simply
    omits ``timestamp`` on those txs, matching pre-parity replay behaviour.
    """
    if not isinstance(window, dict):
        return window
    out = copy.deepcopy(window)
    txs = out.get("transactions") or []

    if enrich_missing_transfers:
        import chain_tool

        rpc = rpc_url
        if not rpc or not str(rpc).startswith("http"):
            rpc = getattr(chain_tool, "RPC_URL_ENV_VAR", None)
            if rpc and not str(rpc).startswith("http"):
                rpc = None

        enriched: List[dict] = []
        for tx in txs:
            if not isinstance(tx, dict):
                continue
            t = dict(tx)
            if rpc and t.get("hash") and not t.get("token_transfers"):
                try:
                    body = chain_tool.enrich_transaction_from_body(t, rpc_url=rpc)
                    if body:
                        t = body
                except (ValueError, OSError):
                    pass
            enriched.append(t)
        out["transactions"] = enriched
        txs = enriched

    block_ts = _resolve_timestamps(out, rpc_url=rpc_url) if resolve_timestamps else {}
    out["transactions"] = [
        normalize_tx_for_training_prompt(t, block_timestamps=block_ts)
        for t in txs
        if isinstance(t, dict)
    ]
    return out


if __name__ == "__main__":
    sample = {
        "transactions": [
            {
                "hash": "0xabc",
                "from": "0xAAA",
                "to": "0xBBB",
                "value": 100,
                "gas": 999,
                "gasUsed": 888,
                "timestamp": 123,
                "blockNumber": 1,
                "token_transfers": [
                    {
                        "from": "0xaaa",
                        "to": "0xbbb",
                        "value": 50,
                        "rawContract": {"address": "0xtoken"},
                        "tokenType": "ERC20",
                    },
                    {
                        "from": "0xAAA",
                        "to": "0xBBB",
                        "value": 100,
                        "rawContract": {"address": "0xETH"},
                        "tokenType": "ETH",
                        "isNativeTransfer": True,
                    },
                ],
            }
        ]
    }
    norm = normalize_window_for_training_prompt(sample, enrich_missing_transfers=False)
    tt = norm["transactions"][0]["token_transfers"]
    assert tt[0]["tokenType"] == "ETH" and tt[0]["value"] == "100"
    assert tt[1]["isNativeTransfer"] is False
    assert norm["transactions"][0]["gas"] == 0
    print("prompt_parity self-check OK")
