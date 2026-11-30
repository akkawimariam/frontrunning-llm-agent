"""
Enrich dataset entries with missing token_transfers in attacker_details,
victim_details, and profits_details.

Default mode (--token-transfers-only, on by default):
  - Loads the final labeled dataset from 0- Datasets/
  - For every entry, checks attacker_details, victim_details, profits_details
  - Fetches receipt logs via RPC ONLY when token_transfers is empty or incomplete
  - Skips legs that already have valid token_transfers (no redundant RPC calls)

Optional --full-enrichment restores the legacy behavior: fill all missing tx/receipt
fields (to, from, status, etc.) and attacker_transactions token_transfers too.
"""
import sys as _sys, pathlib as _pl  # repository bootstrap: put paths.py and all section folders on sys.path
_sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / 'paths.py').exists())))
import paths as _paths; _paths.add_to_sys_path()

import json
import os
import sys
import threading
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Dict, List, Optional, Any, Tuple

from web3 import Web3
from web3.middleware import ExtraDataToPOAMiddleware

# Google Blockchain RPC (replace YOUR_KEY with your API key)
DEFAULT_RPC_URL = __import__("paths").rpc_url(required=False)   # ETH_RPC_URL

SCRIPT_DIR = str(__import__('paths').DATASET)
DATASETS_DIR = str(__import__('paths').DATASET)          # input: dataset2 of Torres et al. + enrichment output
DEFAULT_INPUT = os.path.join(
    DATASETS_DIR, "final_labeled_enriched_dataset_4_with_details_normal_fixed.json"
)
DEFAULT_OUTPUT = os.path.join(
    DATASETS_DIR, "final_labeled_enriched_dataset_4_with_token_transfers.json"
)
# OPTIMIZED CONFIGURATION for Google Cloud Blockchain RPC
REQUESTS_PER_SECOND = 80    # Increased from 40 (leave 20% headroom below 100 limit)
MAX_TX_CACHE_SIZE = 20000   # Increased from 500 - critical for 200k entries
MAX_RECEIPT_CACHE_SIZE = 20000
MAX_WORKERS = 16             # Increased from 4 (more I/O concurrency)
BATCH_SIZE = 100            # Increased from 50
RETRY_ATTEMPTS = 4
RETRY_BASE_DELAY_SEC = 1.0  # Reduced from 2.0 (Google has better uptime)
RETRY_MAX_DELAY_SEC = 30.0

# Fields we can fill from eth_getTransactionByHash
FIELDS_FROM_TX = ["from", "to", "blockNumber",  "hash", "gas", "gasPrice", "input", "nonce", "transactionIndex", "value"]
# Fields we can fill from eth_getTransactionReceipt
FIELDS_FROM_RECEIPT = ["token_transfers", "status"]

# Event topic hashes for token transfer parsing (ERC20/721/1155)
ERC20_TRANSFER_TOPIC = "0xddf252ad1be2c89b69c2b068fc378daa952ba7f163c4a11628f55a4df523b3ef"
ERC721_TRANSFER_TOPIC = ERC20_TRANSFER_TOPIC
ERC1155_SINGLE_TOPIC = "0xc3d58168c5ae7397731d063d5bbf3d657706970af3751f3f69f12bcc892d01db"
ERC1155_BATCH_TOPIC = "0x4a39dc06d4c0dbc64b70af90fd698a233a518aa5d07e595a9738d51b3ff8034"


def is_empty_field(value) -> bool:
    if value is None:
        return True
    if isinstance(value, str) and value.strip() == "":
        return True
    if isinstance(value, list) and len(value) == 0:
        return True
    return False


def token_transfers_needs_retrieval(transfers: Any) -> bool:
    """
    True if token_transfers is empty, or non-empty but any transfer has
    empty from, to, or rawContract.address, OR (BUGFIX) if the list
    contains ONLY synthetic native-ETH entries (isNativeTransfer=True)
    with no real ERC20/721/1155 transfer from receipt logs.

    Root cause this fixes: _append_native_eth_if_present() adds a synthetic
    {"tokenType": "ETH", "isNativeTransfer": True, ...} entry whenever a
    transaction has value > 0, regardless of whether the REAL receipt logs
    were ever fetched. That synthetic entry has valid from/to/rawContract
    fields, so this function previously returned False (\"already has valid
    transfers\") the moment a prior pass appended it -- permanently
    skipping the actual eth_getTransactionReceipt call for that leg on all
    subsequent runs. Confirmed via diagnostic: affected entries showed
    gasUsed=0 (a receipt-only field), proving get_receipt() was never
    actually invoked for them despite token_transfers appearing "non-empty".
    """
    if transfers is None or not isinstance(transfers, list):
        return True
    if len(transfers) == 0:
        return True

    has_real_transfer = False
    for t in transfers:
        if not isinstance(t, dict):
            continue
        if t.get("isNativeTransfer") is True:
            continue  # synthetic entry -- does not count as "real" retrieval
        if is_empty_field(t.get("from")):
            return True
        if is_empty_field(t.get("to")):
            return True
        raw = t.get("rawContract")
        addr = raw.get("address") if isinstance(raw, dict) else None
        if is_empty_field(addr):
            return True
        has_real_transfer = True

    if not has_real_transfer:
        # Every entry in the list was synthetic-only (or malformed) --
        # the real receipt logs were never actually fetched. Force retrieval.
        return True

    return False


def _append_native_eth_if_present(transfers_list: List[Dict], tx: Optional[Dict]) -> None:
    """If tx has value > 0 and to, append a synthetic native ETH transfer (same convention as chainstack/google_rpc)."""
    if not tx or not isinstance(transfers_list, list):
        return
    tx_value = _hex_to_int(tx.get("value", 0))
    tx_to = (tx.get("to") or "").strip() if isinstance(tx.get("to"), str) else _to_hex_str(tx.get("to"))
    if tx_value <= 0 or not tx_to:
        return
    tx_from = (tx.get("from") or "").strip() if isinstance(tx.get("from"), str) else _to_hex_str(tx.get("from")) or ""
    transfers_list.append({
        "from": tx_from,
        "to": tx_to,
        "value": tx_value,
        "rawContract": {"address": "0xETH"},
        "tokenType": "ETH",
        "isNativeTransfer": True,
    })


def _hex_to_int(hex_val: Any) -> int:
    """
    BUGFIX: previously only handled int and str inputs. In the installed
    web3.py/hexbytes version, log.get("data", ...) and similar fields
    return HexBytes objects, not str -- these fell through every branch
    silently and returned 0, meaning every extracted ERC20 transfer's
    `value` field was wrong (always 0) even after the topic-matching bug
    was fixed. HexBytes/bytes/bytearray are now handled explicitly via
    int.from_bytes, matching how Ethereum ABI-encodes these values
    (big-endian, unsigned).
    """
    if hex_val is None or hex_val in ("", "0x"):
        return 0
    if isinstance(hex_val, int):
        return hex_val
    if isinstance(hex_val, (bytes, bytearray)):
        return int.from_bytes(hex_val, "big") if hex_val else 0
    if hasattr(hex_val, "hex") and not isinstance(hex_val, str):
        # HexBytes and similar: convert via bytes interpretation, not string parsing
        try:
            return int.from_bytes(bytes(hex_val), "big") if len(hex_val) else 0
        except (TypeError, ValueError):
            pass
    if isinstance(hex_val, str):
        s = hex_val.strip().lower()
        if s.startswith("0x"):
            try:
                return int(s, 16)
            except ValueError:
                return 0
        if s.isdigit():
            return int(s)
    return 0


def _to_hex_str(val: Any) -> Optional[str]:
    """Normalize address/hash to hex string for JSON."""
    if val is None:
        return None
    if isinstance(val, str):
        return val.strip() or None
    if hasattr(val, "hex"):
        return val.hex()
    return str(val) if val != "" else None


def _extract_token_transfers_from_logs(logs: List[Dict], tx_hash: str = "") -> List[Dict]:
    """
    Parse receipt logs to token transfers (ERC20, ERC721, ERC1155).

    ROOT CAUSE FIX: HexBytes.hex() in the installed hexbytes/web3.py version
    returns hex WITHOUT the '0x' prefix (e.g. 'ddf252ad...' not
    '0xddf252ad...'), while ERC20_TRANSFER_TOPIC etc. are defined WITH the
    prefix. The topic0 comparison below previously compared these directly,
    so it silently NEVER matched for ANY log, on ANY transaction, across the
    entire dataset -- every call quietly fell through with zero transfers
    extracted despite the receipt containing real, valid Transfer events.
    This was not caught by the try/except (no exception is raised; the
    comparison simply evaluates to False) and was not caught by "0 errors"
    in the enrichment run, since a function that legitimately finds no
    matching logs is indistinguishable, from the caller's perspective, from
    one that's silently comparing mismatched string formats.

    Fixed by normalizing BOTH the extracted topic and the comparison
    constants to a consistent, prefix-stripped, lowercase form before
    comparing, regardless of which hex representation the installed
    library version happens to produce.
    """
    def _topic_hex(t) -> str:
        """Normalize a topic (HexBytes, bytes, or str) to lowercase hex WITHOUT 0x prefix."""
        if t is None:
            return ""
        if hasattr(t, "hex"):
            h = t.hex()
        elif isinstance(t, (bytes, bytearray)):
            h = t.hex()
        else:
            h = str(t)
        h = h.lower()
        if h.startswith("0x"):
            h = h[2:]
        return h

    erc20_topic_stripped = ERC20_TRANSFER_TOPIC.lower().replace("0x", "", 1)
    erc1155_single_stripped = ERC1155_SINGLE_TOPIC.lower().replace("0x", "", 1)
    erc1155_batch_stripped = ERC1155_BATCH_TOPIC.lower().replace("0x", "", 1)

    transfers = []
    for log in logs or []:
        topics = log.get("topics") or []
        if not topics:
            continue
        try:
            topic0 = _topic_hex(topics[0])
            if topic0 == erc20_topic_stripped:
                # ERC20 and ERC721 share the same Transfer topic; ERC721
                # encodes tokenId as a 3rd indexed topic, ERC20 does not.
                token_type = "ERC721" if len(topics) > 3 else "ERC20"
                t = {
                    "from": "0x" + (_topic_hex(topics[1])[-40:] if len(topics) > 1 else ""),
                    "to": "0x" + (_topic_hex(topics[2])[-40:] if len(topics) > 2 else ""),
                    "rawContract": {"address": (_to_hex_str(log.get("address")) or "").lower()},
                    "tokenType": token_type,
                }
                if token_type == "ERC20":
                    t["value"] = _hex_to_int(log.get("data", "0x0"))
                else:
                    t["tokenId"] = _hex_to_int("0x" + _topic_hex(topics[3]))
                transfers.append(t)
            elif topic0 == erc1155_single_stripped:
                data = log.get("data", "0x")
                data_str = data.hex() if hasattr(data, "hex") else (data[2:] if isinstance(data, str) and data.startswith("0x") else data)
                data_str = data_str.lower().replace("0x", "", 1) if isinstance(data_str, str) else data_str
                if len(data_str) >= 128:
                    token_id = _hex_to_int("0x" + data_str[:64])
                    value = _hex_to_int("0x" + data_str[64:128])
                    transfers.append({
                        "operator": "0x" + (_topic_hex(topics[1])[-40:] if len(topics) > 1 else ""),
                        "from": "0x" + (_topic_hex(topics[2])[-40:] if len(topics) > 2 else ""),
                        "to": "0x" + (_topic_hex(topics[3])[-40:] if len(topics) > 3 else ""),
                        "tokenId": token_id,
                        "value": value,
                        "rawContract": {"address": (_to_hex_str(log.get("address")) or "").lower()},
                        "tokenType": "ERC1155",
                    })
            elif topic0 == erc1155_batch_stripped:
                data = log.get("data", "0x")
                try:
                    data_hex = (data.hex() if hasattr(data, "hex") else data)
                    data_hex = data_hex[2:] if isinstance(data_hex, str) and data_hex.startswith("0x") else data_hex
                    data_bytes = bytes.fromhex(data_hex) if isinstance(data_hex, str) else data
                    if len(data_bytes) >= 64:
                        ids_offset = int.from_bytes(data_bytes[:32], "big")
                        values_offset = int.from_bytes(data_bytes[32:64], "big")
                        if ids_offset + 32 <= len(data_bytes):
                            ids_length = int.from_bytes(data_bytes[ids_offset:ids_offset + 32], "big")
                            if ids_offset + 32 + ids_length * 32 <= len(data_bytes):
                                ids = [int.from_bytes(data_bytes[ids_offset + 32 + i * 32:ids_offset + 64 + i * 32], "big") for i in range(ids_length)]
                            else:
                                ids = []
                        else:
                            ids = []
                        if values_offset + 32 <= len(data_bytes):
                            values_length = int.from_bytes(data_bytes[values_offset:values_offset + 32], "big")
                            if values_offset + 32 + values_length * 32 <= len(data_bytes):
                                values = [int.from_bytes(data_bytes[values_offset + 32 + i * 32:values_offset + 64 + i * 32], "big") for i in range(values_length)]
                            else:
                                values = []
                        else:
                            values = []
                        if not ids or len(ids) != len(values):
                            ids, values = [], []
                        op = "0x" + (_topic_hex(topics[1])[-40:] if len(topics) > 1 else "")
                        fr = "0x" + (_topic_hex(topics[2])[-40:] if len(topics) > 2 else "")
                        to = "0x" + (_topic_hex(topics[3])[-40:] if len(topics) > 3 else "")
                        addr = (_to_hex_str(log.get("address")) or "").lower()
                        for token_id, amount in zip(ids, values):
                            transfers.append({"operator": op, "from": fr, "to": to, "tokenId": token_id, "value": amount, "rawContract": {"address": addr}, "tokenType": "ERC1155"})
                except Exception:
                    pass
        except Exception:
            pass
    return transfers


def details_needs_any_enrichment(details: Dict, fields_tx: List[str] = FIELDS_FROM_TX, fields_receipt: List[str] = FIELDS_FROM_RECEIPT) -> bool:
    """True if any of the enrichable fields is missing or empty in details."""
    if not isinstance(details, dict):
        return False
    for key in fields_tx + fields_receipt:
        if is_empty_field(details.get(key)):
            return True
    return False


def has_empty_normal_transactions(entry: Dict) -> bool:
    """Return True if entry has missing or empty normal_transactions (matches normal_txn_review 'problematic')."""
    nt = entry.get("normal_transactions")
    if nt is None:
        return True
    if not isinstance(nt, list):
        return True
    return len(nt) == 0


def _get_hash_from_details(details: Dict, entry: Dict, kind: str) -> Optional[str]:
    """Resolve tx hash from details or entry. kind in ('victim','attacker','profit')."""
    h = details.get("hash") if isinstance(details, dict) else None
    if is_empty_field(h):
        if kind == "victim":
            h = entry.get("victimTx")
        elif kind == "attacker":
            h = entry.get("attackTx") or entry.get("attackerTx")
        else:
            h = entry.get("profitTx")
    return (h or "").strip() or None if isinstance(h, str) else None


def _attacker_transactions_needs_token_transfers(entry: Dict) -> bool:
    """True if any tx in attacker_transactions has a hash and needs token_transfers retrieval."""
    at_list = entry.get("attacker_transactions")
    if not at_list or not isinstance(at_list, list):
        return False
    for tx in at_list:
        if not isinstance(tx, dict):
            continue
        h = (tx.get("hash") or "").strip() or None
        if not h:
            continue
        if token_transfers_needs_retrieval(tx.get("token_transfers")):
            return True
    return False


def _detail_dict(raw: Any) -> Optional[Dict]:
    """Normalize attacker_details / victim_details (dict or single-element list)."""
    if raw is None or raw == []:
        return None
    if isinstance(raw, list):
        return raw[0] if raw and isinstance(raw[0], dict) else None
    return raw if isinstance(raw, dict) else None


def _profit_detail_items(entry: Dict) -> List[Dict]:
    pd = entry.get("profits_details", entry.get("profit_details"))
    if pd is None or pd == []:
        return []
    if isinstance(pd, dict):
        return [pd]
    if isinstance(pd, list):
        return [item for item in pd if isinstance(item, dict) and item]
    return []


def entry_needs_token_transfers(entry: Dict) -> bool:
    """True if any attacker/victim/profit detail leg needs token_transfers retrieval."""
    vd = _detail_dict(entry.get("victim_details"))
    if vd and _get_hash_from_details(vd, entry, "victim"):
        if token_transfers_needs_retrieval(vd.get("token_transfers")):
            return True

    ad = _detail_dict(entry.get("attacker_details"))
    if ad and _get_hash_from_details(ad, entry, "attacker"):
        if token_transfers_needs_retrieval(ad.get("token_transfers")):
            return True

    for item in _profit_detail_items(entry):
        if _get_hash_from_details(item, entry, "profit"):
            if token_transfers_needs_retrieval(item.get("token_transfers")):
                return True

    return False


def count_token_transfer_gaps(entries: List[Dict]) -> Dict[str, int]:
    """Count how many detail legs have empty/incomplete token_transfers."""
    counts = {
        "attacker_details": 0,
        "victim_details": 0,
        "profits_details": 0,
        "entries_with_any_gap": 0,
    }
    for entry in entries:
        any_gap = False
        vd = _detail_dict(entry.get("victim_details"))
        if vd and _get_hash_from_details(vd, entry, "victim"):
            if token_transfers_needs_retrieval(vd.get("token_transfers")):
                counts["victim_details"] += 1
                any_gap = True
        ad = _detail_dict(entry.get("attacker_details"))
        if ad and _get_hash_from_details(ad, entry, "attacker"):
            if token_transfers_needs_retrieval(ad.get("token_transfers")):
                counts["attacker_details"] += 1
                any_gap = True
        for item in _profit_detail_items(entry):
            if _get_hash_from_details(item, entry, "profit"):
                if token_transfers_needs_retrieval(item.get("token_transfers")):
                    counts["profits_details"] += 1
                    any_gap = True
        if any_gap:
            counts["entries_with_any_gap"] += 1
    return counts


def count_token_transfer_stats(entries: List[Dict]) -> Dict[str, int]:
    """Per-leg empty vs non-empty token_transfers (len==0), for legs with a resolvable hash."""
    stats = {
        "entries": len(entries),
        "attacker_empty": 0,
        "attacker_nonempty": 0,
        "attacker_no_hash": 0,
        "victim_empty": 0,
        "victim_nonempty": 0,
        "victim_no_hash": 0,
        "profits_empty": 0,
        "profits_nonempty": 0,
        "profits_no_hash": 0,
        "all_three_empty": 0,
        "all_three_nonempty": 0,
    }
    for entry in entries:
        vd = _detail_dict(entry.get("victim_details"))
        ad = _detail_dict(entry.get("attacker_details"))
        profit_items = _profit_detail_items(entry)

        a_empty = v_empty = p_empty = None
        a_ok = v_ok = p_ok = False

        if ad and _get_hash_from_details(ad, entry, "attacker"):
            a_ok = True
            if len(ad.get("token_transfers") or []) == 0:
                stats["attacker_empty"] += 1
                a_empty = True
            else:
                stats["attacker_nonempty"] += 1
                a_empty = False
        else:
            stats["attacker_no_hash"] += 1

        if vd and _get_hash_from_details(vd, entry, "victim"):
            v_ok = True
            if len(vd.get("token_transfers") or []) == 0:
                stats["victim_empty"] += 1
                v_empty = True
            else:
                stats["victim_nonempty"] += 1
                v_empty = False
        else:
            stats["victim_no_hash"] += 1

        p_has_hash = False
        p_all_empty = True
        for item in profit_items:
            if _get_hash_from_details(item, entry, "profit"):
                p_has_hash = True
                if len(item.get("token_transfers") or []) == 0:
                    stats["profits_empty"] += 1
                else:
                    stats["profits_nonempty"] += 1
                    p_all_empty = False
        if not profit_items:
            stats["profits_no_hash"] += 1
        elif not p_has_hash:
            stats["profits_no_hash"] += 1
        else:
            p_ok = True
            p_empty = p_all_empty

        if a_ok and v_ok and p_ok:
            if a_empty and v_empty and p_empty:
                stats["all_three_empty"] += 1
            if not a_empty and not v_empty and not p_empty:
                stats["all_three_nonempty"] += 1

    return stats


def print_token_transfer_stats(title: str, stats: Dict[str, int]) -> None:
    n = stats["entries"] or 1
    print(f"\n{'=' * 70}")
    print(title)
    print(f"{'=' * 70}")
    print(f"  entries in scope: {stats['entries']}")
    print(f"  attacker_details  EMPTY: {stats['attacker_empty']:>7}  NONEMPTY: {stats['attacker_nonempty']:>7}  (no hash: {stats['attacker_no_hash']})")
    print(f"  victim_details    EMPTY: {stats['victim_empty']:>7}  NONEMPTY: {stats['victim_nonempty']:>7}  (no hash: {stats['victim_no_hash']})")
    print(f"  profits_details   EMPTY: {stats['profits_empty']:>7}  NONEMPTY: {stats['profits_nonempty']:>7}  (no hash: {stats['profits_no_hash']})")
    print(f"  all three empty:   {stats['all_three_empty']:>7} ({stats['all_three_empty']/n*100:.2f}%)")
    print(f"  all three nonempty:{stats['all_three_nonempty']:>7} ({stats['all_three_nonempty']/n*100:.2f}%)")


def entry_needs_enrichment(entry: Dict, only_if_empty_normal_txn: bool = False) -> bool:
    """Return True if entry has at least one detail (victim/attacker/profits) with any enrichable field missing/empty and a resolvable hash,
    or any attacker_transaction needs token_transfers. Enrichable fields: to, from, token_transfers, blockNumber, gas, gasPrice, input, nonce, transactionIndex, value, status."""
    def _ok() -> bool:
        return not only_if_empty_normal_txn or has_empty_normal_transactions(entry)

    # victim_details (can be dict or list with one element)
    vd = entry.get("victim_details", {})
    if isinstance(vd, list):
        vd = vd[0] if vd else {}
    if isinstance(vd, dict) and vd and (_get_hash_from_details(vd, entry, "victim")) and _ok():
        if details_needs_any_enrichment(vd) or token_transfers_needs_retrieval(vd.get("token_transfers")):
            return True
    # attacker_details
    ad = entry.get("attacker_details", {})
    if isinstance(ad, list):
        ad = ad[0] if ad else {}
    if isinstance(ad, dict) and ad and _get_hash_from_details(ad, entry, "attacker") and _ok():
        if details_needs_any_enrichment(ad) or token_transfers_needs_retrieval(ad.get("token_transfers")):
            return True
    # profits_details (dict or list)
    pd = entry.get("profits_details", entry.get("profit_details", {}))
    if isinstance(pd, dict) and pd and _get_hash_from_details(pd, entry, "profit") and _ok():
        if details_needs_any_enrichment(pd) or token_transfers_needs_retrieval(pd.get("token_transfers")):
            return True
    elif isinstance(pd, list):
        for item in pd:
            if isinstance(item, dict) and item and _get_hash_from_details(item, entry, "profit") and _ok():
                if details_needs_any_enrichment(item) or token_transfers_needs_retrieval(item.get("token_transfers")):
                    return True
    # attacker_transactions: any tx needs token_transfers
    if _attacker_transactions_needs_token_transfers(entry) and _ok():
        return True
    return False


class RateLimiter:
    def __init__(self, requests_per_second: float = REQUESTS_PER_SECOND):
        self._lock = threading.Lock()
        self._last_request = 0.0
        self._min_interval = 1.0 / requests_per_second

    def wait(self):
        with self._lock:
            elapsed = time.time() - self._last_request
            wait_time = max(self._min_interval - elapsed, 0)
            if wait_time > 0:
                time.sleep(wait_time)
            self._last_request = time.time()


# Last RPC failure message (best-effort; prefer _retry_rpc_ex in new code)
_last_rpc_error_lock = threading.Lock()
_last_rpc_error: Optional[str] = None

# Substrings that usually mean quota / rate-limit exhaustion (Google, HTTP, JSON-RPC)
_QUOTA_OR_RATE_LIMIT_MARKERS = (
    "429",
    "quota",
    "rate limit",
    "rate_limit",
    "ratelimit",
    "too many requests",
    "resource_exhausted",
    "resource exhausted",
    "daily limit",
    "exceeded your",
    "exceeded the",
    "usage limit",
    "billing",
    "permission_denied",
    "api key not valid",
    "api_key_invalid",
)


def format_rpc_error(exc: BaseException) -> str:
    """Human-readable one-line error (type + message)."""
    return f"{type(exc).__name__}: {exc}"


def is_quota_or_rate_limit_error(msg: Optional[str]) -> bool:
    """True if the error text looks like quota / 429 / daily limit."""
    if not msg:
        return False
    lower = msg.lower()
    return any(m in lower for m in _QUOTA_OR_RATE_LIMIT_MARKERS)


def get_last_rpc_error() -> Optional[str]:
    with _last_rpc_error_lock:
        return _last_rpc_error


def _retry_rpc_ex(func, *args, **kwargs) -> Tuple[Any, Optional[str]]:
    """
    Like _retry_rpc, but also returns the last error string on failure.
    Returns (result, None) on success, or (None, error_message) after all retries.
    """
    global _last_rpc_error
    last_exc: Optional[BaseException] = None
    delay = RETRY_BASE_DELAY_SEC
    for attempt in range(RETRY_ATTEMPTS):
        try:
            result = func(*args, **kwargs)
            with _last_rpc_error_lock:
                _last_rpc_error = None
            return result, None
        except Exception as e:
            last_exc = e
            err_msg = format_rpc_error(e)
            with _last_rpc_error_lock:
                _last_rpc_error = err_msg
            if attempt == RETRY_ATTEMPTS - 1:
                break
            time.sleep(min(delay, RETRY_MAX_DELAY_SEC))
            delay = min(delay * 2, RETRY_MAX_DELAY_SEC)
    return None, (format_rpc_error(last_exc) if last_exc is not None else "unknown RPC error")


def _retry_rpc(func, *args, **kwargs):
    """Call func(*args, **kwargs) with exponential backoff on failure. Returns result or None after all retries."""
    result, _err = _retry_rpc_ex(func, *args, **kwargs)
    return result


def _normalize_tx_for_details(tx: Any) -> Dict:
    """Build a dict with FIELDS_FROM_TX from Web3 tx, normalized for JSON (hex strings, ints)."""
    out = {}
    if tx is None:
        return out
    for key in FIELDS_FROM_TX:
        val = getattr(tx, key, None) or (tx.get(key) if isinstance(tx, dict) else None)
        if val is None:
            out[key] = None
            continue
        if key in ("from", "to", "hash", "input"):
            out[key] = _to_hex_str(val)
        elif key in ("blockNumber", "gas", "nonce", "transactionIndex"):
            out[key] = _hex_to_int(val) if not isinstance(val, int) else val
        elif key in ("gasPrice", "value"):
            # Keep as int or hex string; many datasets use hex for large numbers
            if isinstance(val, int):
                out[key] = val
            else:
                out[key] = _hex_to_int(val)
        else:
            out[key] = val
    return out


class RPCDetailsEnricher:
    """Fetches tx and receipt by hash via RPC and fills missing/empty fields in details."""

    def __init__(self, rpc_url: str, rate_limiter: Optional[RateLimiter] = None):
        self.w3 = Web3(Web3.HTTPProvider(rpc_url))
        try:
            self.w3.middleware_onion.inject(ExtraDataToPOAMiddleware, layer=0)
        except Exception:
            pass
        self._rate_limiter = rate_limiter
        self._tx_cache: OrderedDict = OrderedDict()
        self._receipt_cache: OrderedDict = OrderedDict()

    def _wait(self):
        if self._rate_limiter:
            self._rate_limiter.wait()

    def get_transaction(self, tx_hash: str) -> Optional[Dict]:
        tx_hash = (tx_hash or "").strip()
        if not tx_hash:
            return None
        if tx_hash in self._tx_cache:
            self._tx_cache.move_to_end(tx_hash)
            return self._tx_cache[tx_hash]
        self._wait()

        def _do():
            tx = self.w3.eth.get_transaction(tx_hash)
            return _normalize_tx_for_details(tx) if tx else None

        out = _retry_rpc(_do)
        if out is None:
            return None
        self._tx_cache[tx_hash] = out
        while len(self._tx_cache) > MAX_TX_CACHE_SIZE:
            self._tx_cache.popitem(last=False)
        return out

    def get_receipt(self, tx_hash: str) -> Optional[Dict]:
        tx_hash = (tx_hash or "").strip()
        if not tx_hash:
            return None
        if tx_hash in self._receipt_cache:
            self._receipt_cache.move_to_end(tx_hash)
            return self._receipt_cache[tx_hash]
        self._wait()

        def _do():
            receipt = self.w3.eth.get_transaction_receipt(tx_hash)
            if receipt is None:
                return None
            logs = getattr(receipt, "logs", None) or (receipt.get("logs") if isinstance(receipt, dict) else None)
            status = getattr(receipt, "status", None) or (receipt.get("status") if isinstance(receipt, dict) else None)
            if status is not None and hasattr(status, "hex"):
                status = _hex_to_int(status)
            return {"logs": list(logs) if logs else [], "status": status}

        out = _retry_rpc(_do)
        if out is None:
            return None
        self._receipt_cache[tx_hash] = out
        while len(self._receipt_cache) > MAX_RECEIPT_CACHE_SIZE:
            self._receipt_cache.popitem(last=False)
        return out

    def needs_enrichment(self, details: Dict, key: str) -> bool:
        return isinstance(details, dict) and is_empty_field(details.get(key))

    def get_hash_for_victim(self, entry: Dict, details: Dict) -> Optional[str]:
        return _get_hash_from_details(details, entry, "victim")

    def get_hash_for_attacker(self, entry: Dict, details: Dict) -> Optional[str]:
        return _get_hash_from_details(details, entry, "attacker")

    def get_hash_for_profit(self, entry: Dict, detail_item: Dict) -> Optional[str]:
        return _get_hash_from_details(detail_item, entry, "profit")

    def enrich_details(self, details: Dict, tx_hash: Optional[str], token_transfers_only: bool = False) -> Tuple[bool, bool]:
        """Fill missing fields from RPC. Returns (updated, became_nonempty_token_transfers)."""
        if not isinstance(details, dict) or not tx_hash:
            return False, False
        updated = False
        became_nonempty = False
        tx = None
        needs_token_transfers = token_transfers_needs_retrieval(details.get("token_transfers"))
        was_empty = len(details.get("token_transfers") or []) == 0

        if not token_transfers_only:
            tx = self.get_transaction(tx_hash)
            if tx:
                for key in FIELDS_FROM_TX:
                    if self.needs_enrichment(details, key) and key in tx and tx[key] is not None:
                        details[key] = tx[key]
                        updated = True
            needs_status = self.needs_enrichment(details, "status")
        else:
            needs_status = False
            if not needs_token_transfers:
                return False, False

        if needs_token_transfers or needs_status:
            receipt = self.get_receipt(tx_hash)
            if receipt:
                if needs_token_transfers:
                    logs = receipt.get("logs") or []
                    details["token_transfers"] = _extract_token_transfers_from_logs(logs, tx_hash)
                    if tx is None:
                        tx = self.get_transaction(tx_hash)
                    _append_native_eth_if_present(details["token_transfers"], tx)
                    updated = True
                    if was_empty and len(details.get("token_transfers") or []) > 0:
                        became_nonempty = True
                if needs_status and receipt.get("status") is not None:
                    details["status"] = receipt["status"]
                    updated = True
        return updated, became_nonempty

    def enrich_entry(self, entry: Dict, token_transfers_only: bool = False) -> Tuple[bool, int]:
        """Enrich victim_details, attacker_details, profits_details.
        Returns (changed, nonempty_legs_filled_this_entry)."""
        changed = False
        nonempty_legs = 0

        def _apply(details: Dict, tx_hash: str, needs: bool) -> None:
            nonlocal changed, nonempty_legs
            if not needs:
                return
            ok, nonempty = self.enrich_details(details, tx_hash, token_transfers_only=token_transfers_only)
            if ok:
                changed = True
            if nonempty:
                nonempty_legs += 1

        vd_raw = entry.get("victim_details")
        if vd_raw is not None and vd_raw != []:
            vd = vd_raw[0] if isinstance(vd_raw, list) else vd_raw
            if isinstance(vd, dict) and vd:
                h = self.get_hash_for_victim(entry, vd)
                if h:
                    if token_transfers_only:
                        needs = token_transfers_needs_retrieval(vd.get("token_transfers"))
                    else:
                        needs = details_needs_any_enrichment(vd) or token_transfers_needs_retrieval(vd.get("token_transfers"))
                    _apply(vd, h, needs)

        ad_raw = entry.get("attacker_details")
        if ad_raw is not None and ad_raw != []:
            ad = ad_raw[0] if isinstance(ad_raw, list) else ad_raw
            if isinstance(ad, dict) and ad:
                h = self.get_hash_for_attacker(entry, ad)
                if h:
                    if token_transfers_only:
                        needs = token_transfers_needs_retrieval(ad.get("token_transfers"))
                    else:
                        needs = details_needs_any_enrichment(ad) or token_transfers_needs_retrieval(ad.get("token_transfers"))
                    _apply(ad, h, needs)

        pd = entry.get("profits_details", entry.get("profit_details", {}))
        if pd is not None and pd != []:
            if isinstance(pd, dict) and pd:
                h = self.get_hash_for_profit(entry, pd)
                if h:
                    if token_transfers_only:
                        needs = token_transfers_needs_retrieval(pd.get("token_transfers"))
                    else:
                        needs = details_needs_any_enrichment(pd) or token_transfers_needs_retrieval(pd.get("token_transfers"))
                    _apply(pd, h, needs)
            elif isinstance(pd, list):
                for item in pd:
                    if isinstance(item, dict) and item:
                        h = self.get_hash_for_profit(entry, item)
                        if h:
                            if token_transfers_only:
                                needs = token_transfers_needs_retrieval(item.get("token_transfers"))
                            else:
                                needs = details_needs_any_enrichment(item) or token_transfers_needs_retrieval(item.get("token_transfers"))
                            _apply(item, h, needs)

        if token_transfers_only:
            return changed, nonempty_legs

        # attacker_transactions: legacy full-enrichment path only
        at_list = entry.get("attacker_transactions")
        if isinstance(at_list, list):
            for tx in at_list:
                if not isinstance(tx, dict):
                    continue
                h = (tx.get("hash") or "").strip() or None
                if not h or not token_transfers_needs_retrieval(tx.get("token_transfers")):
                    continue
                receipt = self.get_receipt(h)
                if receipt:
                    logs = receipt.get("logs") or []
                    was_empty = len(tx.get("token_transfers") or []) == 0
                    tx["token_transfers"] = _extract_token_transfers_from_logs(logs, h)
                    full_tx = self.get_transaction(h)
                    _append_native_eth_if_present(tx["token_transfers"], full_tx)
                    changed = True
                    if was_empty and len(tx.get("token_transfers") or []) > 0:
                        nonempty_legs += 1

        return changed, nonempty_legs

def _process_batch(
    batch_entries: List[Dict],
    enricher: RPCDetailsEnricher,
    token_transfers_only: bool = False,
) -> Tuple[int, int, int, int, int]:
    """Process a batch; returns (updated, errors, batch_len, nonempty_entries, nonempty_legs)."""
    updated, errors = 0, 0
    nonempty_entries = 0
    nonempty_legs = 0
    for entry in batch_entries:
        try:
            changed, legs = enricher.enrich_entry(entry, token_transfers_only=token_transfers_only)
            if changed:
                updated += 1
            if legs > 0:
                nonempty_entries += 1
                nonempty_legs += legs
        except Exception:
            errors += 1
    return updated, errors, len(batch_entries), nonempty_entries, nonempty_legs


def main():
    import argparse
    p = argparse.ArgumentParser(
        description="Retrieve token_transfers for attacker/victim/profits details via RPC "
        "(default: final labeled dataset, empty token_transfers only)"
    )
    p.add_argument("input_json", nargs="?", default=DEFAULT_INPUT, help=f"Input dataset JSON (default: {DEFAULT_INPUT})")
    p.add_argument("output_json", nargs="?", default=DEFAULT_OUTPUT, help=f"Output JSON (default: {DEFAULT_OUTPUT})")
    p.add_argument("--rpc-url", default=DEFAULT_RPC_URL,
                   help="Ethereum RPC URL (default: Google Blockchain RPC; replace YOUR_KEY in code or pass explicitly)")
    p.add_argument("--entries-key", default=None,
                   help="If set, input is like {entries_key: [...]}; else expect a JSON array at top level")
    p.add_argument("--full-enrichment", action="store_true",
                   help="Legacy mode: fill all missing tx/receipt fields and attacker_transactions too "
                   "(default is token_transfers-only for attacker/victim/profits details)")
    p.add_argument("--no-threading", action="store_true", help="Disable parallel processing (sequential)")
    p.add_argument("--max-workers", type=int, default=MAX_WORKERS,
                   help=f"Number of worker threads when threading is enabled (default: {MAX_WORKERS})")
    p.add_argument("--batch-size", type=int, default=BATCH_SIZE,
                   help=f"Entries per batch per worker (default: {BATCH_SIZE})")
    p.add_argument("--only-empty-normal-txn", action="store_true",
                   help="Only enrich entries that have empty/missing normal_transactions")
    p.add_argument("--only-label-0", action="store_true",
                   help="Only process entries with label 0")
    p.add_argument("--only-label-1", action="store_true",
                   help="Only process entries with label 1")
    p.add_argument("--sample", type=int, default=0, metavar="N",
                   help="Test mode: process only the first N entries needing work; "
                   "prints before/after empty-token stats (writes sample-only JSON unless output is set)")
    args = p.parse_args()

    token_transfers_only = not args.full_enrichment

    with open(args.input_json, "r", encoding="utf-8") as f:
        data = json.load(f)

    if args.entries_key:
        entries = data.get(args.entries_key, [])
    else:
        entries = data if isinstance(data, list) else []

    if "YOUR_KEY" in (args.rpc_url or ""):
        print("Warning: Replace YOUR_KEY in DEFAULT_RPC_URL (top of script) or pass --rpc-url with your Google API key.", file=sys.stderr)

    # Optional label filter: only these labels (regardless of normal_txn when --only-label-0/1)
    if args.only_label_0 and args.only_label_1:
        selected_labels = {0, 1}
    elif args.only_label_0:
        selected_labels = {0}
    elif args.only_label_1:
        selected_labels = {1}
    else:
        selected_labels = None  # all labels

    # Filter to entries that need work (updates apply in place on the full list)
    def _include_entry(e: Dict) -> bool:
        if token_transfers_only:
            if not entry_needs_token_transfers(e):
                return False
        elif not entry_needs_enrichment(e, only_if_empty_normal_txn=args.only_empty_normal_txn):
            return False
        if selected_labels is not None and e.get("label") not in selected_labels:
            return False
        if args.only_empty_normal_txn and not has_empty_normal_transactions(e):
            return False
        return True

    problematic = [e for e in entries if _include_entry(e)]
    sample_mode = bool(args.sample and args.sample > 0)
    if sample_mode:
        problematic = problematic[: args.sample]
        if args.output_json == DEFAULT_OUTPUT:
            args.output_json = os.path.join(
                DATASETS_DIR, f"token_transfers_sample_{len(problematic) or args.sample}.json"
            )
        print(f"Sample mode: processing first {len(problematic)} entries only.")
    total_entries = len(entries)
    total_problematic = len(problematic)
    before_stats = count_token_transfer_stats(problematic) if problematic else None
    gap_counts = count_token_transfer_gaps(entries) if token_transfers_only else None
    scope_parts = []
    if token_transfers_only:
        scope_parts.append("token_transfers only (attacker/victim/profits)")
    else:
        scope_parts.append("full enrichment")
    if args.only_empty_normal_txn:
        scope_parts.append("only empty normal_transactions")
    if selected_labels is not None:
        scope_parts.append(f"labels {sorted(selected_labels)} only")
    scope_str = " (" + "; ".join(scope_parts) + ")" if scope_parts else ""
    print(f"Input: {args.input_json}")
    print(f"Output: {args.output_json}")
    print(f"Total entries: {total_entries}, entries needing work: {total_problematic}{scope_str}")
    if gap_counts:
        print(
            "Token transfer gaps in full dataset: "
            f"attacker={gap_counts['attacker_details']:,}, "
            f"victim={gap_counts['victim_details']:,}, "
            f"profits={gap_counts['profits_details']:,}, "
            f"entries_with_any_gap={gap_counts['entries_with_any_gap']:,}"
        )
    if before_stats:
        print_token_transfer_stats("BEFORE (processed entries only)", before_stats)

    rate_limiter = RateLimiter(requests_per_second=REQUESTS_PER_SECOND)
    updated_count = 0
    nonempty_entry_count = 0
    nonempty_leg_count = 0
    error_count = 0
    progress_interval = 500

    if args.no_threading or total_problematic == 0:
        enricher = RPCDetailsEnricher(args.rpc_url, rate_limiter=rate_limiter)
        for i, entry in enumerate(problematic):
            try:
                changed, legs = enricher.enrich_entry(entry, token_transfers_only=token_transfers_only)
                if changed:
                    updated_count += 1
                if legs > 0:
                    nonempty_entry_count += 1
                    nonempty_leg_count += legs
            except Exception:
                error_count += 1
            if (i + 1) % progress_interval == 0:
                print(
                    f"Progress: {i + 1}/{total_problematic} | "
                    f"rpc: {updated_count} | nonempty: {nonempty_leg_count} legs "
                    f"({nonempty_entry_count} entries) | errors: {error_count}"
                )
    else:
        enrichers = [
            RPCDetailsEnricher(args.rpc_url, rate_limiter=rate_limiter)
            for _ in range(args.max_workers)
        ]
        batch_size = min(args.batch_size, max(1, total_problematic))
        done = 0
        start_time = time.time()
        print(f"Using {args.max_workers} workers, batch size {batch_size}, rate limit {REQUESTS_PER_SECOND} req/s.")
        with ThreadPoolExecutor(max_workers=args.max_workers) as executor:
            futures = []
            for i in range(0, total_problematic, batch_size):
                batch = problematic[i : i + batch_size]
                enricher = enrichers[i % args.max_workers]
                futures.append(
                    executor.submit(_process_batch, batch, enricher, token_transfers_only)
                )
            done = 0
            for future in as_completed(futures):
                u, e, batch_len, ne, nl = future.result()
                updated_count += u
                error_count += e
                nonempty_entry_count += ne
                nonempty_leg_count += nl
                done += batch_len
                if done % progress_interval < batch_len or done >= total_problematic:
                    elapsed = time.time() - start_time
                    print(
                        f"Progress: {done}/{total_problematic} | "
                        f"rpc: {updated_count} | nonempty: {nonempty_leg_count} legs "
                        f"({nonempty_entry_count} entries) | errors: {error_count} | "
                        f"elapsed: {elapsed/60:.1f}m"
                    )
        print(
            f"Processed {total_problematic} entries | rpc: {updated_count} | "
            f"nonempty: {nonempty_leg_count} legs ({nonempty_entry_count} entries) | "
            f"errors: {error_count}"
        )

    after_stats = count_token_transfer_stats(problematic) if problematic else None
    if after_stats:
        print_token_transfer_stats("AFTER (processed entries only)", after_stats)
        if before_stats:
            print(f"\n  Delta nonempty gained:")
            print(f"    attacker: {after_stats['attacker_nonempty'] - before_stats['attacker_nonempty']:+d}")
            print(f"    victim:   {after_stats['victim_nonempty'] - before_stats['victim_nonempty']:+d}")
            print(f"    profits:  {after_stats['profits_nonempty'] - before_stats['profits_nonempty']:+d}")
            print(f"    rpc fetched: {updated_count} entries")
            print(f"    nonempty legs gained this run: {nonempty_leg_count} ({nonempty_entry_count} entries)")

    sample_mode = bool(args.sample and args.sample > 0)
    if args.entries_key:
        out = {**data, args.entries_key: entries}
    elif sample_mode:
        out = problematic
    else:
        out = entries
    with open(args.output_json, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)

    if sample_mode:
        print(f"\nDone. Sample run: {len(problematic)} entries processed, {updated_count} enriched. Saved to {args.output_json}")
    else:
        print(f"Done. Full dataset ({total_entries} entries) with {updated_count} entries enriched. Saved to {args.output_json}")


if __name__ == "__main__":
    main()