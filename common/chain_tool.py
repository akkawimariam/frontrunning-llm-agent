"""
chain_tool.py
=============
Phase 1 tool wrapper: fetch_next_block / fetch_block_range /
fetch_transaction_by_hash, via Google Blockchain RPC (web3.py).

This is a LEAN, live-agent-facing wrapper -- NOT a port of the full
dataset-enrichment pipeline. It exposes only what the agent's toolset
(architecture Layer 3) actually needs: pull recent blocks for Stage 1
ingestion / lookahead, and fetch a single transaction by hash on demand.

IMPORTANT: the token_transfers-extraction and hex-normalization logic
below is copied VERBATIM (not re-derived) from the project's own
existing, battle-tested RPC enrichment script, because that script
documents THREE real, previously-shipped, silent-failure bugs that a
naive reimplementation would very likely reintroduce:

  1. _hex_to_int() must handle HexBytes/bytes via int.from_bytes(), not
     just str/int -- otherwise silently returns 0 for every value
     (confirmed: this made every extracted ERC20 transfer's `value`
     field wrong, silently, with no exception raised).
  2. Topic-hash comparison must strip the "0x" prefix and lowercase
     BOTH sides before comparing -- HexBytes.hex() omits "0x", so a
     naive comparison against a "0x..."-prefixed constant silently
     NEVER matches, again with no exception and no visible error.
  3. Google RPC's per-method request multipliers (e.g. debug_trace* is
     50x) make silent quota exhaustion a real risk -- retry/backoff
     with quota-error detection is reused rather than a naive retry.

Do not "clean up" or rewrite this logic without re-reading the
enrichment script's own inline comments explaining WHY each piece is
shaped the way it is.

CONNECTION: Google Blockchain RPC, auth via ?key=... query param (NOT a
header) -- confirmed from the project's real working endpoint. Pass the
full URL (including your key) via the rpc_url argument or the
CHAIN_RPC_URL environment variable; never hardcode a real key in this
file.

Usage:
    from chain_tool import fetch_transaction_by_hash, fetch_block_range, fetch_next_block

    tx = fetch_transaction_by_hash("0xabc...")
    blocks = fetch_block_range(start=19000000, end=19000002)
    latest = fetch_next_block()  # pulls the next block after the last one fetched
"""
import sys as _sys, pathlib as _pl  # repository bootstrap: put paths.py and all section folders on sys.path
_sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / 'paths.py').exists())))
import paths as _paths; _paths.add_to_sys_path()

import json
import os
import time
import threading
from collections import OrderedDict
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

RPC_URL_ENV_VAR = __import__("paths").rpc_url(required=False)   # set ETH_RPC_URL (see .env.example)
# Rate settings below were tuned for a Google Cloud Blockchain RPC endpoint (archive node).

REQUESTS_PER_SECOND = 80   # user's proven config (retrieve_to_from_fields.py).
                           # (Alchemy fallback needs 10; see RPC_URL_ENV_VAR notes.)
                            # An overnight sustained build hit 5000+ 429s at this
                            # rate, but that was compounded by a retry-storm bug
                            # (empty-result fetches weren't retried, then many
                            # threads re-hammered at once) -- now fixed in
                            # build_v6_windows._fetch_blocks. Re-trying 80/s.
# Concurrent enrichment workers. The RateLimiter still spaces every RPC
# start at REQUESTS_PER_SECOND, so this only overlaps network wait -- it
# does NOT bypass rate limiting. 16 is a conservative ceiling (well under
# 80/s) that still yields a real speedup on multi-tx enrichment.
MAX_CONCURRENT_FETCHES = 16  # (Alchemy fallback: drop to 4; see RPC_URL_ENV_VAR notes.)
RETRY_ATTEMPTS = 4
RETRY_BASE_DELAY_SEC = 1.0
RETRY_MAX_DELAY_SEC = 30.0
MAX_TX_CACHE_SIZE = 2000
MAX_RECEIPT_CACHE_SIZE = 2000
# Receipt reuse (Section 4.4.3, opt-in): the event-anchored builder already fetches every receipt of the
# window blocks with ONE eth_getBlockReceipts call per block. When REUSE_BLOCK_RECEIPTS is True, those
# receipts are indexed by tx hash (seed_block_receipts) and _get_receipt_logs serves them instead of one
# eth_getTransactionReceipt call per tx. Same web3-formatted receipt objects -> same logs/status/gasUsed.
REUSE_BLOCK_RECEIPTS = False
MAX_BLOCK_RECEIPT_INDEX = 20000
_BLOCK_RECEIPT_INDEX: "OrderedDict[str, Dict]" = None  # type: ignore
_BLOCK_RECEIPT_STATS = {"served": 0, "rpc": 0}

# Lean blocks (hash/from/to/input/index) for rolling lookback overlap.
# lookback=3 reuses 2/3 blocks each step; keep a tip-relative ring so we
# do not re-call eth_getBlockByNumber for those overlaps. Also covers
# proximity ±1 edge borrow outside the window.
MAX_LEAN_BLOCK_CACHE_SIZE = 48
LEAN_BLOCK_KEEP_BEHIND = 24  # drop blocks older than (max_seen - this)
MAX_TRANSFER_LOG_CACHE_SIZE = 128

# Append-only debug log for block-fetch misses (ahead-of-head vs quota vs other).
RPC_FETCH_DEBUG_LOG = str(__import__('paths').LOGS / "rpc_fetch_debug.jsonl")
_LAST_FETCH_MISS: Dict[str, Any] = {}
_LEAN_BLOCK_CACHE_STATS = {"hits": 0, "misses": 0, "stores": 0, "evictions": 0}
 
# Event topic hashes for token transfer parsing (ERC20/721/1155) --
# copied verbatim from the project's enrichment script.
ERC20_TRANSFER_TOPIC = "0xddf252ad1be2c89b69c2b068fc378daa952ba7f163c4a11628f55a4df523b3ef"
ERC721_TRANSFER_TOPIC = ERC20_TRANSFER_TOPIC
ERC1155_SINGLE_TOPIC = "0xc3d58168c5ae7397731d063d5bbf3d657706970af3751f3f69f12bcc892d01db"
ERC1155_BATCH_TOPIC = "0x4a39dc06d4c0dbc64b70af90fd698a233a518aa5d07e595a9738d51b3ff8034"
 
_QUOTA_OR_RATE_LIMIT_MARKERS = (
    "429", "quota", "rate limit", "rate_limit", "ratelimit",
    "too many requests", "resource_exhausted", "resource exhausted",
    "daily limit", "exceeded your", "exceeded the", "usage limit",
    "billing", "permission_denied", "api key not valid", "api_key_invalid",
)
 
 
# ---------------------------------------------------------------------------
# Hex/bytes normalization helpers -- copied verbatim from the project's
# validated enrichment script. See module docstring bug #1/#2.
# ---------------------------------------------------------------------------
 
def _hex_to_int(hex_val: Any) -> int:
    if hex_val is None or hex_val in ("", "0x"):
        return 0
    if isinstance(hex_val, int):
        return hex_val
    if isinstance(hex_val, (bytes, bytearray)):
        return int.from_bytes(hex_val, "big") if hex_val else 0
    if hasattr(hex_val, "hex") and not isinstance(hex_val, str):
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
    """Normalize to a hex string WITH a leading '0x' -- HexBytes.hex()
    silently omits the '0x' prefix, which is a real bug if the result
    (a tx hash, an address) is later compared against or looked up by a
    string that DOES include '0x' (e.g. every hash in the training
    dataset). Confirmed via smoke test on 2026-08-14: get_transaction()
    returned tx.hash as HexBytes, and without this normalization the
    "hash" field in fetch_transaction_by_hash()'s output silently came
    out without '0x' -- same class of prefix-stripping bug as
    _topic_hex()'s already-documented one, just in a different field."""
    if val is None:
        return None
    if isinstance(val, str):
        s = val.strip()
        if not s:
            return None
        if s.startswith("0x"):
            return s
        # Plain hex digits with no prefix (defensive -- shouldn't
        # normally happen for a str input, but stay consistent).
        return "0x" + s
    if hasattr(val, "hex"):
        h = val.hex()
        return h if h.startswith("0x") else "0x" + h
    return str(val) if val != "" else None
 
 
def _topic_hex(t) -> str:
    """Normalize a topic (HexBytes, bytes, or str) to lowercase hex
    WITHOUT the 0x prefix -- see module docstring bug #2."""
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
 
 
def _extract_token_transfers_from_logs(logs: List[Dict], tx_hash: str = "") -> List[Dict]:
    """ERC20/721/1155 transfer extraction -- copied verbatim from the
    project's validated enrichment script (see that script for the full
    rationale on each branch)."""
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
                data_str = data.hex() if hasattr(data, "hex") else (
                    data[2:] if isinstance(data, str) and data.startswith("0x") else data
                )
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
                        ids, values = [], []
                        if ids_offset + 32 <= len(data_bytes):
                            ids_length = int.from_bytes(data_bytes[ids_offset:ids_offset + 32], "big")
                            if ids_offset + 32 + ids_length * 32 <= len(data_bytes):
                                ids = [
                                    int.from_bytes(
                                        data_bytes[ids_offset + 32 + i * 32:ids_offset + 64 + i * 32], "big"
                                    ) for i in range(ids_length)
                                ]
                        if values_offset + 32 <= len(data_bytes):
                            values_length = int.from_bytes(data_bytes[values_offset:values_offset + 32], "big")
                            if values_offset + 32 + values_length * 32 <= len(data_bytes):
                                values = [
                                    int.from_bytes(
                                        data_bytes[values_offset + 32 + i * 32:values_offset + 64 + i * 32], "big"
                                    ) for i in range(values_length)
                                ]
                        if not ids or len(ids) != len(values):
                            ids, values = [], []
                        op = "0x" + (_topic_hex(topics[1])[-40:] if len(topics) > 1 else "")
                        fr = "0x" + (_topic_hex(topics[2])[-40:] if len(topics) > 2 else "")
                        to = "0x" + (_topic_hex(topics[3])[-40:] if len(topics) > 3 else "")
                        addr = (_to_hex_str(log.get("address")) or "").lower()
                        for token_id, amount in zip(ids, values):
                            transfers.append({
                                "operator": op, "from": fr, "to": to, "tokenId": token_id,
                                "value": amount, "rawContract": {"address": addr}, "tokenType": "ERC1155",
                            })
                except Exception:
                    pass
        except Exception:
            pass
    return transfers
 
 
def _append_native_eth_if_present(transfers_list: List[Dict], tx: Optional[Dict]) -> None:
    if not tx or not isinstance(transfers_list, list):
        return
    tx_value = _hex_to_int(tx.get("value", 0))
    tx_to = (tx.get("to") or "").strip() if isinstance(tx.get("to"), str) else _to_hex_str(tx.get("to"))
    if tx_value <= 0 or not tx_to:
        return
    tx_from = (tx.get("from") or "").strip() if isinstance(tx.get("from"), str) else (_to_hex_str(tx.get("from")) or "")
    transfers_list.append({
        "from": tx_from, "to": tx_to, "value": tx_value,
        "rawContract": {"address": "0xETH"}, "tokenType": "ETH", "isNativeTransfer": True,
    })
 
 
# ---------------------------------------------------------------------------
# Rate limiting + retry -- same pattern as the project's enrichment script.
# ---------------------------------------------------------------------------
 
class RateLimiter:
    def __init__(self, requests_per_second: float = REQUESTS_PER_SECOND):
        self._lock = threading.Lock()
        self._last_request = 0.0
        self._min_interval = 1.0 / requests_per_second
        self.request_count = 0
 
    def wait(self):
        with self._lock:
            elapsed = time.time() - self._last_request
            wait_time = max(self._min_interval - elapsed, 0)
            if wait_time > 0:
                time.sleep(wait_time)
            self._last_request = time.time()
            self.request_count += 1


def rpc_request_count() -> int:
    """Total RPC calls that passed the rate limiter this process (pilot metrics)."""
    lim = _CHAIN_STATE.get("rate_limiter")
    if lim is None:
        return 0
    return int(getattr(lim, "request_count", 0) or 0)


def lean_block_cache_stats() -> Dict[str, Any]:
    """Hit/miss/store counters + current lean-block cache size."""
    cache = _CHAIN_STATE.get("lean_block_cache")
    return {
        **dict(_LEAN_BLOCK_CACHE_STATS),
        "size": len(cache) if cache is not None else 0,
        "max_size": MAX_LEAN_BLOCK_CACHE_SIZE,
        "keep_behind": LEAN_BLOCK_KEEP_BEHIND,
    }


def clear_lean_block_cache() -> None:
    cache = _CHAIN_STATE.get("lean_block_cache")
    if cache is not None:
        cache.clear()
    tcache = _CHAIN_STATE.get("transfer_log_cache")
    if tcache is not None:
        tcache.clear()
    for k in _LEAN_BLOCK_CACHE_STATS:
        _LEAN_BLOCK_CACHE_STATS[k] = 0


def _ensure_lean_block_cache() -> OrderedDict:
    cache = _CHAIN_STATE.get("lean_block_cache")
    if cache is None:
        cache = OrderedDict()
        _CHAIN_STATE["lean_block_cache"] = cache
    return cache


def _raw_tx_field(raw_tx, name: str):
    if raw_tx is None:
        return None
    val = getattr(raw_tx, name, None)
    if val is None and isinstance(raw_tx, dict):
        val = raw_tx.get(name)
    return val


def _lean_txs_from_raw_block(block_num: int, raw_txs) -> List[Dict]:
    """Lean bodies from eth_getBlock(full txs). Includes gas/value fields
    already present on the block payload so later enrichment can skip
    eth_getTransaction and only fetch receipts (token_transfers/status).
    """
    txs = []
    for t in raw_txs or []:
        idx_raw = _raw_tx_field(t, "transactionIndex")
        gas_price = _raw_tx_field(t, "gasPrice")
        if gas_price is None:
            # EIP-1559: use maxFeePerGas as a stable prompt-side gas signal
            gas_price = _raw_tx_field(t, "maxFeePerGas")
        txs.append(
            {
                "hash": _to_hex_str(_raw_tx_field(t, "hash")),
                "from": _to_hex_str(_raw_tx_field(t, "from")),
                "to": _to_hex_str(_raw_tx_field(t, "to")),
                "input": _to_hex_str(_raw_tx_field(t, "input")),
                "blockNumber": int(block_num),
                "transactionIndex": _hex_to_int(idx_raw),
                "gas": _hex_to_int(_raw_tx_field(t, "gas")),
                "gasPrice": _hex_to_int(gas_price),
                "nonce": _hex_to_int(_raw_tx_field(t, "nonce")),
                "value": _hex_to_int(_raw_tx_field(t, "value")),
            }
        )
    return txs


def _store_lean_block(block_num: int, txs: List[Dict], tip_hint: Optional[int] = None) -> None:
    """Insert/refresh lean block; evict by size and tip-relative age."""
    cache = _ensure_lean_block_cache()
    lock = _CHAIN_STATE["cache_lock"]
    with lock:
        # Store a shallow copy of the tx list so callers can mutate safely.
        cache[block_num] = {
            "block_number": int(block_num),
            "transactions": [dict(t) for t in txs],
        }
        cache.move_to_end(block_num)
        _LEAN_BLOCK_CACHE_STATS["stores"] += 1

        tip = tip_hint if tip_hint is not None else block_num
        min_keep = int(tip) - LEAN_BLOCK_KEEP_BEHIND
        stale = [bn for bn in list(cache.keys()) if bn < min_keep]
        for bn in stale:
            cache.pop(bn, None)
            _LEAN_BLOCK_CACHE_STATS["evictions"] += 1

        while len(cache) > MAX_LEAN_BLOCK_CACHE_SIZE:
            cache.popitem(last=False)
            _LEAN_BLOCK_CACHE_STATS["evictions"] += 1


def _get_cached_lean_block(block_num: int) -> Optional[Dict]:
    cache = _ensure_lean_block_cache()
    lock = _CHAIN_STATE["cache_lock"]
    with lock:
        if block_num not in cache:
            _LEAN_BLOCK_CACHE_STATS["misses"] += 1
            return None
        cache.move_to_end(block_num)
        _LEAN_BLOCK_CACHE_STATS["hits"] += 1
        entry = cache[block_num]
        return {
            "block_number": entry["block_number"],
            "transactions": [dict(t) for t in entry.get("transactions") or []],
        }


def last_fetch_miss() -> Dict[str, Any]:
    """Most recent classified block-fetch miss (empty dict if none)."""
    return dict(_LAST_FETCH_MISS)


def clear_rpc_fetch_debug_log() -> None:
    """Truncate rpc_fetch_debug.jsonl for a clean probe/pilot."""
    with open(RPC_FETCH_DEBUG_LOG, "w", encoding="utf-8") as f:
        f.write("")


def _log_rpc_fetch_debug(record: dict) -> None:
    """Print a one-liner and append JSONL for later counting."""
    global _LAST_FETCH_MISS
    out = dict(record)
    out.setdefault("timestamp_utc", datetime.now(timezone.utc).isoformat())
    _LAST_FETCH_MISS = dict(out)
    kind = out.get("kind")
    print(
        f"[chain_tool] fetch_miss kind={kind} "
        f"target={out.get('target')} real_head={out.get('real_head')} "
        f"last_fetched={out.get('last_fetched')} "
        f"quota={out.get('quota')} err={out.get('err')}"
    )
    try:
        with open(RPC_FETCH_DEBUG_LOG, "a", encoding="utf-8") as f:
            f.write(json.dumps(out, default=str) + "\n")
    except Exception:
        pass


def _read_real_head(w3) -> tuple:
    """Returns (head_int_or_None, err_str_or_None)."""
    def _do():
        return w3.eth.block_number
    return _rate_limited(_do)
 
 
def _format_rpc_error(exc: BaseException) -> str:
    return f"{type(exc).__name__}: {exc}"
 
 
def is_quota_or_rate_limit_error(msg: Optional[str]) -> bool:
    if not msg:
        return False
    lower = msg.lower()
    return any(m in lower for m in _QUOTA_OR_RATE_LIMIT_MARKERS)


def is_transient_rpc_error(msg: Optional[str]) -> bool:
    """Connection drops / SSL EOF — often recoverable with backoff."""
    if not msg:
        return False
    lower = msg.lower()
    markers = (
        "ssl",
        "unexpected_eof",
        "connection reset",
        "connection aborted",
        "connectionerror",
        "timeouterror",
        "timeout",
        "remotedisconnected",
        "broken pipe",
        "temporarily unavailable",
    )
    return any(m in lower for m in markers)


def set_max_concurrent_fetches(n: int) -> None:
    """Cap parallel receipt/tx enrichment workers (default 16)."""
    global MAX_CONCURRENT_FETCHES
    MAX_CONCURRENT_FETCHES = max(1, int(n))


def _retry_rpc(func, *args, **kwargs):
    """Exponential-backoff retry. Returns (result, error_message_or_None)."""
    last_exc = None
    delay = RETRY_BASE_DELAY_SEC
    attempt = 0
    max_attempts = RETRY_ATTEMPTS
    while attempt < max_attempts:
        try:
            return func(*args, **kwargs), None
        except Exception as e:
            last_exc = e
            err_msg = _format_rpc_error(e)
            if is_transient_rpc_error(err_msg) and max_attempts == RETRY_ATTEMPTS:
                max_attempts = RETRY_ATTEMPTS + 2
            attempt += 1
            if attempt >= max_attempts:
                break
            sleep_s = min(delay, RETRY_MAX_DELAY_SEC)
            if is_transient_rpc_error(err_msg):
                sleep_s = max(sleep_s, 2.0)
            time.sleep(sleep_s)
            delay = min(delay * 2, RETRY_MAX_DELAY_SEC)
    return None, (_format_rpc_error(last_exc) if last_exc is not None else "unknown RPC error")
 
 
# ---------------------------------------------------------------------------
# Connection + module-level cache/state
# ---------------------------------------------------------------------------
 
_CHAIN_STATE = {
    "w3": None,
    "rpc_url": None,
    "rate_limiter": None,
    "tx_cache": None,
    "receipt_cache": None,
    "lean_block_cache": None,  # OrderedDict[block_num -> lean block dict]
    "transfer_log_cache": None,  # OrderedDict[(from,to) -> parsed log rows]
    "last_fetched_block": None,  # tracks state for fetch_next_block()
    "cache_lock": threading.Lock(),  # protects OrderedDict caches under concurrent fetch
}
 
 
def resolve_rpc_url(rpc_url=None):
    if rpc_url:
        return rpc_url
    env_val = os.environ.get(RPC_URL_ENV_VAR)
    if env_val:
        return env_val
    raise ValueError(
        "resolve_rpc_url(): no rpc_url given and CHAIN_RPC_URL env var not "
        "set. Pass rpc_url=... explicitly, or set the CHAIN_RPC_URL "
        "environment variable to your full Google Blockchain RPC endpoint "
        "(including ?key=...). Never hardcode a real key in source."
    )
 
 
def connect(rpc_url=None, force_reconnect=False):
    """Establishes (or returns cached) Web3 connection. Mirrors the
    project's enrichment script: HTTPProvider + ExtraDataToPOAMiddleware
    injection (defensive -- some networks need it for block header
    quirks; harmless no-op if not needed on mainnet)."""
    resolved_url = resolve_rpc_url(rpc_url)
 
    if not force_reconnect and _CHAIN_STATE["w3"] is not None and _CHAIN_STATE["rpc_url"] == resolved_url:
        return _CHAIN_STATE["w3"]
 
    from web3 import Web3
    from web3.middleware import ExtraDataToPOAMiddleware
 
    w3 = Web3(Web3.HTTPProvider(resolved_url))
    try:
        w3.middleware_onion.inject(ExtraDataToPOAMiddleware, layer=0)
    except Exception:
        pass
 
    _CHAIN_STATE["w3"] = w3
    _CHAIN_STATE["rpc_url"] = resolved_url
    _CHAIN_STATE["rate_limiter"] = RateLimiter()
    _CHAIN_STATE["tx_cache"] = OrderedDict()
    _CHAIN_STATE["receipt_cache"] = OrderedDict()
    _CHAIN_STATE["lean_block_cache"] = OrderedDict()
    _CHAIN_STATE["transfer_log_cache"] = OrderedDict()
    _LEAN_BLOCK_CACHE_STATS["hits"] = 0
    _LEAN_BLOCK_CACHE_STATS["misses"] = 0
    _LEAN_BLOCK_CACHE_STATS["stores"] = 0
    _LEAN_BLOCK_CACHE_STATS["evictions"] = 0
    print(f"[chain_tool] Connected to RPC endpoint (key redacted in logs).")
    return w3
 
 
def _rate_limited(func, *args, **kwargs):
    _CHAIN_STATE["rate_limiter"].wait()
    return _retry_rpc(func, *args, **kwargs)
 
 
def seed_block_receipts(block_receipts: Dict[str, dict]) -> None:
    """Index one block's receipts ({tx_hash: {status, gasUsed, logs, ...}} as returned by
    event_anchored_window._block_receipts) so _get_receipt_logs can reuse them (REUSE_BLOCK_RECEIPTS)."""
    global _BLOCK_RECEIPT_INDEX
    with _CHAIN_STATE["cache_lock"]:
        if _BLOCK_RECEIPT_INDEX is None:
            _BLOCK_RECEIPT_INDEX = OrderedDict()
        for h, d in (block_receipts or {}).items():
            _BLOCK_RECEIPT_INDEX[str(h).lower()] = d
            _BLOCK_RECEIPT_INDEX.move_to_end(str(h).lower())
        while len(_BLOCK_RECEIPT_INDEX) > MAX_BLOCK_RECEIPT_INDEX:
            _BLOCK_RECEIPT_INDEX.popitem(last=False)


def _get_receipt_logs(w3, tx_hash: str) -> Optional[Dict]:
    """Fetch + cache receipt logs/status. Same cache pattern as the
    enrichment script."""
    cache = _CHAIN_STATE["receipt_cache"]
    lock = _CHAIN_STATE["cache_lock"]
    with lock:
        if tx_hash in cache:
            cache.move_to_end(tx_hash)
            return cache[tx_hash]
        if REUSE_BLOCK_RECEIPTS and _BLOCK_RECEIPT_INDEX is not None:
            hit = _BLOCK_RECEIPT_INDEX.get(str(tx_hash).strip().lower())
            if hit is not None:
                out = {"logs": list(hit["logs"]), "status": hit["status"], "gasUsed": hit["gasUsed"]}
                cache[tx_hash] = out
                while len(cache) > MAX_RECEIPT_CACHE_SIZE:
                    cache.popitem(last=False)
                _BLOCK_RECEIPT_STATS["served"] += 1
                return out
        _BLOCK_RECEIPT_STATS["rpc"] += 1

    def _do():
        receipt = w3.eth.get_transaction_receipt(tx_hash)
        if receipt is None:
            return None
        logs = getattr(receipt, "logs", None)
        if logs is None and isinstance(receipt, dict):
            logs = receipt.get("logs")
        # NOTE: use "is None" not "or" -- status 0 (reverted) is falsy but VALID;
        # `x or y` here silently turned every reverted tx into status=None, which
        # erased the victim-revert signal the model relies on for L4/L7/L3.
        status = getattr(receipt, "status", None)
        if status is None and isinstance(receipt, dict):
            status = receipt.get("status")
        if status is not None and hasattr(status, "hex"):
            status = _hex_to_int(status)
        gas_used = getattr(receipt, "gasUsed", None)
        if gas_used is None and isinstance(receipt, dict):
            gas_used = receipt.get("gasUsed")
        return {
            "logs": list(logs) if logs else [],
            "status": status,
            "gasUsed": _hex_to_int(gas_used) if gas_used is not None else None,
        }

    out, err = _rate_limited(_do)
    if out is None:
        if err:
            print(f"[chain_tool] WARNING: receipt fetch failed for {tx_hash}: {err}")
        return None
    with lock:
        cache[tx_hash] = out
        while len(cache) > MAX_RECEIPT_CACHE_SIZE:
            cache.popitem(last=False)
    return out


def fetch_transaction_by_hash(tx_hash, rpc_url=None):
    """Fetches a single transaction by hash, INCLUDING parsed
    token_transfers (from receipt logs) -- matching the shape
    prompt_format.py expects for a transaction dict.
 
    Returns:
        dict shaped like a training-data transaction entry:
            {
                "hash", "from", "to", "blockNumber", "gas", "gasPrice",
                "input", "nonce", "transactionIndex", "value", "status",
                "token_transfers": [...],
            }
        or None if the transaction could not be fetched after retries.
 
        NOTE: does NOT include "role" -- that's target-side / the
        model's job to infer, per prompt_format.py's own rules. Does
        NOT include "extra" (maxFeePerGas etc.) -- per prompt_format.py,
        that field is stripped anyway, so never fetched here at all.
    """
    w3 = connect(rpc_url)
    tx_hash = (tx_hash or "").strip()
    if not tx_hash:
        return None

    cache = _CHAIN_STATE["tx_cache"]
    lock = _CHAIN_STATE["cache_lock"]
    with lock:
        if tx_hash in cache:
            cache.move_to_end(tx_hash)
            return cache[tx_hash]

    def _do():
        return w3.eth.get_transaction(tx_hash)

    tx, err = _rate_limited(_do)
    if tx is None:
        if err:
            print(f"[chain_tool] WARNING: tx fetch failed for {tx_hash}: {err}")
        return None

    out = {
        "hash": _to_hex_str(getattr(tx, "hash", None) or tx.get("hash")),
        "from": _to_hex_str(getattr(tx, "from", None) or tx.get("from")),
        "to": _to_hex_str(getattr(tx, "to", None) or tx.get("to")),
        "blockNumber": _hex_to_int(getattr(tx, "blockNumber", None) or tx.get("blockNumber")),
        "gas": _hex_to_int(getattr(tx, "gas", None) or tx.get("gas")),
        "gasPrice": _hex_to_int(getattr(tx, "gasPrice", None) or tx.get("gasPrice")),
        "input": _to_hex_str(getattr(tx, "input", None) or tx.get("input")),
        "nonce": _hex_to_int(getattr(tx, "nonce", None) or tx.get("nonce")),
        "transactionIndex": _hex_to_int(getattr(tx, "transactionIndex", None) or tx.get("transactionIndex")),
        "value": _hex_to_int(getattr(tx, "value", None) or tx.get("value")),
    }

    receipt = _get_receipt_logs(w3, tx_hash)
    if receipt:
        out["status"] = receipt.get("status")
        if receipt.get("gasUsed") is not None:
            out["gasUsed"] = receipt.get("gasUsed")
        out["token_transfers"] = _extract_token_transfers_from_logs(receipt.get("logs") or [], tx_hash)
        _append_native_eth_if_present(out["token_transfers"], out)
    else:
        out["status"] = None
        out["token_transfers"] = []

    with lock:
        cache[tx_hash] = out
        while len(cache) > MAX_TX_CACHE_SIZE:
            cache.popitem(last=False)
    return out


def _body_ready_for_receipt_only(tx_body: Optional[Dict]) -> bool:
    """True when lean/block body has enough fields to skip eth_getTransaction."""
    if not isinstance(tx_body, dict):
        return False
    h = (tx_body.get("hash") or "").strip()
    if not h.startswith("0x"):
        return False
    if not tx_body.get("from"):
        return False
    if tx_body.get("input") is None:
        return False
    if tx_body.get("blockNumber") is None or tx_body.get("transactionIndex") is None:
        return False
    # gasPrice/value are on get_block full txs (EIP-1559 uses maxFee→gasPrice).
    # value may be 0; key must be present. gasPrice may be 0 only if missing→0.
    if "gasPrice" not in tx_body or "value" not in tx_body:
        return False
    return True


def enrich_transaction_from_body(tx_body: Dict, rpc_url=None) -> Optional[Dict]:
    """Enrich one tx using an existing body: receipt RPC only when possible.

    When ``tx_body`` already has hash/from/input/block/index/gasPrice/value
    (as produced by lean block fetch), skips ``eth_getTransaction`` and only
    calls ``eth_getTransactionReceipt`` for status + token_transfers.
    Falls back to ``fetch_transaction_by_hash`` if the body is incomplete.
    Uses the same tx_cache as full fetch.
    """
    if not isinstance(tx_body, dict):
        return None
    tx_hash = (tx_body.get("hash") or "").strip()
    if not tx_hash:
        return None

    w3 = connect(rpc_url)
    cache = _CHAIN_STATE["tx_cache"]
    lock = _CHAIN_STATE["cache_lock"]
    with lock:
        if tx_hash in cache:
            cache.move_to_end(tx_hash)
            return cache[tx_hash]

    # Already fully enriched (e.g. re-passed anchors) -- store + return.
    if isinstance(tx_body.get("token_transfers"), list) and "status" in tx_body:
        out = dict(tx_body)
        with lock:
            cache[tx_hash] = out
            while len(cache) > MAX_TX_CACHE_SIZE:
                cache.popitem(last=False)
        return out

    if not _body_ready_for_receipt_only(tx_body):
        return fetch_transaction_by_hash(tx_hash, rpc_url=rpc_url)

    out = {
        "hash": _to_hex_str(tx_body.get("hash")),
        "from": _to_hex_str(tx_body.get("from")),
        "to": _to_hex_str(tx_body.get("to")),
        "blockNumber": _hex_to_int(tx_body.get("blockNumber")),
        "gas": _hex_to_int(tx_body.get("gas")) if tx_body.get("gas") is not None else 0,
        "gasPrice": _hex_to_int(tx_body.get("gasPrice")),
        "input": _to_hex_str(tx_body.get("input")) or "0x",
        "nonce": _hex_to_int(tx_body.get("nonce")) if tx_body.get("nonce") is not None else 0,
        "transactionIndex": _hex_to_int(tx_body.get("transactionIndex")),
        "value": _hex_to_int(tx_body.get("value")),
    }

    receipt = _get_receipt_logs(w3, tx_hash)
    if receipt:
        out["status"] = receipt.get("status")
        if receipt.get("gasUsed") is not None:
            out["gasUsed"] = receipt.get("gasUsed")
        out["token_transfers"] = _extract_token_transfers_from_logs(
            receipt.get("logs") or [], tx_hash
        )
        _append_native_eth_if_present(out["token_transfers"], out)
    else:
        out["status"] = None
        out["token_transfers"] = []

    with lock:
        cache[tx_hash] = out
        while len(cache) > MAX_TX_CACHE_SIZE:
            cache.popitem(last=False)
    return out


# ERC-20/721 Transfer(address,address,uint256) topic0
TRANSFER_EVENT_TOPIC0 = (
    "0xddf252ad1be2c89b69c2b068fc378daa952ba7f163c4a11628f55a4df523b3ef"
)


def _parse_transfer_log_entries(
    raw: Any, *, default_address: Optional[str] = None
) -> List[Dict[str, Any]]:
    """Normalize eth_getLogs Transfer rows to {tx_hash, block_number, log_index, address}."""
    out: List[Dict[str, Any]] = []
    for lg in raw or []:
        if hasattr(lg, "get"):
            txh = lg.get("transactionHash")
            bn = lg.get("blockNumber")
            li = lg.get("logIndex")
            la = lg.get("address")
        else:
            txh = getattr(lg, "transactionHash", None)
            bn = getattr(lg, "blockNumber", None)
            li = getattr(lg, "logIndex", None)
            la = getattr(lg, "address", None)
        if hasattr(txh, "hex"):
            txh = txh.hex()
        if isinstance(txh, bytes):
            txh = "0x" + txh.hex()
        if isinstance(txh, str) and not txh.startswith("0x"):
            txh = "0x" + txh
        try:
            bn_i = int(bn, 16) if isinstance(bn, str) else int(bn)
        except (TypeError, ValueError):
            continue
        topics = lg.get("topics") if hasattr(lg, "get") else getattr(lg, "topics", None)
        n_topics = len(topics) if topics else 0
        is_erc721 = n_topics > 3

        def _topic_addr(i):
            if not topics or n_topics <= i:
                return ""
            t = topics[i]
            if hasattr(t, "hex"):
                t = t.hex()
            if isinstance(t, bytes):
                t = "0x" + t.hex()
            s = str(t or "")
            if not s.startswith("0x"):
                s = "0x" + s
            return ("0x" + s[-40:]).lower() if len(s) >= 42 else ""

        tr_from = _topic_addr(1)
        tr_to = _topic_addr(2)
        token_id: Optional[int] = None
        if is_erc721 and n_topics > 3:
            try:
                t3 = topics[3]
                if hasattr(t3, "hex"):
                    t3 = t3.hex()
                if isinstance(t3, bytes):
                    t3 = "0x" + t3.hex()
                if isinstance(t3, str):
                    token_id = _hex_to_int(t3 if t3.startswith("0x") else "0x" + t3)
            except (TypeError, ValueError):
                token_id = None
        if hasattr(la, "hex"):
            la = la.hex()
        addr = (str(la).lower() if la else (default_address or ""))
        if addr and not addr.startswith("0x"):
            addr = "0x" + addr
        out.append(
            {
                "tx_hash": (txh or "").lower(),
                "block_number": bn_i,
                "log_index": _hex_to_int(li) if li is not None else None,
                "address": addr,
                "is_erc721": is_erc721,
                "token_id": token_id,
                "from": tr_from,
                "to": tr_to,
            }
        )
    return out


def get_nft_transfer_logs(
    from_block: int,
    to_block: int,
    rpc_url=None,
) -> List[Dict[str, Any]]:
    """ERC-721 Transfer logs only (4-topic) in [from, to]."""
    return [
        lg
        for lg in get_all_transfer_logs(from_block, to_block, rpc_url=rpc_url)
        if lg.get("is_erc721")
    ]


def get_transfer_logs(
    token_address: str,
    from_block: int,
    to_block: int,
    rpc_url=None,
) -> List[Dict[str, Any]]:
    """eth_getLogs for Transfer events on ``token_address`` in [from, to].

    Returns list of {tx_hash, block_number, log_index, address}.
    Used by token-centric window builder so we do NOT receipt-sweep the
    whole tip±3 range. Caller must NOT pass WETH as the primary seed
    (almost every DeFi tx touches WETH).
    """
    if not token_address or not isinstance(token_address, str):
        return []
    addr = token_address.strip().lower()
    if not addr.startswith("0x") or len(addr) != 42:
        return []
    w3 = connect(rpc_url)
    try:
        checksum = w3.to_checksum_address(addr)
    except Exception:
        checksum = addr

    def _do():
        return w3.eth.get_logs(
            {
                "fromBlock": int(from_block),
                "toBlock": int(to_block),
                "address": checksum,
                "topics": [TRANSFER_EVENT_TOPIC0],
            }
        )

    raw, err = _rate_limited(_do)
    if raw is None:
        if err:
            print(
                f"[chain_tool] WARNING: get_transfer_logs failed for "
                f"{addr[:10]}… [{from_block},{to_block}]: {err}"
            )
        return []
    return _parse_transfer_log_entries(raw, default_address=addr)


def get_all_transfer_logs(
    from_block: int,
    to_block: int,
    rpc_url=None,
) -> List[Dict[str, Any]]:
    """eth_getLogs for ALL Transfer events in [from, to] (any ERC-20/721).

    No ``address`` filter — one RPC indexes the tip±lookback token graph.
    If the provider rejects the range as too large, falls back to per-block
    queries and concatenates.
    """
    fb, tb = int(from_block), int(to_block)
    cache = _CHAIN_STATE.get("transfer_log_cache")
    if cache is None:
        cache = OrderedDict()
        _CHAIN_STATE["transfer_log_cache"] = cache
    cache_key = (fb, tb)
    if cache_key in cache:
        cache.move_to_end(cache_key)
        return list(cache[cache_key])

    w3 = connect(rpc_url)

    def _query(a: int, b: int):
        def _do():
            return w3.eth.get_logs(
                {
                    "fromBlock": a,
                    "toBlock": b,
                    "topics": [TRANSFER_EVENT_TOPIC0],
                }
            )

        return _rate_limited(_do)

    raw, err = _query(fb, tb)
    if raw is not None:
        parsed = _parse_transfer_log_entries(raw)
        cache[cache_key] = parsed
        while len(cache) > MAX_TRANSFER_LOG_CACHE_SIZE:
            cache.popitem(last=False)
        return list(parsed)

    # Fallback: one block at a time (busy ranges / provider limits)
    if err:
        print(
            f"[chain_tool] WARNING: get_all_transfer_logs [{fb},{tb}] failed "
            f"({err}); falling back to per-block"
        )
    out: List[Dict[str, Any]] = []
    for bn in range(fb, tb + 1):
        raw_b, err_b = _query(bn, bn)
        if raw_b is None:
            if err_b:
                print(
                    f"[chain_tool] WARNING: get_all_transfer_logs block "
                    f"{bn} failed: {err_b}"
                )
            continue
        out.extend(_parse_transfer_log_entries(raw_b))
    cache[cache_key] = out
    while len(cache) > MAX_TRANSFER_LOG_CACHE_SIZE:
        cache.popitem(last=False)
    return list(out)


def enrich_transactions_from_bodies(
    tx_bodies: List[Dict],
    rpc_url=None,
    *,
    max_workers: Optional[int] = None,
    concurrent: bool = True,
) -> List[Optional[Dict]]:
    """Receipt-only enrich for lean bodies (same order as input). See
    enrich_transaction_from_body. Prefer this over fetch_transactions_by_hash
    when callers already have get_block tx payloads.
    """
    bodies = [b for b in (tx_bodies or [])]
    if not bodies:
        return []

    connect(rpc_url)

    if not concurrent or len(bodies) == 1:
        return [enrich_transaction_from_body(b, rpc_url=rpc_url) for b in bodies]

    workers = max(1, min(max_workers or MAX_CONCURRENT_FETCHES, len(bodies)))
    from concurrent.futures import ThreadPoolExecutor, as_completed

    results: List[Optional[Dict]] = [None] * len(bodies)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        future_map = {
            pool.submit(enrich_transaction_from_body, b, rpc_url): i
            for i, b in enumerate(bodies)
            if isinstance(b, dict) and (b.get("hash") or "").strip()
        }
        for fut in as_completed(future_map):
            i = future_map[fut]
            try:
                results[i] = fut.result()
            except Exception as e:
                h = (bodies[i].get("hash") if isinstance(bodies[i], dict) else None) or "?"
                print(
                    f"[chain_tool] WARNING: receipt-only enrich failed for "
                    f"{h}: {type(e).__name__}: {e}"
                )
                results[i] = None

    # Second pass: serial retry for receipt fetches that failed under load.
    for i, body in enumerate(bodies):
        if results[i] is not None or not isinstance(body, dict):
            continue
        h = (body.get("hash") or "").strip()
        if not h:
            continue
        try:
            repaired = enrich_transaction_from_body(body, rpc_url=rpc_url)
            if repaired is not None:
                results[i] = repaired
        except Exception as e:
            print(
                f"[chain_tool] WARNING: receipt enrich retry failed for "
                f"{h}: {type(e).__name__}: {e}"
            )
    return results


def fetch_transactions_by_hash(
    tx_hashes: List[str],
    rpc_url=None,
    *,
    max_workers: Optional[int] = None,
    concurrent: bool = True,
) -> List[Optional[Dict]]:
    """Fetch many transactions (full enrichment), preserving input order.

    concurrent=True (default): ThreadPoolExecutor with at most
    MAX_CONCURRENT_FETCHES workers. Every RPC still goes through
    RateLimiter + _retry_rpc -- concurrency only overlaps network I/O.
    concurrent=False: strict serial loop (for A/B correctness checks).

    Returns:
        list aligned with tx_hashes; each entry is the same shape as
        fetch_transaction_by_hash() or None on failure.

    Prefer enrich_transactions_from_bodies() when lean/block bodies are
    already available (skips eth_getTransaction).
    """
    hashes = [(h or "").strip() for h in tx_hashes]
    if not hashes:
        return []

    connect(rpc_url)  # ensure shared w3 / limiter / caches exist

    if not concurrent or len(hashes) == 1:
        return [fetch_transaction_by_hash(h, rpc_url=rpc_url) if h else None for h in hashes]

    workers = max(1, min(max_workers or MAX_CONCURRENT_FETCHES, len(hashes)))
    from concurrent.futures import ThreadPoolExecutor, as_completed

    results: List[Optional[Dict]] = [None] * len(hashes)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        future_map = {
            pool.submit(fetch_transaction_by_hash, h, rpc_url): i
            for i, h in enumerate(hashes)
            if h
        }
        for fut in as_completed(future_map):
            i = future_map[fut]
            try:
                results[i] = fut.result()
            except Exception as e:
                print(
                    f"[chain_tool] WARNING: concurrent fetch failed for "
                    f"{hashes[i]}: {type(e).__name__}: {e}"
                )
                results[i] = None
    return results


def fetch_block_range(start, end, rpc_url=None, full_transactions=True, concurrent=True):
    """Fetches blocks [start, end] INCLUSIVE, each with its transactions
    fully populated (including token_transfers per transaction, via
    fetch_transaction_by_hash's logic) -- ready to feed into Stage 1's
    filtering step.
 
    Args:
        start, end: int block numbers, inclusive on both ends.
        full_transactions: if True (default), enrich every transaction
            in every block with token_transfers via receipt-log parsing
            (receipt RPC per tx; bodies reused from get_block). If False, returns
            blocks with only the raw tx list from eth_getBlockByNumber
            (no token_transfers) -- much cheaper, use if Stage 1's
            selector-filter can run on raw calldata alone before
            deciding which transactions are even worth full enrichment.
            Lean results are stored in an in-process tip-relative cache so
            rolling lookback overlaps do not re-RPC the same block_number.
        concurrent: if True (default) and full_transactions=True, enrich
            each block's transactions concurrently (bounded workers +
            shared RateLimiter). Parsing/order unchanged.
 
    Returns:
        list of dicts: [{"block_number": int, "transactions": [...]}]
        (transactions shaped per fetch_transaction_by_hash's docstring
        when full_transactions=True; a leaner raw shape otherwise).
        Blocks that fail to fetch after retries are SKIPPED (not
        included), with a warning printed -- caller should check
        len(result) against (end - start + 1) if completeness matters.
        Failed per-tx enrichments are skipped (same as pre-concurrency).
    """
    w3 = connect(rpc_url)
    if start > end:
        raise ValueError(f"fetch_block_range(): start ({start}) must be <= end ({end})")

    results = []
    for block_num in range(start, end + 1):
        # ---- lean path: serve from local block store when possible ----
        if not full_transactions:
            cached = _get_cached_lean_block(block_num)
            if cached is not None:
                results.append(cached)
                _CHAIN_STATE["last_fetched_block"] = block_num
                continue

        def _do(bn=block_num):
            return w3.eth.get_block(bn, full_transactions=True)

        block, err = _rate_limited(_do)
        if block is None:
            real_head, head_err = _read_real_head(w3)
            quota = is_quota_or_rate_limit_error(err)
            ahead = (
                real_head is not None
                and isinstance(block_num, int)
                and block_num > real_head
            )
            kind = (
                "quota"
                if quota
                else ("ahead_of_head" if ahead else "block_fetch_failed")
            )
            _log_rpc_fetch_debug(
                {
                    "kind": kind,
                    "target": block_num,
                    "real_head": real_head,
                    "real_head_err": head_err,
                    "last_fetched": _CHAIN_STATE.get("last_fetched_block"),
                    "quota": quota,
                    "err": err,
                    "source": "fetch_block_range",
                }
            )
            continue

        raw_txs = getattr(block, "transactions", None) or block.get("transactions") or []
        lean_txs = _lean_txs_from_raw_block(block_num, raw_txs)
        _store_lean_block(block_num, lean_txs, tip_hint=end)
        if full_transactions:
            enriched_list = enrich_transactions_from_bodies(
                lean_txs, rpc_url=rpc_url, concurrent=concurrent
            )
            txs = [e for e in enriched_list if e is not None]
        else:
            txs = lean_txs

        results.append({"block_number": block_num, "transactions": txs})
        _CHAIN_STATE["last_fetched_block"] = block_num

    return results


def fetch_next_block(rpc_url=None, full_transactions=True):
    """Fetches exactly one block: the block after the last one fetched
    via fetch_next_block()/fetch_block_range() in this process, OR the
    current chain head if nothing has been fetched yet this session.
 
    This is the Stage-1-lookahead tool: the orchestrator calls this when
    it wants to extend a window by one block (e.g. suspected Insertion
    pattern, profit tx not yet visible). See architecture Layer 3/4 --
    capped by the autonomy ceiling (max 2-3 blocks forward) at the
    ORCHESTRATOR level, not enforced inside this function itself.
 
    Returns:
        dict {"block_number": int, "transactions": [...]} for the single
        new block, or None if the fetch failed after retries.
    """
    w3 = connect(rpc_url)

    real_head, head_err = _read_real_head(w3)
    if real_head is None:
        quota = is_quota_or_rate_limit_error(head_err)
        _log_rpc_fetch_debug(
            {
                "kind": "quota" if quota else "head_read_failed",
                "target": None,
                "real_head": None,
                "real_head_err": head_err,
                "last_fetched": _CHAIN_STATE.get("last_fetched_block"),
                "quota": quota,
                "err": head_err,
                "source": "fetch_next_block",
            }
        )
        return None

    if _CHAIN_STATE["last_fetched_block"] is not None:
        target_block = _CHAIN_STATE["last_fetched_block"] + 1
        # Avoid 4x BlockNotFound retries when drain-loop is simply ahead of tip.
        if target_block > real_head:
            _log_rpc_fetch_debug(
                {
                    "kind": "ahead_of_head",
                    "target": target_block,
                    "real_head": real_head,
                    "real_head_err": None,
                    "last_fetched": _CHAIN_STATE.get("last_fetched_block"),
                    "quota": False,
                    "err": None,
                    "source": "fetch_next_block_precheck",
                }
            )
            return None
    else:
        target_block = real_head

    result = fetch_block_range(
        target_block, target_block, rpc_url=rpc_url, full_transactions=full_transactions
    )
    return result[0] if result else None
 
 
def reset_lookahead_state():
    """Resets fetch_next_block()'s internal 'last fetched block' pointer
    -- call this at the START of each new window's investigation, so a
    fresh window doesn't accidentally continue from wherever the PREVIOUS
    window's lookahead left off."""
    _CHAIN_STATE["last_fetched_block"] = None
 
 
if __name__ == "__main__":
    # Smoke test: python chain_tool.py <rpc_url> <known_tx_hash>
    # Fetches one known transaction (e.g. one from your labeled dataset,
    # so you can visually compare token_transfers against what's already
    # stored there) and fetches the chain head block, to confirm the
    # connection + parsing logic works against your real endpoint.
    import sys
    import json
 
    if len(sys.argv) != 3:
        print("Usage: python chain_tool.py <rpc_url> <known_tx_hash>")
        sys.exit(1)
 
    rpc_url_arg = sys.argv[1]
    tx_hash_arg = sys.argv[2]
 
    print(f"=== fetch_transaction_by_hash({tx_hash_arg!r}) ===")
    tx_result = fetch_transaction_by_hash(tx_hash_arg, rpc_url=rpc_url_arg)
    print(json.dumps(tx_result, indent=2, default=str))
 
    print(f"\n=== fetch_next_block() (chain head, since nothing fetched yet) ===")
    block_result = fetch_next_block(rpc_url=rpc_url_arg, full_transactions=False)
    if block_result:
        print(f"block_number: {block_result['block_number']}")
        print(f"transaction count: {len(block_result['transactions'])}")
        if block_result["transactions"]:
            print(f"first tx: {json.dumps(block_result['transactions'][0], indent=2, default=str)}")
    else:
        print("(fetch failed)")