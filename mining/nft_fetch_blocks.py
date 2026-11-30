"""
Script 2 — Block Fetcher (Google RPC version) – WITH ADJACENT BLOCKS
========================================================================
Reads candidate block lists from Script 1.
Fetches raw block data and receipts via Google Blockchain RPC.
PHASE 1: Fetch candidate BUY and MINT blocks (existing behaviour)
PHASE 2: Fetch adjacent temporal window blocks for BUY candidates (new)

If you get HTTP 401:
  - Your API key is invalid, expired, or not authorized for this endpoint.
  - Go to Google Cloud Console → APIs & Services → Credentials.
  - Create a new API key or ensure the existing key has the
    "Blockchain Node Engine API" enabled.
  - Replace the key in RPC_URL below.

All other logic unchanged.
"""
import sys as _sys, pathlib as _pl  # repository bootstrap: put paths.py and all section folders on sys.path
_sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / 'paths.py').exists())))
import paths as _paths; _paths.add_to_sys_path()

import json
import shutil
import os
import sys
import time
import threading
import logging
import requests as req_lib
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Dict, List, Optional, Any, Set, Tuple
from datetime import datetime

# Windows UTF-8 fix
if sys.platform == "win32":
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8")

# ─────────────────────────────────────────────────────────────
# CONFIGURATION – GOOGLE RPC (keep as is)
# ─────────────────────────────────────────────────────────────
RPC_URL = __import__("paths").rpc_url(required=False)   # ETH_RPC_URL (archive node)
# Input from Script 1
S1_OUTPUT_DIR        = str(__import__('paths').MINING / 'nft' / "s1_events_output")
BUY_CANDIDATES_FILE     = os.path.join(S1_OUTPUT_DIR, "candidate_blocks_buy.json")
MINT_CANDIDATES_FILE    = os.path.join(S1_OUTPUT_DIR, "candidate_blocks_mint.json")
PUNKS_CANDIDATES_FILE   = os.path.join(S1_OUTPUT_DIR, "candidate_blocks_punks.json")
AUCTION_CANDIDATES_FILE = os.path.join(S1_OUTPUT_DIR, "candidate_blocks_auction.json")

# Output
OUTPUT_DIR         = str(__import__('paths').MINING / 'nft' / "s2_blocks_output")
BLOCKS_BUY_DIR     = os.path.join(OUTPUT_DIR, "blocks", "buy")
BLOCKS_MINT_DIR    = os.path.join(OUTPUT_DIR, "blocks", "mint")
BLOCKS_PUNKS_DIR   = os.path.join(OUTPUT_DIR, "blocks", "punks")
BLOCKS_AUCTION_DIR = os.path.join(OUTPUT_DIR, "blocks", "auction")
CHECKPOINT_FILE    = os.path.join(OUTPUT_DIR, "checkpoint.json")
FAILED_BLOCKS_FILE = os.path.join(OUTPUT_DIR, "failed_blocks.json")
CHECKPOINT_ADJACENT_FILE         = os.path.join(OUTPUT_DIR, "checkpoint_adjacent.json")   # new
CHECKPOINT_ADJACENT_MINT_FILE    = os.path.join(OUTPUT_DIR, "checkpoint_adjacent_mint.json")
CHECKPOINT_ADJACENT_AUCTION_FILE = os.path.join(OUTPUT_DIR, "checkpoint_adjacent_auction.json")
STATS_FILE      = os.path.join(OUTPUT_DIR, "s2_stats.json")
LOG_FILE        = os.path.join(OUTPUT_DIR, "s2_fetcher.log")

# Rate limiting – Google free plan: 100 RPS, no daily quota for these methods
REQUESTS_PER_SEC = 40    # was 8
MAX_WORKERS      = 8    # was 4    # up from 4 – more concurrency, still safe
SAVE_EVERY_N     = 100

RETRY_ATTEMPTS   = 5
RETRY_BASE_DELAY = 2.0
RETRY_MAX_DELAY  = 60.0

# ─────────────────────────────────────────────────────────────
# KNOWN NFT CONTRACTS (pre-filter)
# ─────────────────────────────────────────────────────────────
# AUTHORITATIVE marketplace list — must be identical across Phase 1, Phase 2, Phase 3.
# FIX: Phase 2 previously only had 7 entries, missing Wyvern v1, Seaport 1.3/1.4/1.5,
# and X2Y2 v1/v2. Blocks whose only relevant transactions targeted those missing
# contracts were silently skipped by _count_relevant_txs(), creating gaps in
# blocks/buy/ that Phase 3 would see as missing_attacker_blocks (false negatives).
# AUTHORITATIVE marketplace list — verified on Etherscan and OpenSea canonical deployment docs.
# Consistent across Phase 1, Phase 2, Phase 3.
# Seaport versions: 1.1–1.5 only. 1.6 excluded (deployed post study range block 15,537,394).
# X2Y2: single exchange contract only (0x74312363...eed3 verified via X2Y2 deployer on Etherscan).
#   Previous 0xd112466... was unverified and removed.
# Seaport 1.2: restored — canonical deployment confirmed via OpenSea docs.
# Seaport 1.3: address corrected from 0x0000000000000068... (that was Seaport 1.6) to
#              0x0000000000000ad24e80... (confirmed via OpenSea canonical deployment table).
NFT_MARKETPLACES = {
    "0x7be8076f4ea4a4ad08075c2508e481d6c946d12b",  # OpenSea Wyvern v1
    "0x7f268357a8c2552623316e2562d90e642bb538e5",  # OpenSea Wyvern v2
    "0x00000000006c3852cbef3e08e8df289169ede581",  # OpenSea Seaport 1.1
    "0x00000000000006c7676171937c444f6bde3d6282",  # OpenSea Seaport 1.2
    "0x0000000000000ad24e80fd803c6ac37206a45f15",  # OpenSea Seaport 1.3  [FIX: was wrong addr]
    "0x00000000000001ad428e4906ae43d8f9852d0dd6",  # OpenSea Seaport 1.4
    "0x00000000000000adc04c56bf30ac9d3c0aaf14dc",  # OpenSea Seaport 1.5
    "0x59728544b08ab483533076417fbbb2fd0b17ce3a",  # LooksRare Exchange v1
    "0x74312363e45dcaba76c59ec49a7aa8a65a67eed3",  # X2Y2 Exchange        [FIX: corrected address]
    "0xb47e3cd837ddf8e4c57f05d70ab865de6e193bbb",  # CryptoPunks Native marketplace
    "0x830bd73e4184cef73443c15111a1df14e495c706",  # Nouns Auction House proxy
    "0x55e0f7a3bb39a28bd7bcc458e04b3cf00ad3219e",  # Lil Nouns Auction House proxy
}

# Collection scopes split to match Phase 1 NFT_COLLECTIONS_BUY / NFT_COLLECTIONS_MINT.
# Pre-filter uses scan-type-specific union with NFT_MARKETPLACES via _all_nft_targets().
NFT_COLLECTIONS_BUY = {
    "0xbc4ca0eda7647a8ab7c2061c2e118a18a936f13d",  # BAYC
    "0xb7f7f6c52f2e2fdb1963eab30438024864c313f6",  # CryptoPunks Wrapper
    "0x60e4d786628fea6478f785a6d7e704777c86a7c6",  # MAYC
    "0xed5af388653567af2f388e6224dc7c4b3241c544",  # Azuki
    "0x49cf6f5d44e70224e2e23fdcdd2c053f30ada28b",  # CloneX
    "0x34d85c9cdeb23fa97cb08333b511ac86e1c4e258",  # Otherdeed (buy displacement only)
}

NFT_COLLECTIONS_MINT = {
    "0xbc4ca0eda7647a8ab7c2061c2e118a18a936f13d",  # BAYC
    "0xa7d8d9ef8d8ce8992df33d8b8cf4aebabd5bd270",  # ArtBlocks (mint pipeline only)
    "0x60e4d786628fea6478f785a6d7e704777c86a7c6",  # MAYC
    "0xed5af388653567af2f388e6224dc7c4b3241c544",  # Azuki
   # "0x49cf6f5d44e70224e2e23fdcdd2c053f30ada28b",  # CloneX
    # Otherdeed excluded — KYC-gated + ApeCoin payment; incompatible with mint sniping
    # CryptoPunks_Wrap excluded — wrapping is not a mint (Phase 1 rationale)
}


def _all_nft_targets(scan_type: str) -> set:
    if scan_type == "MINT":
        return NFT_MARKETPLACES | NFT_COLLECTIONS_MINT
    return NFT_MARKETPLACES | NFT_COLLECTIONS_BUY
MIN_RELEVANT_TXS = 1      # <-- CHANGE 1: lowered from 2 to 1

# Adjacent block configuration
ADJACENT_OFFSETS         = [-5, -4, -3, -2, -1, 1, 2, 3]   # BUY: wide window
ADJACENT_OFFSETS_MINT    = [1, 2, 3]                         # MINT: forward only (attacker comes before victim)
ADJACENT_OFFSETS_AUCTION = [1, 2, 3]                         # AUCTION: forward only (reactive overbid in N+1..N+3)
BLOCK_RANGE_MIN = 12_000_000   # approximate start of studied range
BLOCK_RANGE_MAX = 17_500_000

# ─────────────────────────────────────────────────────────────
# LOGGING
# ─────────────────────────────────────────────────────────────
os.makedirs(OUTPUT_DIR,         exist_ok=True)
os.makedirs(BLOCKS_BUY_DIR,     exist_ok=True)
os.makedirs(BLOCKS_MINT_DIR,    exist_ok=True)
os.makedirs(BLOCKS_PUNKS_DIR,   exist_ok=True)
os.makedirs(BLOCKS_AUCTION_DIR, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler(LOG_FILE, encoding="utf-8"),
        logging.StreamHandler(sys.stdout),
    ],
)
log = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────
# RATE LIMITER
# ─────────────────────────────────────────────────────────────
class RateLimiter:
    def __init__(self, rps: float = REQUESTS_PER_SEC):
        self._lock     = threading.Lock()
        self._last     = 0.0
        self._interval = 1.0 / rps

    def wait(self):
        with self._lock:
            gap = self._interval - (time.time() - self._last)
            if gap > 0:
                time.sleep(gap)
            self._last = time.time()

# ─────────────────────────────────────────────────────────────
# RPC CLIENT – with 401 fatal handler
# ─────────────────────────────────────────────────────────────
_rpc_id      = 0
_rpc_id_lock = threading.Lock()

def _next_id() -> int:
    global _rpc_id
    with _rpc_id_lock:
        _rpc_id += 1
        return _rpc_id

class RpcClient:
    def __init__(self, url: str, rl: RateLimiter):
        self.url = url
        self.rl  = rl
        self._s  = req_lib.Session()
        self._s.headers.update({"Content-Type": "application/json"})

    def _call(self, method: str, params: list) -> Any:
        payload = {
            "jsonrpc": "2.0",
            "method":  method,
            "params":  params,
            "id":      _next_id(),
        }
        delay    = RETRY_BASE_DELAY
        last_err = None

        for attempt in range(RETRY_ATTEMPTS):
            try:
                self.rl.wait()
                resp = self._s.post(self.url, json=payload, timeout=30)

                # 401 Unauthorized – fatal, exit immediately
                if resp.status_code == 401:
                    log.critical(
                        "\n" + "=" * 60 + "\n"
                        "RPC AUTHENTICATION FAILED (HTTP 401)\n"
                        "Your Google Blockchain RPC API key is invalid or not authorized.\n"
                        "Fix: Update the API key in RPC_URL inside the script.\n"
                        "How to get a valid key:\n"
                        "  1. Go to Google Cloud Console\n"
                        "  2. Enable 'Blockchain Node Engine API'\n"
                        "  3. Create an API key (or use existing)\n"
                        "  4. Put the new endpoint (with its key) in ETH_RPC_URL\n"
                        "=" * 60
                    )
                    sys.exit(1)

                if resp.status_code != 200:
                    log.warning(f"HTTP {resp.status_code} [{method}]: {resp.text[:200]}")
                    resp.raise_for_status()

                data = resp.json()
                if "error" in data:
                    err = data["error"]
                    raise ValueError(f"RPC {err.get('code')}: {err.get('message')}")
                return data.get("result")

            except Exception as e:
                last_err = e
                msg = str(e).lower()
                is_rate = any(k in msg for k in ("429", "rate", "quota", "exhausted", "limit"))
                if attempt == RETRY_ATTEMPTS - 1:
                    break
                sleep_t = min(delay * (3 if is_rate else 1), RETRY_MAX_DELAY)
                log.warning(f"[{method}] attempt {attempt+1}/{RETRY_ATTEMPTS}: {str(e)[:120]} -> retry {sleep_t:.1f}s")
                time.sleep(sleep_t)
                delay = min(delay * 2, RETRY_MAX_DELAY)

        log.error(f"[{method}] failed after {RETRY_ATTEMPTS} attempts: {last_err}")
        return None

    def get_block(self, block_number: int) -> Optional[Dict]:
        try:
            return self._call("eth_getBlockByNumber", [hex(block_number), True])
        except Exception as e:
            log.error(f"getBlock [{block_number}]: {e}")
            return None

    def get_block_receipts(self, block_number: int) -> List[Dict]:
        try:
            result = self._call("eth_getBlockReceipts", [hex(block_number)])
            return result or []
        except Exception as e:
            log.error(f"getBlockReceipts [{block_number}]: {e}")
            return []

# ─────────────────────────────────────────────────────────────
# UTILITIES (unchanged)
# ─────────────────────────────────────────────────────────────
def _hex_to_int(val: Any) -> int:
    if val is None or val in ("", "0x"):
        return 0
    if isinstance(val, int):
        return val
    try:
        s = str(val).strip().lower()
        return int(s, 16) if s.startswith("0x") else int(s)
    except (ValueError, TypeError):
        return 0

def _norm(addr: Any) -> str:
    return str(addr).strip().lower() if addr else ""

def _block_path(block_number: int, scan_type: str) -> str:
    if scan_type == "BUY":
        d = BLOCKS_BUY_DIR
    elif scan_type == "MINT":
        d = BLOCKS_MINT_DIR
    elif scan_type == "PUNKS":
        d = BLOCKS_PUNKS_DIR
    elif scan_type == "AUCTION":
        d = BLOCKS_AUCTION_DIR
    else:
        d = BLOCKS_BUY_DIR
    return os.path.join(d, f"block_{block_number}.json")

def _atomic_write(path: str, data: Any):
    tmp = path + f".{threading.get_ident()}.tmp"
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(data, f)
        if os.path.exists(path):
            os.remove(path)
        os.replace(tmp, path)
    except Exception as e:
        try:
            if os.path.exists(tmp):
                os.remove(tmp)
        except Exception:
            pass
        raise e

# ─────────────────────────────────────────────────────────────
# PRE-FILTER (unchanged except threshold is now 1)
# ─────────────────────────────────────────────────────────────
def _count_relevant_txs(txs: List[Dict], scan_type: str) -> int:
    targets = _all_nft_targets(scan_type)
    count = 0
    for tx in txs or []:
        to = _norm(tx.get("to"))
        if to in targets:
            count += 1
    return count

def _applies_candidate_prefilter(fetch_type: str) -> bool:
    """Only strict tx.to pre-filter on normal candidate fetches — not gap-fill or adjacent."""
    return fetch_type == "candidate"

def _build_receipt_map(receipts: List[Dict]) -> Dict[str, Dict]:
    rmap = {}
    for r in receipts or []:
        h = _norm(r.get("transactionHash"))
        if not h:
            continue
        rmap[h] = {
            "transactionHash": h,
            "status": r.get("status", "0x1"),
            "gasUsed": r.get("gasUsed", "0x0"),
            "effectiveGasPrice": r.get("effectiveGasPrice", "0x0"),
            "from": _norm(r.get("from")),
            "to": _norm(r.get("to")),
            "logs": r.get("logs", []),
        }
    return rmap

def _clean_tx(tx: Dict) -> Dict:
    return {
        "hash": _norm(tx.get("hash")),
        "from": _norm(tx.get("from")),
        "to": _norm(tx.get("to")),
        "gasPrice": tx.get("gasPrice", "0x0"),
        "maxFeePerGas": tx.get("maxFeePerGas"),
        "maxPriorityFeePerGas": tx.get("maxPriorityFeePerGas"),
        "blockNumber": tx.get("blockNumber", "0x0"),
        "transactionIndex": tx.get("transactionIndex", "0x0"),
        "input": tx.get("input", "0x"),
        "gas": tx.get("gas", "0x0"),
        "nonce": tx.get("nonce", "0x0"),
        "value": tx.get("value", "0x0"),
        "type": tx.get("type", "0x0"),
    }

# ─────────────────────────────────────────────────────────────
# FETCH FUNCTION (candidate blocks) – now adds fetch_type="candidate"
# ─────────────────────────────────────────────────────────────
def fetch_block(block_number: int,
                scan_type: str,
                collections: List[str],
                client: RpcClient,
                fetch_type: str = "candidate",
                adjacent_to: List[int] = None) -> Optional[str]:
    path = _block_path(block_number, scan_type)
    if os.path.exists(path):
        return path

    block = client.get_block(block_number)
    if not block:
        return None

    txs = block.get("transactions") or []
    if not txs and _applies_candidate_prefilter(fetch_type):
        return None

    relevant_count = _count_relevant_txs(txs, scan_type)
    if _applies_candidate_prefilter(fetch_type) and relevant_count < MIN_RELEVANT_TXS:
        return None

    receipts = client.get_block_receipts(block_number)

    clean_txs = [_clean_tx(tx) for tx in txs]
    receipt_map = _build_receipt_map(receipts)

    record = {
        "block_number": block_number,
        "scan_type": scan_type,
        "collections": [c.lower() for c in collections],
        "timestamp": _hex_to_int(block.get("timestamp", 0)),
        "tx_count": len(txs),
        "relevant_txs": relevant_count if fetch_type != "adjacent_temporal_window" else len(txs),
        "transactions": clean_txs,
        "receipt_map": receipt_map,
        "fetched_at": datetime.now().isoformat(),
        "fetch_type": fetch_type,            # <-- CHANGE 2: added field
    }
    if fetch_type == "adjacent_temporal_window" and adjacent_to:
        record["adjacent_to_blocks"] = adjacent_to   # list of candidate block numbers

    _atomic_write(path, record)
    return path

# ─────────────────────────────────────────────────────────────
# CHECKPOINT (candidate blocks, unchanged)
# ─────────────────────────────────────────────────────────────
class Checkpoint:
    def __init__(self, path: str):
        self.path = path
        self._lock = threading.Lock()
        self._d = self._load()

    def _load(self) -> Dict:
        if os.path.exists(self.path):
            try:
                with open(self.path) as f:
                    return json.load(f)
            except Exception:
                pass
        return {"done_blocks": {}, "failed_blocks": {}, "started_at": datetime.now().isoformat()}

    def save(self):
        with self._lock:
            self._d["updated_at"] = datetime.now().isoformat()
            tmp = self.path + f".{threading.get_ident()}.tmp"
            try:
                with open(tmp, "w", encoding="utf-8") as f:
                    json.dump(self._d, f, indent=2)
                if os.path.exists(self.path):
                    os.remove(self.path)
                os.replace(tmp, self.path)
            except Exception as e:
                try:
                    if os.path.exists(tmp):
                        os.remove(tmp)
                except Exception:
                    pass
                log.warning(f"Checkpoint save failed: {e}")

    def _key(self, scan_type: str, block_number: int) -> str:
        return f"{scan_type}:{block_number}"

    def is_done(self, scan_type: str, block_number: int) -> bool:
        key = self._key(scan_type, block_number)
        with self._lock:
            return self._d["done_blocks"].get(key, False)

    def is_failed(self, scan_type: str, block_number: int) -> bool:
        key = self._key(scan_type, block_number)
        with self._lock:
            return self._d.get("failed_blocks", {}).get(key, False)

    def mark_done(self, scan_type: str, block_number: int):
        key = self._key(scan_type, block_number)
        with self._lock:
            self._d["done_blocks"][key] = True
            failed = self._d.setdefault("failed_blocks", {})
            failed.pop(key, None)

    def mark_failed(self, scan_type: str, block_number: int):
        key = self._key(scan_type, block_number)
        with self._lock:
            self._d.setdefault("failed_blocks", {})[key] = True
            self._d["done_blocks"].pop(key, None)

    @property
    def done_count(self) -> int:
        with self._lock:
            return len(self._d["done_blocks"])

# ─────────────────────────────────────────────────────────────
# FAILED BLOCKS TRACKER (retry queue persisted to disk)
# ─────────────────────────────────────────────────────────────
class FailedBlocks:
    def __init__(self, path: str):
        self.path = path
        self._lock = threading.Lock()
        self._d = self._load()

    def _load(self) -> Dict:
        if os.path.exists(self.path):
            try:
                with open(self.path, encoding="utf-8") as f:
                    return json.load(f)
            except Exception:
                pass
        return {}

    def save(self):
        with self._lock:
            tmp = self.path + f".{threading.get_ident()}.tmp"
            try:
                with open(tmp, "w", encoding="utf-8") as f:
                    json.dump(self._d, f, indent=2)
                if os.path.exists(self.path):
                    os.remove(self.path)
                os.replace(tmp, self.path)
            except Exception as e:
                try:
                    if os.path.exists(tmp):
                        os.remove(tmp)
                except Exception:
                    pass
                log.warning(f"Failed blocks save failed: {e}")

    def record(self, scan_type: str, block_number: int, collections: List[str]):
        key = f"{scan_type}:{block_number}"
        with self._lock:
            self._d[key] = {
                "scan_type": scan_type,
                "block_number": block_number,
                "collections": collections,
                "failed_at": datetime.now().isoformat(),
            }

    def remove(self, scan_type: str, block_number: int):
        key = f"{scan_type}:{block_number}"
        with self._lock:
            self._d.pop(key, None)

    def get_retry_jobs(self, scan_type_filter: Optional[str] = None) -> List[Tuple[int, str, List[str]]]:
        with self._lock:
            entries = list(self._d.values())
        jobs = []
        for entry in entries:
            scan_type = entry["scan_type"]
            if scan_type_filter and scan_type != scan_type_filter:
                continue
            bn = entry["block_number"]
            if not os.path.exists(_block_path(bn, scan_type)):
                colls = entry.get("collections", [])
                jobs.append((bn, scan_type, colls))
        return jobs

    @property
    def count(self) -> int:
        with self._lock:
            return len(self._d)

# ─────────────────────────────────────────────────────────────
# CHECKPOINT FOR ADJACENT BLOCKS (new)
# ─────────────────────────────────────────────────────────────
class AdjacentCheckpoint:
    def __init__(self, path: str):
        self.path = path
        self._lock = threading.Lock()
        self._d = self._load()

    def _load(self) -> Dict:
        if os.path.exists(self.path):
            try:
                with open(self.path) as f:
                    return json.load(f)
            except Exception:
                pass
        return {"done_adjacent": {}, "failed_adjacent": {}, "started_at": datetime.now().isoformat()}

    def save(self):
        with self._lock:
            self._d["updated_at"] = datetime.now().isoformat()
            tmp = self.path + f".{threading.get_ident()}.tmp"
            try:
                with open(tmp, "w", encoding="utf-8") as f:
                    json.dump(self._d, f, indent=2)
                if os.path.exists(self.path):
                    os.remove(self.path)
                os.replace(tmp, self.path)
            except Exception as e:
                try:
                    if os.path.exists(tmp):
                        os.remove(tmp)
                except Exception:
                    pass
                log.warning(f"Adjacent checkpoint save failed: {e}")

    def is_done(self, block_number: int) -> bool:
        with self._lock:
            return self._d["done_adjacent"].get(str(block_number), False)

    def is_failed(self, block_number: int) -> bool:
        with self._lock:
            return self._d["failed_adjacent"].get(str(block_number), False)

    def mark_done(self, block_number: int):
        key = str(block_number)
        with self._lock:
            self._d["done_adjacent"][key] = True
            self._d.setdefault("failed_adjacent", {}).pop(key, None)

    def mark_failed(self, block_number: int):
        key = str(block_number)
        with self._lock:
            self._d.setdefault("failed_adjacent", {})[key] = True
            self._d["done_adjacent"].pop(key, None)

    def failed_without_file_count(self, scan_type: str = "BUY") -> int:
        with self._lock:
            failed = self._d.get("failed_adjacent", {})
            return sum(
                1 for key in failed
                if not os.path.exists(_block_path(int(key), scan_type))
            )

# ─────────────────────────────────────────────────────────────
# STATS (unchanged + new adjacent stats)
# ─────────────────────────────────────────────────────────────
class Stats:
    def __init__(self):
        self._lock = threading.Lock()
        self.d = {
            "total_candidate_blocks": 0,
            "blocks_fetched": 0,
            "blocks_saved": 0,
            "blocks_filtered_out": 0,
            "blocks_failed": 0,
            "api_calls_made": 0,
            "BUY_saved": 0,
            "MINT_saved": 0,
            "PUNKS_saved": 0,
            "AUCTION_saved": 0,
            "failed_blocks_pending": 0,
            "failed_blocks_retried": 0,
            "failed_blocks_recovered": 0,
            "started_at": datetime.now().isoformat(),
            "adjacent_block_stats": {   # <-- CHANGE 3: added section
                "total_candidate_blocks_processed": 0,
                "adjacent_blocks_generated": 0,
                "adjacent_blocks_already_saved": 0,
                "adjacent_blocks_fetched": 0,
                "adjacent_blocks_failed": 0,
                "adjacent_blocks_retried": 0,
                "adjacent_api_calls": 0,
                "adjacent_runtime_seconds": 0,
            }
        }

    def inc(self, key: str, n: int = 1):
        with self._lock:
            self.d[key] = self.d.get(key, 0) + n

    def inc_adjacent(self, key: str, n: int = 1):
        with self._lock:
            self.d["adjacent_block_stats"][key] = self.d["adjacent_block_stats"].get(key, 0) + n

    def save(self, path: str):
        with self._lock:
            self.d["updated_at"] = datetime.now().isoformat()
            with open(path, "w", encoding="utf-8") as f:
                json.dump(self.d, f, indent=2)

# ─────────────────────────────────────────────────────────────
# ADJACENT BLOCK FETCH PHASE (BUY, MINT, AUCTION)
# ─────────────────────────────────────────────────────────────
def fetch_adjacent_blocks_for(
        scan_type: str,
        offsets: list,
        client: "RpcClient",
        checkpoint_adj: "AdjacentCheckpoint",
        stats: "Stats",
        saved_candidate_blocks: Set[int],
):
    """
    Generic adjacent block fetcher — works for BUY, MINT, or AUCTION.
    Fetches blocks at (candidate_block + offset) for each offset in offsets.
    Saves blocks into the correct scan_type directory (blocks/buy, blocks/mint, blocks/auction).
    """
    label = f"Adjacent-{scan_type}"
    log.info("\n" + "=" * 60)
    log.info(f"PHASE 2 – Adjacent block fetch ({scan_type} temporal window)")
    log.info(f"Offsets: {offsets}")
    log.info(f"Generating adjacent block numbers for each saved {scan_type} candidate...")

    # Step 1: generate all adjacent block numbers
    adjacent_set = set()
    for bn in saved_candidate_blocks:
        for offset in offsets:
            adj = bn + offset
            if adj < BLOCK_RANGE_MIN or adj > BLOCK_RANGE_MAX:
                continue
            adjacent_set.add(adj)

    total_generated = len(adjacent_set)
    stats.inc_adjacent("adjacent_blocks_generated", total_generated)
    log.info(f"Generated {total_generated:,} unique adjacent block numbers")

    # Step 2: skip blocks already on disk; retry previously failed
    already_saved = 0
    previously_failed = 0
    to_fetch = []
    for adj in adjacent_set:
        path = _block_path(adj, scan_type)
        if os.path.exists(path):
            already_saved += 1
            if checkpoint_adj.is_failed(adj) or not checkpoint_adj.is_done(adj):
                checkpoint_adj.mark_done(adj)
            continue
        if checkpoint_adj.is_done(adj):
            checkpoint_adj.mark_failed(adj)
        if checkpoint_adj.is_failed(adj):
            previously_failed += 1
        to_fetch.append(adj)

    stats.inc_adjacent("adjacent_blocks_already_saved", already_saved)
    stats.inc_adjacent("adjacent_blocks_retried", previously_failed)
    log.info(f"Already saved (on disk): {already_saved:,}")
    log.info(f"Previously failed, retrying: {previously_failed:,}")
    log.info(f"Remaining to fetch: {len(to_fetch):,}")

    if not to_fetch:
        log.info(f"No new {scan_type} adjacent blocks to fetch.")
        return

    # Step 3: fetch adjacent blocks
    # Optimization: if block already exists in another scan_type folder, copy it
    # instead of re-fetching from the API. Avoids duplicate API calls.
    OTHER_SCAN_TYPES = [s for s in ["BUY", "MINT", "AUCTION"] if s != scan_type]

    def _fetch_adjacent(adj_bn: int) -> Tuple[int, bool]:
        target_path = _block_path(adj_bn, scan_type)

        # Check other folders first
        for other in OTHER_SCAN_TYPES:
            other_path = _block_path(adj_bn, other)
            if os.path.exists(other_path):
                try:
                    shutil.copy2(other_path, target_path)
                    log.debug(f"Copied block {adj_bn} from {other} → {scan_type}")
                    return adj_bn, True
                except Exception as e:
                    log.warning(f"Copy failed for block {adj_bn} ({other}→{scan_type}): {e}")
                    # Fall through to API fetch

        # Not found anywhere — fetch from API
        adj_to = [bn for bn in saved_candidate_blocks
                  if abs(bn - adj_bn) in set(abs(o) for o in offsets)]
        path = fetch_block(adj_bn, scan_type, [], client,
                           fetch_type="adjacent_temporal_window",
                           adjacent_to=adj_to)
        return adj_bn, path is not None

    log.info(f"Fetching {len(to_fetch):,} {scan_type} adjacent blocks (2 API calls each)...")
    start_time = time.time()
    done = 0
    fetched_ok = 0
    failed = 0

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
        futs = {ex.submit(_fetch_adjacent, bn): bn for bn in to_fetch}
        for fut in as_completed(futs):
            bn = futs[fut]
            try:
                _, success = fut.result()
                if success:
                    fetched_ok += 1
                    checkpoint_adj.mark_done(bn)
                    stats.inc_adjacent("adjacent_blocks_fetched")
                else:
                    failed += 1
                    checkpoint_adj.mark_failed(bn)
                    stats.inc_adjacent("adjacent_blocks_failed")
                stats.inc_adjacent("adjacent_api_calls", 2)
                done += 1
                if done % 200 == 0:
                    checkpoint_adj.save()
                    stats.save(STATS_FILE)
                    log.info(f"[{label}] {done:,}/{len(to_fetch):,} | ok={fetched_ok:,} fail={failed:,}")
            except Exception as e:
                failed += 1
                checkpoint_adj.mark_failed(bn)
                log.error(f"{label} block {bn}: {e}")

    checkpoint_adj.save()
    elapsed = time.time() - start_time
    stats.inc_adjacent("adjacent_runtime_seconds", int(elapsed))
    log.info(f"[{label} complete] {fetched_ok:,} saved, {failed:,} failed in {elapsed:.1f}s")

def fetch_adjacent_blocks(client: RpcClient, checkpoint_adj: AdjacentCheckpoint,
                          stats: Stats, saved_buy_blocks: Set[int]):
    """BUY adjacent blocks — thin wrapper around fetch_adjacent_blocks_for."""
    fetch_adjacent_blocks_for(
        scan_type="BUY",
        offsets=list(ADJACENT_OFFSETS),
        client=client,
        checkpoint_adj=checkpoint_adj,
        stats=stats,
        saved_candidate_blocks=saved_buy_blocks,
    )

# ─────────────────────────────────────────────────────────────
# CANDIDATE PHASE HELPERS
# ─────────────────────────────────────────────────────────────
def _collect_saved_buy_blocks(
        buy_candidates: Dict[int, Dict],
        saved_this_run: Set[int],
) -> Set[int]:
    """All BUY candidate blocks with a file on disk — used for adjacent window generation."""
    result = set(saved_this_run)
    for bn in buy_candidates:
        if os.path.exists(_block_path(bn, "BUY")):
            result.add(bn)
    return result

def _collect_saved_blocks(
        candidates: Dict[int, Dict],
        scan_type: str,
) -> Set[int]:
    """Generic version: all candidate blocks of given scan_type with a file on disk."""
    result = set()
    for bn in candidates:
        if os.path.exists(_block_path(bn, scan_type)):
            result.add(bn)
    return result

def _extract_collections(meta: Dict) -> List[str]:
    colls = meta.get("hot_collections", meta.get("collections", []))
    if isinstance(colls, dict):
        colls = list(colls.keys())
    return colls

def _build_candidate_jobs(
        candidates: Dict[int, Dict],
        scan_type: str,
        checkpoint: Checkpoint,
) -> List[Tuple[int, str, List[str]]]:
    jobs = []
    for bn, meta in candidates.items():
        path = _block_path(bn, scan_type)
        if os.path.exists(path):
            if not checkpoint.is_done(scan_type, bn):
                checkpoint.mark_done(scan_type, bn)
            continue
        if checkpoint.is_done(scan_type, bn):
            # Stale entry from old runs that marked done without saving — retry
            checkpoint.mark_failed(scan_type, bn)
        jobs.append((bn, scan_type, _extract_collections(meta)))
    return jobs

def _process_candidate_jobs(
        jobs: List[Tuple[int, str, List[str]]],
        label: str,
        client: RpcClient,
        checkpoint: Checkpoint,
        failed_blocks: FailedBlocks,
        stats: Stats,
        saved_buy_blocks: Optional[Set[int]] = None,
        fetch_type: str = "candidate",
) -> int:
    if not jobs:
        log.info(f"{label} jobs to fetch: 0")
        return 0

    if fetch_type == "gap_fill":
        log.info(f"{label} jobs to fetch (gap-fill, no pre-filter): {len(jobs):,}")
    else:
        log.info(f"{label} jobs to fetch: {len(jobs):,}")

    def _work_candidate(job):
        bn, scan_type, colls = job
        result = fetch_block(bn, scan_type, colls, client, fetch_type=fetch_type)
        return bn, scan_type, colls, result

    done = 0
    last_save = 0
    phase_saved = 0

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
        futs = {ex.submit(_work_candidate, job): job for job in jobs}
        for fut in as_completed(futs):
            job = futs[fut]
            bn, scan_type, _ = job
            try:
                _, scan_type, colls, result = fut.result()
                stats.inc("blocks_fetched")
                stats.inc("api_calls_made", 2)
                if result:
                    stats.inc("blocks_saved")
                    stats.inc(f"{scan_type}_saved")
                    phase_saved += 1
                    checkpoint.mark_done(scan_type, bn)
                    failed_blocks.remove(scan_type, bn)
                    if scan_type == "BUY" and saved_buy_blocks is not None:
                        saved_buy_blocks.add(bn)
                else:
                    stats.inc("blocks_filtered_out")
                    checkpoint.mark_failed(scan_type, bn)
                    failed_blocks.record(scan_type, bn, colls)
                done += 1
                if done - last_save >= SAVE_EVERY_N:
                    checkpoint.save()
                    failed_blocks.save()
                    stats.save(STATS_FILE)
                    last_save = done
                    pct = done / len(jobs) * 100
                    log.info(
                        f"[{label}] {done:,}/{len(jobs):,} ({pct:.1f}%) | "
                        f"saved={stats.d['blocks_saved']:,} filtered={stats.d['blocks_filtered_out']:,}"
                    )
            except Exception as e:
                stats.inc("blocks_failed")
                checkpoint.mark_failed(scan_type, bn)
                failed_blocks.record(scan_type, bn, job[2])
                log.error(f"Block {bn} ({scan_type}): {e}")

    checkpoint.save()
    failed_blocks.save()
    return phase_saved

def _retry_failed_blocks(
        client: RpcClient,
        checkpoint: Checkpoint,
        failed_blocks: FailedBlocks,
        stats: Stats,
        saved_buy_blocks: Optional[Set[int]] = None,
        scan_type_filter: Optional[str] = None,
):
    retry_jobs = failed_blocks.get_retry_jobs(scan_type_filter)
    stats.d["failed_blocks_pending"] = failed_blocks.count
    if not retry_jobs:
        log.info("No failed blocks to retry.")
        return

    log.info(f"\n[RETRY] Retrying {len(retry_jobs):,} previously failed blocks...")
    stats.inc("failed_blocks_retried", len(retry_jobs))

    def _work_retry(job):
        bn, scan_type, colls = job
        # gap_fill: save blocks that previously failed the tx.to pre-filter
        result = fetch_block(bn, scan_type, colls, client, fetch_type="gap_fill")
        return bn, scan_type, colls, result

    recovered = 0
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
        futs = {ex.submit(_work_retry, job): job for job in retry_jobs}
        for fut in as_completed(futs):
            job = futs[fut]
            bn, scan_type, _ = job
            try:
                _, scan_type, colls, result = fut.result()
                stats.inc("blocks_fetched")
                stats.inc("api_calls_made", 2)
                if result:
                    recovered += 1
                    stats.inc("blocks_saved")
                    stats.inc(f"{scan_type}_saved")
                    checkpoint.mark_done(scan_type, bn)
                    failed_blocks.remove(scan_type, bn)
                    if scan_type == "BUY" and saved_buy_blocks is not None:
                        saved_buy_blocks.add(bn)
                else:
                    checkpoint.mark_failed(scan_type, bn)
                    failed_blocks.record(scan_type, bn, colls)
            except Exception as e:
                stats.inc("blocks_failed")
                checkpoint.mark_failed(scan_type, bn)
                failed_blocks.record(scan_type, bn, job[2])
                log.error(f"[RETRY] Block {bn} ({scan_type}): {e}")

    checkpoint.save()
    failed_blocks.save()
    stats.inc("failed_blocks_recovered", recovered)
    stats.d["failed_blocks_pending"] = failed_blocks.count
    log.info(f"[RETRY] Recovered {recovered:,}/{len(retry_jobs):,} | still pending: {failed_blocks.count:,}")

# ─────────────────────────────────────────────────────────────
# GAP DETECTION — finds candidate blocks missing from disk
# ─────────────────────────────────────────────────────────────
def detect_missing_candidate_blocks(
        candidates: dict,
        scan_type: str,
        checkpoint: "Checkpoint",
) -> list:
    """
    Cross-reference the Phase 1 candidate block list against what is
    actually present on disk in the blocks/<scan_type>/ directory.

    Returns a list of (block_number, scan_type, collections) jobs for
    blocks that are in the candidate list but have no file on disk.

    This catches blocks that were silently skipped by a previous run of
    Phase 2 due to the narrower NFT_MARKETPLACES list (Fix 5a): those
    blocks were filtered out by _count_relevant_txs() and never saved,
    but were never recorded as failed either — they simply have no file.

    Safe to call on every run — if all files are present, the returned
    list is empty and nothing is fetched.
    """
    missing = []
    for bn, meta in candidates.items():
        path = _block_path(bn, scan_type)
        if not os.path.exists(path):
            colls = _extract_collections(meta)
            missing.append((bn, scan_type, colls))
            # Mark as not-done so it is processed normally
            if checkpoint.is_done(scan_type, bn):
                checkpoint.mark_failed(scan_type, bn)
    return missing


# ─────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────
def run(auction_only: bool = False):
    t0 = time.time()
    log.info("=" * 60)
    log.info("Script 2 -- NFT Block Fetcher (Google RPC) with Adjacent Fetch")
    if auction_only:
        log.info("Mode: AUCTION blocks only (skipping BUY/MINT/PUNKS/adjacent)")
    log.info(f"RPC: {RPC_URL[:80]}...")
    log.info(f"Input:  {S1_OUTPUT_DIR}")
    log.info(f"Output: {OUTPUT_DIR}")
    log.info(f"Rate:   {REQUESTS_PER_SEC} RPS, {MAX_WORKERS} workers")
    log.info("=" * 60)

    def _load_candidates(path: str) -> Dict[int, Dict]:
        if path in ("/dev/null", "nul"):
            return {}
        if not os.path.exists(path):
            log.error(f"Candidates file not found: {path}")
            return {}
        with open(path, encoding="utf-8") as f:
            raw = json.load(f)
        return {int(k): v for k, v in raw.items()}

    buy_candidates     = _load_candidates(BUY_CANDIDATES_FILE)
    mint_candidates    = _load_candidates(MINT_CANDIDATES_FILE)
    punks_candidates   = _load_candidates(PUNKS_CANDIDATES_FILE)
    auction_candidates = _load_candidates(AUCTION_CANDIDATES_FILE)

    log.info(f"Loaded {len(buy_candidates):,} BUY candidate blocks")
    log.info(f"Loaded {len(mint_candidates):,} MINT candidate blocks")
    log.info(f"Loaded {len(punks_candidates):,} PUNKS candidate blocks")
    log.info(f"Loaded {len(auction_candidates):,} AUCTION candidate blocks")

    total = (
        len(buy_candidates) + len(mint_candidates)
        + len(punks_candidates) + len(auction_candidates)
    )
    log.info(f"Total: {total:,} blocks to process")
    log.info(f"Estimated API calls: {total * 2:,} (both methods cost 1 unit each)")

    rl = RateLimiter(REQUESTS_PER_SEC)
    client = RpcClient(RPC_URL, rl)
    checkpoint = Checkpoint(CHECKPOINT_FILE)
    failed_blocks = FailedBlocks(FAILED_BLOCKS_FILE)
    stats = Stats()
    stats.d["total_candidate_blocks"] = total

    saved_buy_blocks = set()

    if not auction_only:
        # ── PHASE 1A: Candidate BUY blocks ──────────────────────────
        log.info(f"BUY checkpoint done count: {checkpoint.done_count:,}")
        jobs_buy = _build_candidate_jobs(buy_candidates, "BUY", checkpoint)

        # GAP FILL: detect BUY candidate blocks missing from disk due to
        # the previously narrower NFT_MARKETPLACES list (Fix 5a).
        # Blocks only containing Wyvern v1, Seaport 1.3/1.4/1.5, or X2Y2
        # transactions were silently filtered out — not failed, just absent.
        gap_buy = detect_missing_candidate_blocks(buy_candidates, "BUY", checkpoint)
        gap_buy_bns = {j[0] for j in gap_buy}
        jobs_buy_gap = list(gap_buy)
        if gap_buy:
            log.info(
                f"[GAP FILL] {len(gap_buy):,} BUY candidate blocks missing from disk "
                f"— will fetch without pre-filter"
            )
            jobs_buy = [j for j in jobs_buy if j[0] not in gap_buy_bns]
        else:
            log.info("[GAP FILL] No missing BUY candidate blocks — disk is complete")
            jobs_buy_gap = []

        _process_candidate_jobs(jobs_buy, "BUY", client, checkpoint, failed_blocks, stats, saved_buy_blocks)
        if jobs_buy_gap:
            _process_candidate_jobs(
                jobs_buy_gap, "BUY-gap", client, checkpoint, failed_blocks, stats,
                saved_buy_blocks, fetch_type="gap_fill",
            )

        # ── PHASE 1B: Candidate MINT blocks ──────────────────────────
        jobs_mint = _build_candidate_jobs(mint_candidates, "MINT", checkpoint)
        gap_mint = detect_missing_candidate_blocks(mint_candidates, "MINT", checkpoint)
        gap_mint_bns = {j[0] for j in gap_mint}
        jobs_mint_gap = list(gap_mint)
        if gap_mint:
            log.info(
                f"[GAP FILL] {len(gap_mint):,} MINT candidate blocks missing from disk "
                f"— will fetch without pre-filter"
            )
            jobs_mint = [j for j in jobs_mint if j[0] not in gap_mint_bns]
        else:
            jobs_mint_gap = []
        _process_candidate_jobs(jobs_mint, "MINT", client, checkpoint, failed_blocks, stats)
        if jobs_mint_gap:
            _process_candidate_jobs(
                jobs_mint_gap, "MINT-gap", client, checkpoint, failed_blocks, stats,
                fetch_type="gap_fill",
            )

        # ── PHASE 1C: Candidate PUNKS blocks ─────────────────────────
        jobs_punks = _build_candidate_jobs(punks_candidates, "PUNKS", checkpoint)
        _process_candidate_jobs(jobs_punks, "PUNKS", client, checkpoint, failed_blocks, stats)

    # ── PHASE 1D: Candidate AUCTION blocks ───────────────────────
    jobs_auction = _build_candidate_jobs(auction_candidates, "AUCTION", checkpoint)
    _process_candidate_jobs(jobs_auction, "AUCTION", client, checkpoint, failed_blocks, stats)

    stats.save(STATS_FILE)

    # ── RETRY: previously failed blocks ──────────────────────────
    _retry_failed_blocks(
        client, checkpoint, failed_blocks, stats, saved_buy_blocks,
        scan_type_filter="AUCTION" if auction_only else None,
    )
    stats.save(STATS_FILE)

    # ── PHASE 2A: Adjacent blocks — BUY ──────────────────────────
    all_saved_buy = set() if auction_only else _collect_saved_buy_blocks(buy_candidates, saved_buy_blocks)
    stats.inc_adjacent("total_candidate_blocks_processed", len(all_saved_buy))

    if all_saved_buy:
        adj_checkpoint = AdjacentCheckpoint(CHECKPOINT_ADJACENT_FILE)
        pending_failed = adj_checkpoint.failed_without_file_count(scan_type="BUY")
        log.info(f"BUY blocks for adjacent window: {len(all_saved_buy):,}")
        log.info(f"Adjacent failures pending retry: {pending_failed:,}")
        fetch_adjacent_blocks(client, adj_checkpoint, stats, all_saved_buy)
        stats.save(STATS_FILE)
    else:
        log.info("No saved BUY candidate blocks, skipping adjacent fetch.")

    # ── PHASE 2B: Adjacent blocks — MINT ─────────────────────────
    # Mint sniping: attacker lands in same block or N+1..N+3.
    # Adjacent blocks forward-only (victim fails in N+1..N+3 after attacker mints).
    if not auction_only:
        all_saved_mint = _collect_saved_blocks(mint_candidates, "MINT")
        if all_saved_mint:
            adj_checkpoint_mint = AdjacentCheckpoint(CHECKPOINT_ADJACENT_MINT_FILE)
            pending_mint = adj_checkpoint_mint.failed_without_file_count(scan_type="MINT")
            log.info(f"MINT blocks for adjacent window: {len(all_saved_mint):,}")
            log.info(f"MINT adjacent failures pending retry: {pending_mint:,}")
            fetch_adjacent_blocks_for(
                scan_type="MINT",
                offsets=list(ADJACENT_OFFSETS_MINT),
                client=client,
                checkpoint_adj=adj_checkpoint_mint,
                stats=stats,
                saved_candidate_blocks=all_saved_mint,
            )
            stats.save(STATS_FILE)
        else:
            log.info("No saved MINT candidate blocks, skipping MINT adjacent fetch.")

    # ── PHASE 2C: Adjacent blocks — AUCTION ──────────────────────
    # Reactive overbid: attacker responds in N+1..N+3 after victim's bid.
    # Critical for NounsDAO where N+1 blocks often have no auction events
    # and were therefore not fetched as candidate blocks.
    # Offsets forward-only: [1, 2, 3].
    all_saved_auction = _collect_saved_blocks(auction_candidates, "AUCTION")
    if all_saved_auction:
        adj_checkpoint_auction = AdjacentCheckpoint(CHECKPOINT_ADJACENT_AUCTION_FILE)
        pending_auction = adj_checkpoint_auction.failed_without_file_count(scan_type="AUCTION")
        log.info(f"AUCTION blocks for adjacent window: {len(all_saved_auction):,}")
        log.info(f"AUCTION adjacent failures pending retry: {pending_auction:,}")
        fetch_adjacent_blocks_for(
            scan_type="AUCTION",
            offsets=list(ADJACENT_OFFSETS_AUCTION),
            client=client,
            checkpoint_adj=adj_checkpoint_auction,
            stats=stats,
            saved_candidate_blocks=all_saved_auction,
        )
        stats.save(STATS_FILE)
    else:
        log.info("No saved AUCTION candidate blocks, skipping AUCTION adjacent fetch.")

    # ── Final summary ────────────────────────────────────────────
    elapsed = time.time() - t0
    h, m, s = int(elapsed//3600), int((elapsed%3600)//60), int(elapsed%60)
    stats.d["completed_at"] = datetime.now().isoformat()
    stats.d["runtime"] = f"{h}h {m}m {s}s"
    stats.save(STATS_FILE)

    log.info("\n" + "=" * 60)
    log.info("SCRIPT 2 COMPLETE")
    log.info(f"  Candidate blocks    : {total:,}")
    log.info(f"  Blocks fetched      : {stats.d['blocks_fetched']:,}")
    log.info(f"  Blocks saved        : {stats.d['blocks_saved']:,}")
    log.info(f"    BUY blocks saved     : {stats.d['BUY_saved']:,}")
    log.info(f"    MINT blocks saved    : {stats.d['MINT_saved']:,}")
    log.info(f"    PUNKS blocks saved   : {stats.d['PUNKS_saved']:,}")
    log.info(f"    AUCTION blocks saved : {stats.d['AUCTION_saved']:,}")
    log.info(f"  Filtered out           : {stats.d['blocks_filtered_out']:,}")
    log.info(f"  Failed (exceptions)    : {stats.d['blocks_failed']:,}")
    log.info(f"  Failed blocks pending  : {stats.d.get('failed_blocks_pending', 0):,}")
    log.info(f"  Failed blocks retried  : {stats.d.get('failed_blocks_retried', 0):,}")
    log.info(f"  Failed blocks recovered: {stats.d.get('failed_blocks_recovered', 0):,}")
    log.info(f"  API calls made      : {stats.d['api_calls_made']:,}")
    log.info("\nAdjacent block stats (BUY + MINT + AUCTION combined):")
    adj = stats.d.get("adjacent_block_stats", {})
    log.info(f"  Candidate blocks processed (BUY): {adj.get('total_candidate_blocks_processed',0):,}")
    log.info(f"  Adjacent blocks generated       : {adj.get('adjacent_blocks_generated',0):,}")
    log.info(f"  Already saved on disk           : {adj.get('adjacent_blocks_already_saved',0):,}")
    log.info(f"  New adjacent blocks fetched     : {adj.get('adjacent_blocks_fetched',0):,}")
    log.info(f"  Adjacent blocks retried         : {adj.get('adjacent_blocks_retried',0):,}")
    log.info(f"  Adjacent fetch failures         : {adj.get('adjacent_blocks_failed',0):,}")
    log.info(f"  Adjacent API calls              : {adj.get('adjacent_api_calls',0):,}")
    log.info(f"  Adjacent runtime (seconds)      : {adj.get('adjacent_runtime_seconds',0):,}")
    log.info(f"  Total runtime                  : {h}h {m}m {s}s")
    log.info("=" * 60)

if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(description="Script 2 -- Fetch blocks for NFT attack detection")
    p.add_argument("--rpc", type=str, help="RPC URL override (keep your Google key)")
    p.add_argument("--s1dir", type=str, help="Script 1 output dir override")
    p.add_argument("--outdir", type=str, help="Output directory override")
    p.add_argument("--buy-only", action="store_true", help="Only fetch BUY blocks")
    p.add_argument("--mint-only", action="store_true", help="Only fetch MINT blocks")
    p.add_argument("--auction-only", action="store_true", help="Only fetch AUCTION blocks (Nouns + Lil Nouns)")
    args = p.parse_args()

    if args.rpc:
        RPC_URL = args.rpc
    if args.s1dir:
        S1_OUTPUT_DIR = args.s1dir
        BUY_CANDIDATES_FILE     = os.path.join(S1_OUTPUT_DIR, "candidate_blocks_buy.json")
        MINT_CANDIDATES_FILE    = os.path.join(S1_OUTPUT_DIR, "candidate_blocks_mint.json")
        PUNKS_CANDIDATES_FILE   = os.path.join(S1_OUTPUT_DIR, "candidate_blocks_punks.json")
        AUCTION_CANDIDATES_FILE = os.path.join(S1_OUTPUT_DIR, "candidate_blocks_auction.json")
    if args.outdir:
        OUTPUT_DIR = args.outdir
        BLOCKS_BUY_DIR     = os.path.join(OUTPUT_DIR, "blocks", "buy")
        BLOCKS_MINT_DIR    = os.path.join(OUTPUT_DIR, "blocks", "mint")
        BLOCKS_PUNKS_DIR   = os.path.join(OUTPUT_DIR, "blocks", "punks")
        BLOCKS_AUCTION_DIR = os.path.join(OUTPUT_DIR, "blocks", "auction")
        CHECKPOINT_FILE         = os.path.join(OUTPUT_DIR, "checkpoint.json")
        CHECKPOINT_ADJACENT_FILE         = os.path.join(OUTPUT_DIR, "checkpoint_adjacent.json")
        CHECKPOINT_ADJACENT_MINT_FILE    = os.path.join(OUTPUT_DIR, "checkpoint_adjacent_mint.json")
        CHECKPOINT_ADJACENT_AUCTION_FILE = os.path.join(OUTPUT_DIR, "checkpoint_adjacent_auction.json")
        FAILED_BLOCKS_FILE      = os.path.join(OUTPUT_DIR, "failed_blocks.json")
        STATS_FILE              = os.path.join(OUTPUT_DIR, "s2_stats.json")
        LOG_FILE                = os.path.join(OUTPUT_DIR, "s2_fetcher.log")
        os.makedirs(BLOCKS_BUY_DIR,     exist_ok=True)
        os.makedirs(BLOCKS_MINT_DIR,    exist_ok=True)
        os.makedirs(BLOCKS_PUNKS_DIR,   exist_ok=True)
        os.makedirs(BLOCKS_AUCTION_DIR, exist_ok=True)

    only_flags = sum([args.buy_only, args.mint_only, args.auction_only])
    if only_flags > 1:
        log.error("Use only one of --buy-only, --mint-only, --auction-only")
        sys.exit(1)
    if args.buy_only:
        MINT_CANDIDATES_FILE    = "/dev/null"
        PUNKS_CANDIDATES_FILE   = "/dev/null"
        AUCTION_CANDIDATES_FILE = "/dev/null"
        log.info("Running BUY blocks only")
    if args.mint_only:
        BUY_CANDIDATES_FILE     = "/dev/null"
        PUNKS_CANDIDATES_FILE   = "/dev/null"
        AUCTION_CANDIDATES_FILE = "/dev/null"
        log.info("Running MINT blocks only")
    if args.auction_only:
        BUY_CANDIDATES_FILE     = "/dev/null"
        MINT_CANDIDATES_FILE    = "/dev/null"
        PUNKS_CANDIDATES_FILE   = "/dev/null"
        log.info("Running AUCTION blocks only")

    run(auction_only=args.auction_only)