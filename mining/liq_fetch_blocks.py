"""
Script 2 — Liquidation Block Fetcher (FINAL)
=============================================
Reads candidate_blocks.json from Script 1.
Fetches full block data + receipts via RPC.
Saves one JSON file per block for Script 3 (zero API calls in S3).

TWO PHASES:
  Phase 1 — Candidate blocks: fetch all 11,948 blocks that Script 1 identified
             as having confirmed liquidation events.
  Phase 2 — Adjacent blocks: for each candidate block, fetch the ±5 surrounding
             blocks so Script 3 can detect cross-block displacement attacks
             (attacker fires 1-5 blocks before the victim's liquidation lands).

PRE-EXISTING BLOCK DETECTION:
  On startup, the script scans OLD_BLOCKS_DIR (your renamed old output folder)
  and the current BLOCKS_DIR for any block files already on disk. These are
  registered into the checkpoint so they are never re-fetched. Files found in
  OLD_BLOCKS_DIR are symlinked (or copied on Windows) into BLOCKS_DIR so Script 3
  has a single unified directory to read from.

═══════════════════════════════════════════════════════════════════════
SELECTOR VERIFICATION (independently computed via keccak256)
═══════════════════════════════════════════════════════════════════════

  Aave V1 liquidationCall  : 0x00a718a9
    sig: liquidationCall(address,address,address,uint256,bool)
    NOTE: The old script listed 0xa415bcad for V1 — this was WRONG.
    Both V1 and V2 use the same function signature and the same selector.
    This bug had zero impact because MIN_LIQ_TXS was 0 (pre-filter disabled).
    The selector is now CORRECTED and documented.

  Aave V2 liquidationCall  : 0x00a718a9  (same as V1 — identical signature)

  Compound liquidateBorrow : 0xf5e3c462
    sig: liquidateBorrow(address,uint256,address)
    NOTE: The old script also listed 0x4b8a3529 — no matching standard
    Compound function signature produces this hash. Removed.

  CEther liquidateBorrow   : 0xaae40a2a
    sig: liquidateBorrow(address,address)  [ETH market — different signature]
    ADDED: the cETH market uses a different function signature. Included.

  Aave V1 flashLoan        : 0x5cffe9de  (informational — for liq_tx_count stats)
  Aave V2 flashLoan        : 0xab9c4b5d  (informational — for liq_tx_count stats)

IMPORTANT: The pre-filter (liq_tx_count) is INFORMATIONAL ONLY.
  All candidate blocks from Script 1 are saved regardless of selector match,
  because ~85% of real liquidations are routed through flash loan contracts
  and bot proxies where tx.to is NOT a protocol address. Script 3 detects
  these via receipt log parsing, not selector matching.

═══════════════════════════════════════════════════════════════════════
BLOCK FILE FORMAT (blocks/block_{N}.json)
═══════════════════════════════════════════════════════════════════════

  {
    "block_number"  : int,
    "protocols"     : ["Aave_V1", "Aave_V2", "Compound_V2"],  ← from S1
    "windows"       : ["MAY_2021", "LUNA_PEAK"],               ← from S1 (NEW)
    "timestamp"     : int,
    "base_fee_per_gas": str | null,  ← block header baseFeePerGas (null pre-London)
    "tx_count"      : int,
    "liq_tx_count"  : int,   ← txs matching liquidation selectors (informational)
    "transactions"  : [...],
    "receipt_map"   : {...},  ← keyed by tx_hash, contains logs
    "fetched_at"    : str,
    "fetch_type"    : "candidate" | "adjacent",
    "adjacent_to"   : [int, ...]  ← only present for adjacent blocks
  }
"""
import sys as _sys, pathlib as _pl  # repository bootstrap: put paths.py and all section folders on sys.path
_sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / 'paths.py').exists())))
import paths as _paths; _paths.add_to_sys_path()

import json
import os
import sys
import time
import shutil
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
# CONFIGURATION
# ─────────────────────────────────────────────────────────────
RPC_URL = __import__("paths").rpc_url(required=False)   # ETH_RPC_URL (archive node)

# Input from Script 1
S1_OUTPUT_DIR   = str(__import__('paths').MINING / 'liquidation' / "s1_events_output")
CANDIDATES_FILE = os.path.join(S1_OUTPUT_DIR, "candidate_blocks.json")

# Output
OUTPUT_DIR      = str(__import__('paths').MINING / 'liquidation' / "s2_blocks_output")
BLOCKS_DIR      = os.path.join(OUTPUT_DIR, "blocks")
CHECKPOINT_FILE = os.path.join(OUTPUT_DIR, "checkpoint.json")
STATS_FILE      = os.path.join(OUTPUT_DIR, "s2_stats.json")
LOG_FILE        = os.path.join(OUTPUT_DIR, "s2_fetcher.log")

# Old blocks from previous run — scanned on startup to avoid re-fetching
# Set to None to skip the pre-existing block scan
OLD_BLOCKS_DIR  = str(__import__('paths').MINING / 'liquidation' / "old_s2_blocks_output" / "blocks")
# Rate limiting
REQUESTS_PER_SEC = 60     # was 90
MAX_WORKERS      = 16      # was 15
SAVE_EVERY_N     = 100   # checkpoint save frequency

RETRY_ATTEMPTS   = 6
RETRY_BASE_DELAY = 2.0
RETRY_MAX_DELAY  = 60.0

# Adjacent block window — fetch ±N blocks around each candidate
# Allows Script 3 to detect cross-block displacement where attacker
# fires up to N blocks before victim.
ADJACENT_WINDOW = 3

# Block range bounds — don't fetch outside the study period
BLOCK_RANGE_MIN = 9_100_000    # start of BLK_THU window
BLOCK_RANGE_MAX = 15_537_394   # Ethereum Merge

# ─────────────────────────────────────────────────────────────
# PROTOCOL CONTRACTS & SELECTORS
# All selectors independently verified via keccak256 computation.
# ─────────────────────────────────────────────────────────────

AAVE_V1_ADDRESS = "0x398ec7346dcd622edc5ae82352f02be94c62d119"
AAVE_V2_ADDRESS = "0x7d2768de32b0b80b7a3454c06bdac94a69ddc7a9"

# Compound cToken contracts — LiquidateBorrow emitted by each of these
COMPOUND_CTOKENS = {
    "0x4ddc2d193948926d02f9b1fe9e1daa0718270ed5",  # cETH
    "0x5d3a536e4d6dbd6114cc1ead35777bab948e3643",  # cDAI
    "0x39aa39c021dfbae8fac545936693ac917d5e7563",  # cUSDC
    "0xf650c3d88d12db855b8bf7d11be6c55a4e07dcc9",  # cUSDT
    "0xc11b1268c1a384e55c48022e9c82107496f4179f",  # cWBTC (original)
    "0xccf4429db6322d5c611ee964527d42e5d685dd6a",  # cWBTC2 (upgraded)
    "0x70e36f6bf80a52b3b46b3af8e106cc0ed743e8e4",  # cCOMP
    "0x35a18000230da775cac24873d00ff85bccded550",  # cUNI
    "0x6c8c6b02e7b2be14d4fa6022dfd6d75921d90e4e",  # cBAT
    "0xb3319f5d18bc0d84dd1b4825dcde5d5f7266d407",  # cZRX
    "0x158079ee67fce2f58472a96584a73c7ab9ac95c1",  # cREP
    "0x12392f67bdf24fae0af363c501e46e18e15761ef",  # cTUSD
    "0xf5dce57282a584d2746faf1593d3121fcac444dc",  # cSAI
}

ALL_PROTOCOL_CONTRACTS = {AAVE_V1_ADDRESS, AAVE_V2_ADDRESS} | COMPOUND_CTOKENS

# Function selectors — 4 bytes (8 hex chars), no 0x prefix
# keccak256("liquidationCall(address,address,address,uint256,bool)")[0:4]
AAVE_LIQUIDATION_SELECTOR   = "00a718a9"  # Both V1 and V2 — same signature
# Old script listed "a415bcad" for V1 — WRONG, no valid signature matches that hash

# keccak256("liquidateBorrow(address,uint256,address)")[0:4]
COMPOUND_LIQUIDATE_SELECTOR = "f5e3c462"  # Standard cERC20 markets

# keccak256("liquidateBorrow(address,address)")[0:4]
CETHER_LIQUIDATE_SELECTOR   = "aae40a2a"  # cETH market — different signature

# Flash loan selectors — informational, included in liq_tx_count for atomic sandwiches
# keccak256("flashLoan(address,address,uint256,bytes)")[0:4]
AAVE_V1_FLASHLOAN_SELECTOR  = "5cffe9de"
# keccak256("flashLoan(address,address[],uint256[],uint256[],address,bytes,uint16)")[0:4]
AAVE_V2_FLASHLOAN_SELECTOR  = "ab9c4b5d"

# All selectors that indicate a liquidation-related transaction
ALL_LIQ_SELECTORS = {
    AAVE_LIQUIDATION_SELECTOR,
    COMPOUND_LIQUIDATE_SELECTOR,
    CETHER_LIQUIDATE_SELECTOR,
    AAVE_V1_FLASHLOAN_SELECTOR,
    AAVE_V2_FLASHLOAN_SELECTOR,
}

# ─────────────────────────────────────────────────────────────
# LOGGING
# ─────────────────────────────────────────────────────────────
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(BLOCKS_DIR, exist_ok=True)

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
# RPC CLIENT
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

                if resp.status_code == 401:
                    log.critical(
                        "\n" + "=" * 60 + "\n"
                        "RPC AUTHENTICATION FAILED (HTTP 401)\n"
                        "Update RPC_URL with a valid key and retry.\n"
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
                last_err  = e
                msg       = str(e).lower()
                is_rate   = any(k in msg for k in
                                ("429", "rate", "quota", "exhausted", "limit"))
                if attempt == RETRY_ATTEMPTS - 1:
                    break
                sleep_t = min(delay * (3 if is_rate else 1), RETRY_MAX_DELAY)
                log.warning(
                    f"[{method}] attempt {attempt+1}/{RETRY_ATTEMPTS}: "
                    f"{str(e)[:120]} → retry {sleep_t:.1f}s"
                )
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
# UTILITIES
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

def _selector(input_hex: str) -> str:
    """Extract 4-byte function selector from tx input (no 0x prefix)."""
    if not input_hex or input_hex in ("0x", ""):
        return ""
    clean = input_hex[2:] if input_hex.startswith("0x") else input_hex
    return clean[:8].lower() if len(clean) >= 8 else ""

def _block_path(block_number: int) -> str:
    return os.path.join(BLOCKS_DIR, f"block_{block_number}.json")

def _block_is_saved(block_number: int) -> bool:
    """True when block file exists on disk — sole source of truth for resume."""
    return os.path.exists(_block_path(block_number))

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
# PRE-EXISTING BLOCK SCAN
# ─────────────────────────────────────────────────────────────
def scan_existing_blocks(checkpoint: "Checkpoint") -> Tuple[int, int]:
    """
    Scans OLD_BLOCKS_DIR and BLOCKS_DIR for block files already on disk.
    For each file found:
      - If it's in OLD_BLOCKS_DIR, copy it into BLOCKS_DIR (so S3 has one folder)
      - Mark the block number as done in the checkpoint

    This means re-running the script never re-fetches blocks you already have,
    even if they came from a previous run stored under a different folder name.

    Returns (old_found, current_found) counts.
    """
    old_found     = 0
    current_found = 0

    # Scan old folder first — copy files into new BLOCKS_DIR
    if OLD_BLOCKS_DIR and os.path.isdir(OLD_BLOCKS_DIR):
        log.info(f"[Pre-scan] Scanning old blocks dir: {OLD_BLOCKS_DIR}")
        for fname in os.listdir(OLD_BLOCKS_DIR):
            if not (fname.startswith("block_") and fname.endswith(".json")):
                continue
            try:
                bn = int(fname.replace("block_", "").replace(".json", ""))
            except ValueError:
                continue

            old_path = os.path.join(OLD_BLOCKS_DIR, fname)
            new_path = _block_path(bn)

            if not os.path.exists(new_path):
                # Copy into new BLOCKS_DIR so Script 3 finds everything in one place
                try:
                    shutil.copy2(old_path, new_path)
                except Exception as e:
                    log.warning(f"Could not copy block_{bn}.json: {e}")
                    continue

            checkpoint.mark_done(bn)
            old_found += 1

        log.info(f"[Pre-scan] Found {old_found:,} blocks in old directory — copied/registered")

    # Scan current BLOCKS_DIR (handles partial runs of the new script)
    if os.path.isdir(BLOCKS_DIR):
        for fname in os.listdir(BLOCKS_DIR):
            if not (fname.startswith("block_") and fname.endswith(".json")):
                continue
            try:
                bn = int(fname.replace("block_", "").replace(".json", ""))
            except ValueError:
                continue
            if not checkpoint.is_done(bn):
                checkpoint.mark_done(bn)
                current_found += 1

    log.info(
        f"[Pre-scan] Total pre-registered: {old_found + current_found:,} blocks "
        f"(old={old_found:,} current={current_found:,})"
    )
    return old_found, current_found

def reconcile_checkpoint(checkpoint: "Checkpoint") -> int:
    """
    Remove checkpoint entries that have no block file on disk.
    Clears false 'done' marks from prior runs where a fetch failed after
    mark_done, so those blocks are retried on the next run.
    """
    stale: List[str] = []
    with checkpoint._lock:
        for bn_str in list(checkpoint._d["done_blocks"].keys()):
            if not _block_is_saved(int(bn_str)):
                stale.append(bn_str)
        for bn_str in stale:
            del checkpoint._d["done_blocks"][bn_str]
    if stale:
        log.info(
            f"[Pre-scan] Cleared {len(stale):,} stale checkpoint entries "
            f"(marked done but no file on disk — will retry)"
        )
    return len(stale)

# ─────────────────────────────────────────────────────────────
# INFORMATIONAL PRE-FILTER (liq_tx_count — NOT a gate)
# ─────────────────────────────────────────────────────────────
def _count_liq_txs(txs: List[Dict]) -> int:
    """
    Count transactions that match a liquidation-related selector.
    Used ONLY for the liq_tx_count field in the saved block record.
    All candidate blocks are saved regardless of this count because
    ~85% of real liquidations are routed through proxies/flash-loan
    contracts where tx.to is not a protocol address.
    Script 3 detects these via receipt log topic matching.
    """
    count = 0
    for tx in txs or []:
        sel = _selector(tx.get("input", "") or "")
        if sel in ALL_LIQ_SELECTORS:
            count += 1
    return count

# ─────────────────────────────────────────────────────────────
# RECEIPT + TRANSACTION HELPERS
# ─────────────────────────────────────────────────────────────
def _build_receipt_map(receipts: List[Dict]) -> Dict[str, Dict]:
    """
    Build tx_hash → receipt dict.
    Keeps full logs list — Script 3 needs log topics for event detection.
    Strips bloom filters and other unused fields to save disk space.
    """
    rmap = {}
    for r in receipts or []:
        h = _norm(r.get("transactionHash", ""))
        if not h:
            continue
        rmap[h] = {
            "transactionHash":   h,
            "status":            r.get("status", "0x1"),
            "gasUsed":           r.get("gasUsed", "0x0"),
            "effectiveGasPrice": r.get("effectiveGasPrice", "0x0"),
            "from":              _norm(r.get("from", "")),
            "to":                _norm(r.get("to", "")),
            "logs":              r.get("logs", []),
        }
    return rmap

def _clean_tx(tx: Dict) -> Dict:
    """
    Keep only fields Script 3 needs.
    Preserves EIP-1559 fields for effective gas price calculation.
    Strips v/r/s, accessList, and other unused fields.
    """
    return {
        "hash":                 _norm(tx.get("hash", "")),
        "from":                 _norm(tx.get("from", "")),
        "to":                   _norm(tx.get("to", "")),
        "gasPrice":             tx.get("gasPrice"),
        "maxFeePerGas":         tx.get("maxFeePerGas"),
        "maxPriorityFeePerGas": tx.get("maxPriorityFeePerGas"),
        "blockNumber":          tx.get("blockNumber", "0x0"),
        "transactionIndex":     tx.get("transactionIndex", "0x0"),
        "input":                tx.get("input", "0x"),
        "gas":                  tx.get("gas", "0x0"),
        "nonce":                tx.get("nonce", "0x0"),
        "value":                tx.get("value", "0x0"),
        "type":                 tx.get("type", "0x0"),
    }

# ─────────────────────────────────────────────────────────────
# CORE FETCH FUNCTION
# ─────────────────────────────────────────────────────────────
def fetch_block(
    block_number: int,
    client:       RpcClient,
    protocols:    List[str]  = None,
    windows:      List[str]  = None,
    fetch_type:   str        = "candidate",
    adjacent_to:  List[int]  = None,
) -> Optional[str]:
    """
    Fetch and save one block.
    Returns the file path on success, None on failure.
    If the file already exists, returns the path immediately (no API calls).

    fetch_type="candidate"  → block confirmed to have a liquidation event
    fetch_type="adjacent"   → neighboring block for cross-block attack detection
    """
    path = _block_path(block_number)
    if os.path.exists(path):
        return path  # already saved — skip

    block = client.get_block(block_number)
    if not block:
        return None

    txs = block.get("transactions") or []
    if not txs and fetch_type == "adjacent":
        # Empty adjacent blocks can't contain attacks — save stub so resume
        # does not re-fetch them on every run.
        record: Dict[str, Any] = {
            "block_number": block_number,
            "protocols":    protocols or [],
            "windows":      windows or [],
            "timestamp":    _hex_to_int(block.get("timestamp", 0)),
            "base_fee_per_gas": block.get("baseFeePerGas"),
            "tx_count":     0,
            "liq_tx_count": 0,
            "transactions": [],
            "receipt_map":  {},
            "fetched_at":   datetime.now().isoformat(),
            "fetch_type":   "adjacent",
        }
        if adjacent_to:
            record["adjacent_to"] = adjacent_to
        _atomic_write(path, record)
        return path

    receipts    = client.get_block_receipts(block_number)
    receipt_map = _build_receipt_map(receipts)
    liq_count   = _count_liq_txs(txs)

    record: Dict[str, Any] = {
        "block_number": block_number,
        "protocols":    protocols or [],   # from S1 candidate metadata
        "windows":      windows   or [],   # from S1 candidate metadata (NEW)
        "timestamp":    _hex_to_int(block.get("timestamp", 0)),
        "base_fee_per_gas": block.get("baseFeePerGas"),
        "tx_count":     len(txs),
        "liq_tx_count": liq_count,         # informational only — not a gate
        "transactions": [_clean_tx(tx) for tx in txs],
        "receipt_map":  receipt_map,
        "fetched_at":   datetime.now().isoformat(),
        "fetch_type":   fetch_type,
    }

    if fetch_type == "adjacent" and adjacent_to:
        record["adjacent_to"] = adjacent_to

    _atomic_write(path, record)
    return path

# ─────────────────────────────────────────────────────────────
# CHECKPOINT
# ─────────────────────────────────────────────────────────────
class Checkpoint:
    """
    Single unified checkpoint for both candidate and adjacent blocks.
    Uses block number as key — no scan_type prefix needed since liquidation
    has one unified blocks/ folder (unlike NFT which had BUY/MINT split).
    """
    def __init__(self, path: str):
        self.path  = path
        self._lock = threading.Lock()
        self._d    = self._load()

    def _load(self) -> Dict:
        if os.path.exists(self.path):
            try:
                with open(self.path) as f:
                    return json.load(f)
            except Exception:
                pass
        return {"done_blocks": {}, "started_at": datetime.now().isoformat()}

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

    def is_done(self, block_number: int) -> bool:
        with self._lock:
            return self._d["done_blocks"].get(str(block_number), False)

    def mark_done(self, block_number: int):
        with self._lock:
            self._d["done_blocks"][str(block_number)] = True

    @property
    def done_count(self) -> int:
        with self._lock:
            return len(self._d["done_blocks"])

# ─────────────────────────────────────────────────────────────
# STATS
# ─────────────────────────────────────────────────────────────
class Stats:
    def __init__(self):
        self._lock = threading.Lock()
        self.d: Dict[str, Any] = {
            "started_at":              datetime.now().isoformat(),
            "script_version":          "FINAL",
            "pre_existing_old":        0,
            "pre_existing_current":    0,
            # Phase 1 — candidate blocks
            "candidate_total":         0,
            "candidate_fetched":       0,
            "candidate_saved":         0,
            "candidate_skipped":       0,
            "candidate_failed":        0,
            # Phase 2 — adjacent blocks
            "adjacent_generated":      0,
            "adjacent_already_done":   0,
            "adjacent_fetched":        0,
            "adjacent_saved":          0,
            "adjacent_failed":         0,
            # Overall
            "api_calls_total":         0,
        }

    def inc(self, key: str, n: int = 1):
        with self._lock:
            self.d[key] = self.d.get(key, 0) + n

    def save(self, path: str):
        with self._lock:
            self.d["updated_at"] = datetime.now().isoformat()
            with open(path, "w", encoding="utf-8") as f:
                json.dump(self.d, f, indent=2)

# ─────────────────────────────────────────────────────────────
# PHASE 1 — CANDIDATE BLOCKS
# ─────────────────────────────────────────────────────────────
def fetch_candidate_blocks(
    candidates: Dict[int, Dict],
    client:     RpcClient,
    checkpoint: Checkpoint,
    stats:      Stats,
) -> Set[int]:
    """
    Fetch all candidate blocks from Script 1.
    Returns the set of block numbers that were successfully saved
    (needed by Phase 2 to generate adjacent block list).
    """
    saved_candidates: Set[int] = set()

    jobs = [
        (bn, meta)
        for bn, meta in sorted(candidates.items())
        if not _block_is_saved(bn)
    ]

    skipped = len(candidates) - len(jobs)
    stats.inc("candidate_skipped", skipped)
    stats.d["candidate_total"] = len(candidates)

    log.info(f"\n[Phase 1] Candidate blocks: {len(candidates):,} total")
    log.info(f"  Already on disk: {skipped:,}")
    log.info(f"  To fetch: {len(jobs):,}")

    # Register saved candidates for Phase 2 adjacency expansion
    for bn in candidates:
        if _block_is_saved(bn):
            saved_candidates.add(bn)

    if not jobs:
        log.info("  All candidate blocks already fetched — skipping Phase 1.")
        return saved_candidates

    def _work(job: Tuple[int, Dict]) -> Tuple[int, Optional[str]]:
        bn, meta = job
        protocols = meta.get("protocols", [])
        windows   = meta.get("windows", [])
        result    = fetch_block(
            block_number = bn,
            client       = client,
            protocols    = protocols,
            windows      = windows,
            fetch_type   = "candidate",
        )
        return bn, result

    done      = 0
    last_save = 0

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
        futs = {ex.submit(_work, job): job for job in jobs}
        for fut in as_completed(futs):
            job  = futs[fut]
            bn   = job[0]
            try:
                _, result = fut.result()
                stats.inc("candidate_fetched")
                stats.inc("api_calls_total", 2)

                if result:
                    stats.inc("candidate_saved")
                    saved_candidates.add(bn)
                    checkpoint.mark_done(bn)
                else:
                    stats.inc("candidate_failed")

                done += 1

                if done - last_save >= SAVE_EVERY_N:
                    checkpoint.save()
                    stats.save(STATS_FILE)
                    last_save = done
                    pct = done / len(jobs) * 100
                    log.info(
                        f"  [Phase 1] {done:,}/{len(jobs):,} ({pct:.1f}%) | "
                        f"saved={stats.d['candidate_saved']:,} "
                        f"failed={stats.d['candidate_failed']:,}"
                    )

            except Exception as e:
                stats.inc("candidate_failed")
                log.error(f"Candidate block {bn}: {e}")

    checkpoint.save()
    stats.save(STATS_FILE)

    log.info(
        f"  [Phase 1 done] saved={stats.d['candidate_saved']:,} "
        f"failed={stats.d['candidate_failed']:,} "
        f"total_saved_candidates={len(saved_candidates):,}"
    )
    return saved_candidates

# ─────────────────────────────────────────────────────────────
# PHASE 2 — ADJACENT BLOCKS
# ─────────────────────────────────────────────────────────────
def fetch_adjacent_blocks(
    saved_candidates: Set[int],
    client:           RpcClient,
    checkpoint:       Checkpoint,
    stats:            Stats,
):
    """
    For each saved candidate block, fetch the ±ADJACENT_WINDOW surrounding blocks.

    This is the critical fix vs the old script (which fetched 0 adjacent blocks).
    It allows Script 3 to detect cross-block displacement attacks where:
      - Attacker fires N-1 to N-5 blocks before the victim's liquidation
      - Both transactions target the same borrower address
      - Attacker's transaction succeeds; victim's reverts in a later block

    Adjacent blocks are saved with fetch_type="adjacent" and adjacent_to=[candidate_bns]
    so Script 3 knows which candidate they belong to.
    """
    log.info(f"\n[Phase 2] Adjacent blocks (±{ADJACENT_WINDOW} around each candidate)")
    log.info(f"  Saved candidates to expand: {len(saved_candidates):,}")

    # Build full set of adjacent block numbers to fetch
    adj_to_candidates: Dict[int, List[int]] = {}  # adj_bn → list of candidate bns it neighbors
    for bn in saved_candidates:
        for offset in range(-ADJACENT_WINDOW, ADJACENT_WINDOW + 1):
            if offset == 0:
                continue  # candidate itself already saved
            adj = bn + offset
            if adj < BLOCK_RANGE_MIN or adj > BLOCK_RANGE_MAX:
                continue
            if adj not in adj_to_candidates:
                adj_to_candidates[adj] = []
            adj_to_candidates[adj].append(bn)

    total_generated = len(adj_to_candidates)
    stats.d["adjacent_generated"] = total_generated
    log.info(f"  Unique adjacent block numbers generated: {total_generated:,}")

    # Filter: skip blocks already saved on disk (±1..±4 from prior run, etc.)
    to_fetch = [
        (adj_bn, cand_list)
        for adj_bn, cand_list in adj_to_candidates.items()
        if not _block_is_saved(adj_bn)
    ]

    already_done = total_generated - len(to_fetch)
    stats.inc("adjacent_already_done", already_done)
    log.info(f"  Already on disk: {already_done:,}")
    log.info(f"  To fetch: {len(to_fetch):,}")

    if not to_fetch:
        log.info("  All adjacent blocks already fetched — skipping Phase 2.")
        return

    log.info(
        f"  Estimated API calls: {len(to_fetch) * 2:,} "
        f"(getBlock + getReceipts per adjacent block)"
    )

    def _work_adj(job: Tuple[int, List[int]]) -> Tuple[int, Optional[str]]:
        adj_bn, cand_list = job
        result = fetch_block(
            block_number = adj_bn,
            client       = client,
            protocols    = [],   # adjacent blocks don't have protocol metadata
            windows      = [],
            fetch_type   = "adjacent",
            adjacent_to  = sorted(cand_list),
        )
        return adj_bn, result

    done      = 0
    last_save = 0
    t_start   = time.time()

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
        futs = {ex.submit(_work_adj, job): job for job in to_fetch}
        for fut in as_completed(futs):
            job    = futs[fut]
            adj_bn = job[0]
            try:
                _, result = fut.result()
                stats.inc("adjacent_fetched")
                stats.inc("api_calls_total", 2)

                if result:
                    stats.inc("adjacent_saved")
                    checkpoint.mark_done(adj_bn)
                else:
                    stats.inc("adjacent_failed")

                done += 1

                if done - last_save >= SAVE_EVERY_N:
                    checkpoint.save()
                    stats.save(STATS_FILE)
                    last_save = done
                    elapsed   = time.time() - t_start
                    pct       = done / len(to_fetch) * 100
                    rate      = done / elapsed if elapsed > 0 else 0
                    eta       = (len(to_fetch) - done) / rate if rate > 0 else 0
                    log.info(
                        f"  [Phase 2] {done:,}/{len(to_fetch):,} ({pct:.1f}%) | "
                        f"saved={stats.d['adjacent_saved']:,} "
                        f"failed={stats.d['adjacent_failed']:,} | "
                        f"ETA {eta/60:.1f}min"
                    )

            except Exception as e:
                stats.inc("adjacent_failed")
                log.error(f"Adjacent block {adj_bn}: {e}")

    checkpoint.save()
    stats.save(STATS_FILE)

    elapsed = time.time() - t_start
    log.info(
        f"  [Phase 2 done] saved={stats.d['adjacent_saved']:,} "
        f"failed={stats.d['adjacent_failed']:,} "
        f"in {elapsed/60:.1f}min"
    )

# ─────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────
def run():
    t0 = time.time()

    log.info("=" * 70)
    log.info("Script 2 — Liquidation Block Fetcher (FINAL)")
    log.info(f"RPC      : {RPC_URL[:80]}...")
    log.info(f"Input    : {CANDIDATES_FILE}")
    log.info(f"Output   : {BLOCKS_DIR}")
    log.info(f"Rate     : {REQUESTS_PER_SEC} RPS | {MAX_WORKERS} workers")
    log.info(f"Adjacent : ±{ADJACENT_WINDOW} blocks around each candidate")
    log.info(f"Old dir  : {OLD_BLOCKS_DIR or 'not set'}")
    log.info("=" * 70)

    # ── Load Script 1 candidates ──────────────────────────────
    if not os.path.exists(CANDIDATES_FILE):
        log.error(f"Candidates file not found: {CANDIDATES_FILE}")
        log.error("Run s1_liquidation_event_collector.py first.")
        sys.exit(1)

    with open(CANDIDATES_FILE, encoding="utf-8") as f:
        raw = json.load(f)

    candidates: Dict[int, Dict] = {int(k): v for k, v in raw.items()}
    total = len(candidates)
    log.info(f"Loaded {total:,} candidate blocks from Script 1")

    # Verify windows field is present (Script 1 FINAL adds it)
    sample = next(iter(candidates.values()))
    if "windows" not in sample:
        log.warning(
            "candidate_blocks.json is missing 'windows' field. "
            "This means Script 1 was run with the old version. "
            "Re-run Script 1 to add window metadata, or continue "
            "with empty windows (Script 3 will still work)."
        )

    # Distribution summary
    proto_counts: Dict[str, int] = {}
    window_counts: Dict[str, int] = {}
    for meta in candidates.values():
        for p in meta.get("protocols", []):
            proto_counts[p] = proto_counts.get(p, 0) + 1
        for w in meta.get("windows", []):
            window_counts[w] = window_counts.get(w, 0) + 1

    log.info("Candidate blocks by protocol:")
    for p, cnt in sorted(proto_counts.items(), key=lambda x: -x[1]):
        log.info(f"  {p}: {cnt:,}")
    log.info("Candidate blocks by window:")
    for w, cnt in sorted(window_counts.items(), key=lambda x: -x[1]):
        log.info(f"  {w}: {cnt:,}")

    # ── Set up infrastructure ─────────────────────────────────
    rl         = RateLimiter(REQUESTS_PER_SEC)
    client     = RpcClient(RPC_URL, rl)
    checkpoint = Checkpoint(CHECKPOINT_FILE)
    stats      = Stats()

    # ── Pre-existing block scan ───────────────────────────────
    log.info("\n[Pre-scan] Checking for already-fetched blocks...")
    old_found, current_found = scan_existing_blocks(checkpoint)
    stale_cleared = reconcile_checkpoint(checkpoint)
    stats.d["pre_existing_old"]     = old_found
    stats.d["pre_existing_current"] = current_found
    stats.d["checkpoint_stale_cleared"] = stale_cleared
    checkpoint.save()

    # ── Phase 1: Candidate blocks ─────────────────────────────
    saved_candidates = fetch_candidate_blocks(
        candidates, client, checkpoint, stats
    )

    # ── Phase 2: Adjacent blocks ──────────────────────────────
    if saved_candidates:
        fetch_adjacent_blocks(saved_candidates, client, checkpoint, stats)
    else:
        log.warning("No saved candidate blocks — skipping Phase 2.")

    # ── Final summary ─────────────────────────────────────────
    checkpoint.save()

    elapsed = time.time() - t0
    h, m, s = int(elapsed // 3600), int((elapsed % 3600) // 60), int(elapsed % 60)
    stats.d["completed_at"] = datetime.now().isoformat()
    stats.d["runtime"]      = f"{h}h {m}m {s}s"

    # Count final block files on disk
    all_files   = [f for f in os.listdir(BLOCKS_DIR)
                   if f.startswith("block_") and f.endswith(".json")]
    stats.d["total_block_files_on_disk"] = len(all_files)
    stats.save(STATS_FILE)

    # Estimate adjacent API cost
    adj_to_fetch_est = len(saved_candidates) * ADJACENT_WINDOW * 2  # rough
    log.info("\n" + "=" * 70)
    log.info("SCRIPT 2 COMPLETE")
    log.info(f"  Pre-existing blocks (old dir)    : {old_found:,}")
    log.info(f"  Pre-existing blocks (current)    : {current_found:,}")
    log.info("")
    log.info(f"  [Phase 1 — Candidate blocks]")
    log.info(f"    Total candidates               : {total:,}")
    log.info(f"    Skipped (already done)         : {stats.d['candidate_skipped']:,}")
    log.info(f"    Fetched this run               : {stats.d['candidate_fetched']:,}")
    log.info(f"    Saved                          : {stats.d['candidate_saved']:,}")
    log.info(f"    Failed                         : {stats.d['candidate_failed']:,}")
    log.info("")
    log.info(f"  [Phase 2 — Adjacent blocks]")
    log.info(f"    Generated                      : {stats.d['adjacent_generated']:,}")
    log.info(f"    Already done                   : {stats.d['adjacent_already_done']:,}")
    log.info(f"    Fetched this run               : {stats.d['adjacent_fetched']:,}")
    log.info(f"    Saved                          : {stats.d['adjacent_saved']:,}")
    log.info(f"    Failed                         : {stats.d['adjacent_failed']:,}")
    log.info("")
    log.info(f"  Total API calls this run         : {stats.d['api_calls_total']:,}")
    log.info(f"  Total block files on disk        : {len(all_files):,}")
    log.info(f"  Runtime                          : {h}h {m}m {s}s")
    log.info(f"  Output directory                 : {BLOCKS_DIR}")
    log.info(f"  Next step: run s3_liquidation_detector.py")
    log.info("=" * 70)


# ─────────────────────────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(
        description="Script 2 — Fetch block data for liquidation attack detection"
    )
    p.add_argument("--rpc",      type=str,   help="RPC URL override")
    p.add_argument("--s1dir",    type=str,   help="Script 1 output dir override")
    p.add_argument("--outdir",   type=str,   help="Output directory override")
    p.add_argument("--olddir",   type=str,   help="Old blocks dir override (set to 'none' to skip)")
    p.add_argument("--workers",  type=int,   default=MAX_WORKERS,
                   help=f"Parallel workers (default: {MAX_WORKERS})")
    p.add_argument("--rps",      type=float, default=REQUESTS_PER_SEC,
                   help=f"Requests per second (default: {REQUESTS_PER_SEC})")
    p.add_argument("--adjacent", type=int,   default=ADJACENT_WINDOW,
                   help=f"Adjacent block window ±N (default: {ADJACENT_WINDOW})")
    args = p.parse_args()

    if args.rpc:
        RPC_URL = args.rpc

    if args.s1dir:
        S1_OUTPUT_DIR   = args.s1dir
        CANDIDATES_FILE = os.path.join(S1_OUTPUT_DIR, "candidate_blocks.json")

    if args.outdir:
        OUTPUT_DIR      = args.outdir
        BLOCKS_DIR      = os.path.join(OUTPUT_DIR, "blocks")
        CHECKPOINT_FILE = os.path.join(OUTPUT_DIR, "checkpoint.json")
        STATS_FILE      = os.path.join(OUTPUT_DIR, "s2_stats.json")
        LOG_FILE        = os.path.join(OUTPUT_DIR, "s2_fetcher.log")
        os.makedirs(BLOCKS_DIR, exist_ok=True)

    if args.olddir:
        OLD_BLOCKS_DIR = None if args.olddir.lower() == "none" else args.olddir

    if args.workers:
        MAX_WORKERS = args.workers

    if args.rps:
        REQUESTS_PER_SEC = args.rps

    if args.adjacent:
        ADJACENT_WINDOW = args.adjacent

    run()